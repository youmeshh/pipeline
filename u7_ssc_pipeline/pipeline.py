"""
U7 ACADEMY — UNIVERSAL SSC CGL PDF-TO-CBT AUTOMATION PIPELINE
Master Orchestrator & CLI Entry Point (`pipeline.py`)

Target Hardware Profile:
- Windows 10 64-bit, Python 3.10.11 (64-bit)
- 4 CPU cores, ~7.8 GB RAM, No NVIDIA GPU
- Local Destination: D:\\SSC_PYQ_PDFs\\pyq_pipeline\\

Features:
- AI-First Hybrid Extraction Router (`HybridExtractionRouter`) coordinating Gemini Vision,
  Native PDF extraction, and Local OCR
- Page-by-page memory-controlled PDF classification (`CORRUPTED_OR_INCOMPLETE`, `NOTICE_OR_NON_EXAM`, etc.)
- Vector underline detection (`detect_vector_underlines_on_spans`), matrix/diagram clustering (`DiagramExtractor`),
  repeated watermark XObject filtering (`xref` on >=50% pages), and 300-DPI crop rendering for pure-KaTeX options
- Checkpointing and safe job resume via SQLite (`LocalPipelineDatabase`)
- Selective & Primary Google Gemini API integration with SHA-256 response cache, fallback model,
  token/USD cost tracking, and strict offline fallback
- Autonomous Self-Correction Engine with real re-extraction from `raw_source_lines`
- 9-Layer Zero-Tolerance Quality Gate (`READY` vs `BLOCKED`) supporting dynamic question counts
  and non-1-indexed original numbering (`Q201..Q300`, `Q2101..Q2200`)
- Authoritative U7 `FullTest.js` + Flutter `FormattedText` (`**bold**`, `__underline__`, `~~strike~~`) JSON formatting
- Side-by-side HTML, JSON, and CSV verification reports
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai.ai_manager import AIManager
from config import PipelineConfig, configure_structured_logger
from core.answer_key_verifier import AnswerKeyVerifier
from core.diagram_extractor import DiagramExtractor
from core.hybrid_router import HybridExtractionRouter, QuestionRoutingDecision
from core.layout_analyzer import LayoutAnalyzer, PageRegionBlock, QUESTION_START_RE
from core.math_extractor import MathExtractor
from core.ocr_engine import ModularOCREngine
from core.pdf_classifier import PDFClassifier
from core.pdf_loader import PDFLoader
from core.quality_gate import ZeroToleranceQualityGate
from core.question_parser import QuestionParser
from core.report_generator import ReportGenerator
from core.rich_text_detector import RichTextDetector
from core.self_correction_engine import SelfCorrectionEngine
from core.source_verification_engine import SourceVerificationEngine
from core.text_extractor import ReconstructedLine, TextExtractor
from database.local_database import LocalPipelineDatabase
from formatters.schema_validator import SchemaValidationOutcome, SchemaValidator
from formatters.u7_cbt_formatter import U7CBTFormatter
from models.correction_record import CorrectionRecord
from models.extracted_question import (
    AnswerEvidence,
    AnswerSourceType,
    BoundingBox,
    DiagramAsset,
    ExtractedOption,
    ExtractedQuestion,
    ExtractionMethod,
    LanguageMode,
    RichTextSpan,
)
from models.pipeline_status import (
    CheckpointState,
    PipelineJobStatus,
    ShiftQualityReport,
)
from models.source_document import PDFCategory, SourceDocumentMetadata
from models.verification_result import (
    QuestionVerificationResult,
    VerificationStatus,
)

logger = configure_structured_logger("u7_ssc_pipeline")


@dataclass
class PipelineExecutionArtifact:
    """Complete result bundle returned after running the pipeline on a shift."""

    document_metadata: SourceDocumentMetadata
    questions: List[ExtractedQuestion]
    verifications: List[QuestionVerificationResult]
    correction_records: List[CorrectionRecord]
    routing_decisions: List[QuestionRoutingDecision]
    quality_report: ShiftQualityReport
    cbt_payload: Dict[str, Any]
    schema_validation: SchemaValidationOutcome
    report_paths: Dict[str, str] = field(default_factory=dict)
    cbt_output_path: Optional[str] = None


class U7SSCPipeline:
    """
    Production PDF-to-CBT conversion and verification orchestrator.
    Supports both real PDF files on disk and pre-extracted page blocks for
    deterministic integration and regression testing.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.loader = PDFLoader(self.config)
        self.classifier = PDFClassifier(self.config, self.loader)
        self.text_extractor = TextExtractor()
        self.ocr_engine = ModularOCREngine(self.config)
        self.layout_analyzer = LayoutAnalyzer()
        self.math_extractor = MathExtractor()
        self.diagram_extractor = DiagramExtractor(self.config, self.loader)
        self.rich_detector = RichTextDetector(
            flutter_format_style=self.config.schema_adapter.flutter_format_style
        )
        self.question_parser = QuestionParser(self.config)
        self.answer_verifier = AnswerKeyVerifier(self.config)
        self.verification_engine = SourceVerificationEngine(
            self.config, self.answer_verifier
        )
        self.ai_manager = AIManager(self.config)
        self.hybrid_router = HybridExtractionRouter(
            self.config, self.ai_manager
        )
        self.self_correction = SelfCorrectionEngine(
            self.config,
            self.verification_engine,
            ai_assist_callback=self.ai_manager.assist_question_recovery,
        )
        self.cbt_formatter = U7CBTFormatter(self.config)
        self.schema_validator = SchemaValidator(self.config)
        self.quality_gate = ZeroToleranceQualityGate(
            self.config, self.verification_engine
        )
        self.report_generator = ReportGenerator(self.config)
        self.database = LocalPipelineDatabase(
            sqlite_path=self.config.paths.sqlite_db_path
        )

    def _render_question_crop_for_ai(
        self, pdf_path: Optional[Path], q: ExtractedQuestion
    ) -> Optional[bytes]:
        """Render a high-res PNG crop of `q.question_bbox` for selective Gemini Vision."""
        if pdf_path is None or q.question_bbox is None:
            return None
        try:
            dpi = self.config.resources.high_res_crop_dpi or 240
            return self.loader.render_page_region_png_bytes(
                pdf_path,
                q.question_bbox.page_number,
                bbox=q.question_bbox,
                dpi=dpi,
            )
        except Exception as exc:
            logger.debug("AI crop render skipped for Q%s: %s", q.question_number, exc)
            return None

    def process_extracted_questions(
        self,
        doc_metadata: SourceDocumentMetadata,
        questions: List[ExtractedQuestion],
        expected_total_questions: Optional[int] = None,
        external_answer_table: Optional[Dict[int, Any]] = None,
        enable_self_correction: bool = True,
        write_outputs: bool = True,
        source_pdf_path: Optional[Path] = None,
    ) -> PipelineExecutionArtifact:
        """
        Execute AI-First Hybrid routing, answer verification, multi-source verification,
        autonomous self-correction, U7 CBT schema formatting, 9-layer Zero-Tolerance Quality Gate
        evaluation, and HTML/JSON/CSV report generation on extracted questions.
        """
        self.config.paths.ensure_runtime_dirs()

        if external_answer_table:
            for q in questions:
                self.answer_verifier.bind_and_verify_answer(
                    q, external_answer_table=external_answer_table
                )

        routed_questions: List[ExtractedQuestion] = []
        routing_decisions: List[QuestionRoutingDecision] = []

        for q in questions:
            crop_bytes: Optional[bytes] = None
            if self.ai_manager.is_ai_available and source_pdf_path is not None:
                pre_decision = self.hybrid_router.classify_question_route(
                    q, page_category=doc_metadata.overall_category
                )
                if pre_decision.route_type.value != "EASY_DIGITAL_QUESTION":
                    crop_bytes = self._render_question_crop_for_ai(source_pdf_path, q)
            enriched_q, decision = self.hybrid_router.route_and_enrich_question(
                q,
                page_category=doc_metadata.overall_category,
                crop_png_bytes=crop_bytes,
            )
            routed_questions.append(enriched_q)
            routing_decisions.append(decision)

        corrected_questions: List[ExtractedQuestion] = []
        correction_records: List[CorrectionRecord] = []

        for q in routed_questions:
            initial_ver = self.verification_engine.verify_question(q)
            if (
                enable_self_correction
                and initial_ver.status != VerificationStatus.VERIFIED
            ):
                sc_crop: Optional[bytes] = None
                if self.ai_manager.is_ai_available and source_pdf_path is not None:
                    sc_crop = self._render_question_crop_for_ai(source_pdf_path, q)
                fixed_q, final_ver, corr_rec = (
                    self.self_correction.attempt_self_correction(
                        question=q,
                        initial_verification=initial_ver,
                        pdf_category=doc_metadata.overall_category.value,
                        crop_png_bytes=sc_crop,
                    )
                )
                corrected_questions.append(fixed_q)
                if corr_rec.attempts:
                    correction_records.append(corr_rec)
                    self.database.record_correction_history(corr_rec)
            else:
                corrected_questions.append(q)

        # Preliminary CBT format & schema validation
        draft_cbt = self.cbt_formatter.format_shift_cbt_payload(
            doc_metadata=doc_metadata,
            questions=corrected_questions,
            publish_status="EVALUATING",
        )
        schema_outcome = self.schema_validator.validate_cbt_payload(draft_cbt)

        # Run 9-Layer Zero-Tolerance Quality Gate
        verifications, quality_report = self.quality_gate.evaluate_shift(
            questions=corrected_questions,
            source_filename=doc_metadata.filename,
            source_sha256=doc_metadata.sha256_hash,
            expected_total_questions=expected_total_questions,
            schema_validation_errors=schema_outcome.errors,
        )

        # Preserve self-correction flags on final verification results
        corrected_nums = {
            c.question_number for c in correction_records if c.accepted_correction
        }
        attempt_counts = {
            c.question_number: len(c.attempts) for c in correction_records
        }
        for v in verifications:
            if v.question_number in corrected_nums:
                v.was_self_corrected = True
                if v.question_number not in quality_report.self_corrected_question_numbers:
                    quality_report.self_corrected_question_numbers.append(
                        v.question_number
                    )
            if v.question_number in attempt_counts:
                v.correction_attempts_count = attempt_counts[v.question_number]

        final_cbt = self.cbt_formatter.format_shift_cbt_payload(
            doc_metadata=doc_metadata,
            questions=corrected_questions,
            verifications=verifications,
            publish_status=quality_report.publish_status.value,
        )

        report_paths: Dict[str, str] = {}
        cbt_output_path: Optional[str] = None

        if write_outputs:
            shift_slug = Path(doc_metadata.filename).stem
            report_paths = self.report_generator.generate_all_reports(
                output_dir=self.config.paths.reports_dir,
                shift_id=shift_slug,
                questions=corrected_questions,
                verifications=verifications,
                quality_report=quality_report,
                correction_records=correction_records,
            )
            cbt_file = (
                self.config.paths.output_cbt_dir
                / f"{shift_slug}_{quality_report.publish_status.value}.cbt.json"
            )
            cbt_file.write_text(
                json.dumps(final_cbt, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            cbt_output_path = str(cbt_file)

        return PipelineExecutionArtifact(
            document_metadata=doc_metadata,
            questions=corrected_questions,
            verifications=verifications,
            correction_records=correction_records,
            routing_decisions=routing_decisions,
            quality_report=quality_report,
            cbt_payload=final_cbt,
            schema_validation=schema_outcome,
            report_paths=report_paths,
            cbt_output_path=cbt_output_path,
        )

    def _apply_document_language_governance(
        self,
        questions: List[ExtractedQuestion],
        explanations: Optional[Dict[int, str]] = None,
    ) -> None:
        """
        Infer shift-wide language mode for pure English-only or Hindi-only sheets (such as
        Official TCS response sheets and single-language Tier-2 papers) without relaxing
        bilingual enforcement on truly bilingual Prepp/Testbook papers, and attach any
        extracted Testbook explanations (`explanation_en` / `explanation_hi`).
        """
        dev_re = re.compile(r"[\u0900-\u097F]")
        lat_word_re = re.compile(r"[A-Za-z]{4,}")
        en_comprehension_re = re.compile(
            r"\b(?:synonym|antonym|idiom|one[- ]word substitute|passive voice|indirect speech|"
            r"reported speech|grammatical error|correctly spelt|wrongly spelt|misspelt|"
            r"close passage|cloze passage|read the passage)\b",
            re.IGNORECASE,
        )

        non_en_qs = [
            q
            for q in questions
            if q.section_id != "SEC_4_ENGLISH"
            and not q.section_name.strip().lower().startswith("english")
        ]

        dev_q_count = 0
        en_prose_q_count = 0
        for q in non_en_qs:
            q_blob = f"{q.text_en or ''} {q.text_hi or ''} " + " ".join(
                f"{o.text_en or ''} {o.text_hi or ''}" for o in q.options
            )
            if dev_re.search(q_blob):
                dev_q_count += 1
            if len(lat_word_re.findall(q.text_en or "")) >= 2:
                en_prose_q_count += 1

        is_shift_pure_english = bool(non_en_qs) and dev_q_count == 0
        is_shift_non_en_hindi_only = (
            bool(non_en_qs)
            and dev_q_count >= max(1, len(non_en_qs) // 2)
            and en_prose_q_count <= max(1, len(non_en_qs) // 10)
        )

        for q in questions:
            if explanations:
                expl_raw = explanations.get(q.question_number) or (
                    explanations.get(q.original_question_number)
                    if q.original_question_number is not None
                    else None
                )
                if expl_raw:
                    expl_en, expl_hi = self.text_extractor.split_bilingual_text(expl_raw)
                    primary_expl = expl_hi or expl_en if dev_re.search(expl_raw) and not expl_en.strip() else expl_en
                    max_expl_len = max(500, self.config.quality.max_explanation_length - 40)
                    if primary_expl and len(primary_expl) > max_expl_len:
                        primary_expl = primary_expl[:max_expl_len].rstrip() + "..."
                    q.explanation_en = primary_expl
                    if expl_hi and expl_hi.strip() != (q.explanation_en or "").strip():
                        if len(expl_hi) > max_expl_len:
                            expl_hi = expl_hi[:max_expl_len].rstrip() + "..."
                        q.explanation_hi = expl_hi

            if q.section_id == "SEC_4_ENGLISH" or q.section_name.strip().lower().startswith("english"):
                q.language_mode = LanguageMode.ENGLISH_ONLY
                q.raw_text_hi = None
                q.text_hi = None
                for o in q.options:
                    o.raw_text_hi = None
                    o.text_hi = None
                continue

            q_blob = f"{q.text_en or ''} {q.text_hi or ''} " + " ".join(
                f"{o.text_en or ''} {o.text_hi or ''}" for o in q.options
            )
            if q.section_id == "SEC_4_MIXED" and not dev_re.search(q_blob) and en_comprehension_re.search(q.text_en or ""):
                q.language_mode = LanguageMode.ENGLISH_ONLY
                q.raw_text_hi = None
                q.text_hi = None
                for o in q.options:
                    o.raw_text_hi = None
                    o.text_hi = None
                continue

            if is_shift_pure_english:
                q.language_mode = LanguageMode.ENGLISH_ONLY
                q.raw_text_hi = None
                q.text_hi = None
                for o in q.options:
                    o.raw_text_hi = None
                    o.text_hi = None
            elif is_shift_non_en_hindi_only and dev_re.search(q_blob):
                q.language_mode = LanguageMode.HINDI_ONLY
                # Rebuild unified Hindi + numeric text into `text_en` (and `raw_text_en`) so Hindi
                # prose isn't stranded in `text_hi` when a question also has pure numeric lines (`(213, 157)`).
                if q.raw_source_lines:
                    stem_raw_lines, _, _ = self.question_parser.option_parser.split_question_and_options(
                        q.raw_source_lines,
                        question_number=q.question_number,
                        force_english_only=True,
                    )
                    if stem_raw_lines:
                        first_txt = QUESTION_START_RE.sub(lambda m: m.group(4) or "", stem_raw_lines[0].text.strip(), count=1).strip() if stem_raw_lines else ""
                        rebuilt_parts = ([first_txt] if first_txt else []) + [
                            ln.text.strip() for ln in stem_raw_lines[1:] if ln.text.strip()
                        ]
                        unified_stem = "\n".join(rebuilt_parts).strip()
                        if unified_stem and dev_re.search(unified_stem):
                            q.raw_text_en = unified_stem
                            q.text_en = unified_stem
                elif q.text_hi and (q.text_hi not in (q.text_en or "")):
                    combined_raw = "\n".join(p for p in (q.raw_text_hi, q.raw_text_en) if p)
                    combined_txt = "\n".join(p for p in (q.text_hi, q.text_en) if p)
                    q.raw_text_en = combined_raw or q.raw_text_en
                    q.text_en = combined_txt or q.text_en
                q.raw_text_hi = None
                q.text_hi = None
                for o in q.options:
                    if o.text_hi and dev_re.search(o.text_hi):
                        if not o.text_en or not dev_re.search(o.text_en):
                            joined_opt_raw = "\n".join(p for p in (o.raw_text_hi, o.raw_text_en) if p and p != o.raw_text_hi) if o.raw_text_en else (o.raw_text_hi or o.raw_text_en)
                            joined_opt = "\n".join(p for p in (o.text_hi, o.text_en) if p and p != o.text_hi) if o.text_en else (o.text_hi or o.text_en)
                            o.raw_text_en = joined_opt_raw or o.raw_text_hi or o.raw_text_en
                            o.text_en = joined_opt or o.text_hi or o.text_en
                    o.raw_text_hi = None
                    o.text_hi = None

    def _bind_page_diagrams_and_katex_crops_to_questions(
        self,
        questions: List[ExtractedQuestion],
        page_candidate_regions: Dict[int, List[Tuple[BoundingBox, str, bool]]],
        page_katex_spans: Dict[int, List[RichTextSpan]],
        pdf_path: Path,
        diagram_output_dir: Path,
        page_fraction_bars: Optional[Dict[int, List[BoundingBox]]] = None,
        page_radical_boxes: Optional[Dict[int, List[BoundingBox]]] = None,
        page_line_boxes: Optional[Dict[int, List[BoundingBox]]] = None,
    ) -> None:
        """
        Bind extracted page diagrams (vector matrices like Q213 and non-watermark embedded figures)
        to their matching questions/options, and render clamped 300-DPI fallback crops ONLY if
        any uncollapsed vector radicals/fractions remain (`ADR-002 Revision 2` + `BUG-P2-02`).
        """
        crop_dpi = getattr(self.config.resources, "high_res_crop_dpi", 300) or 300

        # Group questions by page so we know each question's vertical territory
        questions_by_page: Dict[int, List[ExtractedQuestion]] = {}
        for q in questions:
            questions_by_page.setdefault(q.source_page, []).append(q)

        for p_num, page_qs in questions_by_page.items():
            page_qs.sort(key=lambda item: item.question_bbox.y0 if item.question_bbox else 0.0)
            candidates = page_candidate_regions.get(p_num, [])
            katex_spans_on_page = page_katex_spans.get(p_num, [])
            p_bars = (page_fraction_bars or {}).get(p_num, [])
            p_rads = (page_radical_boxes or {}).get(p_num, [])
            avoid_text_boxes = (page_line_boxes or {}).get(p_num, [])

            for idx, q in enumerate(page_qs):
                if not q.question_bbox:
                    continue
                q_y0 = q.question_bbox.y0
                prev_floor_y: Optional[float] = None
                if idx > 0 and page_qs[idx - 1].question_bbox:
                    prev_q = page_qs[idx - 1]
                    prev_floor_y = prev_q.question_bbox.y1
                    prev_opt_ys = [
                        ob.bbox.y1
                        for ob in prev_q.options
                        if ob.bbox and ob.bbox.page_number == p_num
                    ]
                    if prev_opt_ys:
                        prev_floor_y = max(prev_floor_y, max(prev_opt_ys))

                next_q_y0: Optional[float] = (
                    page_qs[idx + 1].question_bbox.y0
                    if (idx + 1) < len(page_qs) and page_qs[idx + 1].question_bbox
                    else None
                )

                # 1. Group detached KaTeX spans using `q_y0 - 8.5 <= y < next_q_y0 - 8.5`
                band_katex = self.math_extractor.filter_katex_spans_for_question_band(
                    katex_spans_on_page, q_y0=q_y0, next_q_y0=next_q_y0, numerator_top_offset=8.5
                )
                if band_katex:
                    q.has_detached_katex = True
                    q.has_math_expressions = True

                # 2. Link vector matrix & embedded raster diagrams inside this question band
                band_candidates: List[Tuple[BoundingBox, str, bool]] = []
                upper_y = (next_q_y0 - 4.0) if next_q_y0 is not None else 855.0
                for reg_bbox, asset_type, is_matrix in candidates:
                    mid_y = (reg_bbox.y0 + reg_bbox.y1) / 2.0
                    if (q_y0 - 10.0) <= mid_y <= upper_y:
                        band_candidates.append((reg_bbox, asset_type, is_matrix))

                opt_bboxes = {
                    opt.option_id: opt.bbox for opt in q.options if opt.bbox is not None
                }
                if band_candidates:
                    ext_bbox = BoundingBox(
                        page_number=p_num,
                        x0=q.question_bbox.x0,
                        y0=q_y0,
                        x1=max(q.question_bbox.x1, 550.0),
                        y1=max(q.question_bbox.y1, upper_y - 4.0),
                    )
                    linked_assets = self.diagram_extractor.link_diagrams_to_question(
                        question_number=q.question_number,
                        question_bbox=ext_bbox,
                        option_bboxes=opt_bboxes,
                        candidate_regions=band_candidates,
                        output_dir=diagram_output_dir,
                        pdf_path=pdf_path,
                        avoid_text_boxes=avoid_text_boxes,
                    )
                    if linked_assets:
                        q.diagram_assets.extend(linked_assets)
                        q.is_visual = True
                        for asset in linked_assets:
                            if asset.target_role == "question" and asset.file_path and not q.image_url:
                                q.image_url = asset.file_path
                            elif asset.target_role.startswith("option_"):
                                target_oid = asset.target_role.replace("option_", "")
                                for opt in q.options:
                                    if opt.option_id == target_oid:
                                        opt.diagram_asset = asset
                                        opt.image_url = asset.file_path

                # 3. Step 8B: Fallback Stem 2D / Radical Crop Rendering (only when uncollapsed)
                if (
                    (q.has_unrendered_vector_math or q.vector_radical_count > 0 or q.vector_fraction_bar_count > 0)
                    and not q.image_url
                    and pdf_path.exists()
                ):
                    same_page_opt_boxes = [
                        ob for ob in opt_bboxes.values() if ob.page_number == p_num
                    ]
                    first_opt_y0: Optional[float] = (
                        min(ob.y0 for ob in same_page_opt_boxes)
                        if same_page_opt_boxes
                        else None
                    )
                    stem_crop_y0 = max(0.0, q_y0 - 6.0)
                    if prev_floor_y is not None and prev_floor_y < q_y0:
                        stem_crop_y0 = min(q_y0, max(stem_crop_y0, prev_floor_y + 1.5))
                    stem_crop_y1 = q.question_bbox.y1 + 4.5
                    if first_opt_y0 is not None:
                        stem_crop_y1 = min(stem_crop_y1, first_opt_y0 - 2.0)
                    if next_q_y0 is not None:
                        stem_crop_y1 = min(stem_crop_y1, next_q_y0 - 2.0)
                    stem_crop_y1 = max(stem_crop_y0 + 16.0, min(840.0, stem_crop_y1))
                    stem_crop_x0 = max(0.0, q.question_bbox.x0 - 4.0)
                    stem_crop_x1 = min(590.0, max(q.question_bbox.x1 + 10.0, 520.0))

                    stem_bbox = BoundingBox(
                        page_number=p_num,
                        x0=stem_crop_x0,
                        y0=stem_crop_y0,
                        x1=stem_crop_x1,
                        y1=stem_crop_y1,
                    )
                    try:
                        diagram_output_dir.mkdir(parents=True, exist_ok=True)
                        png_bytes = self.loader.render_page_region_png_bytes(
                            pdf_path, p_num, bbox=stem_bbox, dpi=crop_dpi
                        )
                        sha_hex = hashlib.sha256(png_bytes).hexdigest()
                        asset_id = f"Q{q.question_number:03d}_P{p_num:02d}_question_math"
                        out_file = diagram_output_dir / f"{asset_id}.png"
                        out_file.write_bytes(png_bytes)
                        q_asset = DiagramAsset(
                            asset_id=asset_id,
                            question_number=q.question_number,
                            page_number=p_num,
                            bbox=stem_bbox,
                            asset_type="vector_math_stem_crop",
                            file_path=str(out_file),
                            sha256_hash=sha_hex,
                            width_px=int(stem_bbox.width * (crop_dpi / 72.0)),
                            height_px=int(stem_bbox.height * (crop_dpi / 72.0)),
                            target_role="question",
                            is_matrix_diagram=False,
                        )
                        q.image_url = str(out_file)
                        q.is_visual_verified = False
                        if q_asset not in q.diagram_assets:
                            q.diagram_assets.append(q_asset)
                    except Exception as exc:
                        logger.warning(
                            "Failed to render 300-DPI stem math crop for Q%d: %s",
                            q.question_number,
                            exc,
                        )

                # 4. Step 8C: Exact-Column Option Crop Rendering (`Q55, Q64, Q67 Opt B/C, Q69, Q75 Opt C`)
                # Never use `opt.bbox.x1 + 90.0` (which spilled from Option B into Option A on Q67)!
                # Compute each option's exact horizontal column interval `[col_left, col_right_bound]`
                # bounded strictly by the next option on the same horizontal row (`next_col_x0 - 2.0`).
                for opt in q.options:
                    if not opt.bbox:
                        continue
                    col_left = max(0.0, opt.bbox.x0 - 4.0)
                    right_neighbors = [
                        other.bbox.x0
                        for other in q.options
                        if other.option_id != opt.option_id
                        and other.bbox is not None
                        and other.bbox.page_number == opt.bbox.page_number
                        and abs(other.bbox.y0 - opt.bbox.y0) <= 14.0
                        and other.bbox.x0 > opt.bbox.x0 + 8.0
                    ]
                    if right_neighbors:
                        col_right_bound = min(right_neighbors) - 5.0
                    else:
                        col_right_bound = min(
                            508.0, max(opt.bbox.x1 + 12.0, opt.bbox.x0 + 115.0)
                        )
                    col_right_bound = max(col_left + 18.0, col_right_bound)

                    # Check if a vector fraction bar or radical box falls strictly inside this option's column
                    # Use tight +-4.5pt vertical window around [opt.bbox.y0, opt.bbox.y1] (Fix 5.1)
                    col_bars = [
                        b
                        for b in p_bars
                        if b.page_number == opt.bbox.page_number
                        and col_left <= ((b.x0 + b.x1) / 2.0) <= col_right_bound
                        and (opt.bbox.y0 - 4.5) <= ((b.y0 + b.y1) / 2.0) <= (opt.bbox.y1 + 4.5)
                    ]
                    col_rads = [
                        r
                        for r in p_rads
                        if r.page_number == opt.bbox.page_number
                        and col_left <= r.x0 <= col_right_bound
                        and (opt.bbox.y0 - 4.5) <= ((r.y0 + r.y1) / 2.0) <= (opt.bbox.y1 + 4.5)
                    ]
                    if col_bars:
                        opt.has_stacked_fraction = True
                        opt.has_unrendered_vector_math = True
                    if col_rads:
                        opt.has_unrendered_vector_math = True

                    opt_is_empty = not (opt.text_en and opt.text_en.strip())
                    # If an option has stacked fractions or unrendered vector math, ensure flattened text is cleared
                    if opt.has_stacked_fraction or opt.has_unrendered_vector_math:
                        opt.text_en = ""
                        opt.text_hi = (
                            None
                            if q.language_mode == LanguageMode.ENGLISH_ONLY
                            else ""
                        )
                        opt_is_empty = True

                    opt_needs_crop = bool(
                        not opt.image_url
                        and (
                            opt_is_empty
                            or opt.has_stacked_fraction
                            or opt.has_unrendered_vector_math
                        )
                    )

                    if opt_needs_crop and pdf_path.exists():
                        all_opt_boxes = [opt.bbox] + col_bars + col_rads
                        min_y0 = min(b.y0 for b in all_opt_boxes)
                        max_y1 = max(b.y1 for b in all_opt_boxes)
                        above_ys = [q.question_bbox.y1] + [
                            other.bbox.y1
                            for other in q.options
                            if other.option_id != opt.option_id
                            and other.bbox is not None
                            and other.bbox.page_number == p_num
                            and other.bbox.y1 <= min_y0 + 0.5
                        ]
                        above_floor_y = max((y for y in above_ys if y <= min_y0 + 0.5), default=None)
                        below_ys = [
                            other.bbox.y0
                            for other in q.options
                            if other.option_id != opt.option_id
                            and other.bbox is not None
                            and other.bbox.page_number == p_num
                            and other.bbox.y0 >= max_y1 - 0.5
                        ]
                        if next_q_y0 is not None and next_q_y0 >= max_y1 - 0.5:
                            below_ys.append(next_q_y0)
                        below_ceil_y = min(below_ys, default=None)

                        slot_y0 = max(0.0, min_y0 - 4.5)
                        if above_floor_y is not None:
                            slot_y0 = min(min_y0, max(slot_y0, above_floor_y + 1.5))
                        slot_y1 = min(840.0, max(max_y1 + 4.5, min_y0 + 16.0))
                        if below_ceil_y is not None:
                            slot_y1 = max(max_y1, min(slot_y1, below_ceil_y - 1.5))

                        slot_bbox = BoundingBox(
                            page_number=p_num,
                            x0=col_left,
                            y0=slot_y0,
                            x1=min(590.0, col_right_bound),
                            y1=slot_y1,
                        )
                        try:
                            diagram_output_dir.mkdir(parents=True, exist_ok=True)
                            png_bytes = self.loader.render_page_region_png_bytes(
                                pdf_path, p_num, bbox=slot_bbox, dpi=crop_dpi
                            )
                            sha_hex = hashlib.sha256(png_bytes).hexdigest()
                            asset_id = f"Q{q.question_number:03d}_P{p_num:02d}_option_{opt.option_id}_katex"
                            out_file = diagram_output_dir / f"{asset_id}.png"
                            out_file.write_bytes(png_bytes)
                            opt_asset = DiagramAsset(
                                asset_id=asset_id,
                                question_number=q.question_number,
                                page_number=p_num,
                                bbox=slot_bbox,
                                asset_type="vector_region_crop",
                                file_path=str(out_file),
                                sha256_hash=sha_hex,
                                width_px=int(slot_bbox.width * (crop_dpi / 72.0)),
                                height_px=int(slot_bbox.height * (crop_dpi / 72.0)),
                                target_role=f"option_{opt.option_id}",
                                is_matrix_diagram=False,
                            )
                            opt.diagram_asset = opt_asset
                            opt.image_url = str(out_file)
                            opt.has_math = True
                            opt.is_visual_verified = False
                            if opt_asset not in q.diagram_assets:
                                q.diagram_assets.append(opt_asset)
                        except Exception as exc:
                            logger.warning(
                                "Failed to render 300-DPI KaTeX option crop for Q%d (%s): %s",
                                q.question_number,
                                opt.option_id,
                                exc,
                            )

    def process_pdf_file(
        self,
        pdf_path: Path | str,
        expected_total_questions: Optional[int] = None,
        exam_date: Optional[str] = None,
        tier: Optional[str] = None,
        shift: Optional[str] = None,
        resume_from_checkpoint: bool = True,
    ) -> PipelineExecutionArtifact:
        """
        End-to-end execution on a local SSC CGL PDF file page-by-page with memory
        controls, vector underline detection, watermark XObject filtering, diagram
        clustering, pure-KaTeX option crop rendering, and SQLite checkpointing.
        """
        path = Path(pdf_path)
        doc_meta = self.classifier.classify_pdf_file(
            path, exam_date=exam_date, tier=tier, shift=shift
        )
        job_id = f"JOB_{doc_meta.sha256_hash[:16]}"

        if doc_meta.overall_category in (
            PDFCategory.CORRUPTED_OR_INCOMPLETE,
            PDFCategory.NOTICE_OR_NON_EXAM,
            PDFCategory.ANSWER_KEY_ONLY,
        ):
            logger.warning(
                "PDF '%s' classified as %s; skipping question extraction.",
                doc_meta.filename,
                doc_meta.overall_category.value,
            )
            return self.process_extracted_questions(
                doc_metadata=doc_meta,
                questions=[],
                expected_total_questions=expected_total_questions or 1,
                write_outputs=True,
            )

        all_lines: List[ReconstructedLine] = []
        active_sec = (
            "SEC_1_REASONING",
            "General Intelligence and Reasoning",
            LanguageMode.BILINGUAL_EN_HI,
        )

        # Track per-page raw drawings, embedded image rects, KaTeX spans, and vector math primitives
        page_vector_clusters: Dict[int, List[Tuple[BoundingBox, bool]]] = {}
        page_image_bboxes: Dict[int, List[Dict[str, Any]]] = {}
        page_katex_spans: Dict[int, List[RichTextSpan]] = {}
        page_fraction_bars: Dict[int, List[BoundingBox]] = {}
        page_radical_boxes: Dict[int, List[BoundingBox]] = {}
        page_line_boxes: Dict[int, List[BoundingBox]] = {}
        page_ocr_confidences: Dict[int, float] = {}
        xref_page_occurrences: Counter[int] = Counter()
        valid_page_count = 0

        for page_cls in doc_meta.page_classifications:
            p_num = page_cls.page_number
            if page_cls.category in (
                PDFCategory.CORRUPTED_OR_INCOMPLETE,
                PDFCategory.NOTICE_OR_NON_EXAM,
            ):
                continue

            valid_page_count += 1
            raw_page = self.loader.extract_page_raw_dict(path, p_num)
            drawings = raw_page.get("drawings") or []
            img_bboxes = raw_page.get("image_bboxes") or []
            page_w = float(raw_page.get("width") or 595.9)
            page_h = float(raw_page.get("height") or 842.0)
            page_image_bboxes[p_num] = img_bboxes

            # Count unique page occurrences per XObject xref so we can filter repeated watermarks/logos (>=50% pages)
            seen_xrefs_on_page = {int(item["xref"]) for item in img_bboxes if "xref" in item}
            for xr in seen_xrefs_on_page:
                xref_page_occurrences[xr] += 1

            # 1a. Detect matrix/table grid border strokes first so horizontal cell borders stay intact during clustering
            grid_border_boxes = self.math_extractor.detect_grid_border_boxes(
                page_number=p_num,
                drawings=drawings,
                page_width=page_w,
                page_height=page_h,
            )

            # 1b. Cluster vector drawings to detect matrix grids (e.g. Q213) and vector figures
            vector_clusters = self.diagram_extractor.cluster_vector_drawings(
                page_number=p_num,
                drawings=drawings,
                page_width=page_w,
                page_height=page_h,
                grid_border_boxes=grid_border_boxes,
            )
            page_vector_clusters[p_num] = vector_clusters
            matrix_boxes = [c_box for c_box, is_mat in vector_clusters if is_mat]

            # 1c. Extract clipped vector math primitives (Bezier 'c' radicals and candidate 're' fraction bars)
            p_rads, raw_p_bars = self.math_extractor.extract_vector_math_primitives(
                page_number=p_num,
                drawings=drawings,
                page_width=page_w,
                page_height=page_h,
                exclude_boxes=matrix_boxes,
            )

            # 2. Parse spans using character-level rawdict intra-span splitting when available (fixes Q74/Q75 HI),
            #    falling back to text_dict, and apply vector underline detection
            raw_dict = raw_page.get("raw_dict")
            if raw_dict and raw_dict.get("blocks"):
                direct_spans = self.loader.parse_spans_from_raw_dict(p_num, raw_dict)
            else:
                direct_spans = self.loader.parse_spans_from_text_dict(
                    p_num, raw_page.get("text_dict", {})
                )

            # Filter candidate fraction bars (Fix 5.1):
            # Reject any `bar` that is a prose underline (a non-KaTeX span directly ON TOP of `bar`
            # with >= 3 alphabetic letters not in `{sin, cos, tan, cot, sec, csc, cosec, log}`)
            # UNLESS a genuine numeric/KaTeX denominator span sits directly below `bar`
            # (`bar.y0 <= sp.bbox.y0 <= bar.y1 + 10.0` with digits/KaTeX/\u200b — NEVER option markers `(A)-(D)`).
            allowed_math_words = {"sin", "cos", "tan", "cot", "sec", "csc", "cosec", "log"}
            p_bars: List[BoundingBox] = []
            for bar in raw_p_bars:
                is_prose_underline = False
                for sp in direct_spans:
                    if sp.bbox.x1 < (bar.x0 - 2.0) or sp.bbox.x0 > (bar.x1 + 2.0):
                        continue
                    if (bar.y0 - 14.0) <= sp.bbox.y0 <= (bar.y1 + 0.5):
                        is_katex_sp = any(
                            kw in sp.font_name.lower()
                            for kw in ("katex", "cmmi", "cmsy", "cmex", "math")
                        )
                        if not is_katex_sp:
                            alpha_words = [
                                w.lower()
                                for w in re.findall(r"[A-Za-z]{2,}", sp.text)
                            ]
                            if any(w not in allowed_math_words for w in alpha_words):
                                is_prose_underline = True
                                break

                has_genuine_denom_below = False
                for sp in direct_spans:
                    if sp.bbox.x1 < (bar.x0 - 3.0) or sp.bbox.x0 > (bar.x1 + 3.0):
                        continue
                    if (bar.y0 - 0.5) <= sp.bbox.y0 <= (bar.y1 + 10.0):
                        st = sp.text.strip()
                        if not st:
                            continue
                        # Never treat option marker tokens ('(', 'A', ')', '(A)', 'A.') as a math denominator!
                        if st in ("(", ")", ".", "✓", "✔") or (
                            len(st) <= 3
                            and st.strip("(). ").upper() in ("A", "B", "C", "D", "E", "F")
                            and not any(
                                kw in sp.font_name.lower()
                                for kw in ("katex", "cmmi", "cmsy", "cmex", "math")
                            )
                        ):
                            continue
                        if (
                            "\u200b" in sp.text
                            or any(ch.isdigit() for ch in st)
                            or any(
                                kw in sp.font_name.lower()
                                for kw in ("katex", "cmmi", "cmsy", "cmex", "math")
                            )
                        ):
                            has_genuine_denom_below = True
                            break

                if is_prose_underline and not has_genuine_denom_below:
                    continue

                has_katex_near = any(
                    not (sp.bbox.x1 < bar.x0 - 4.0 or sp.bbox.x0 > bar.x1 + 4.0)
                    and abs(((sp.bbox.y0 + sp.bbox.y1) / 2.0) - ((bar.y0 + bar.y1) / 2.0)) <= 8.0
                    and (
                        "\u200b" in sp.text
                        or any(kw in sp.font_name.lower() for kw in ("katex", "cmmi", "cmsy", "cmex", "math"))
                    )
                    for sp in direct_spans
                )
                if has_genuine_denom_below or (not is_prose_underline and has_katex_near):
                    p_bars.append(bar)

            # Filter `p_rads` on non-KaTeX pages so outline-font decorative glyph curves
            # (e.g. Testbook 'Test', 'a.'..'d.', currency/bullet paths) are never mistaken for vector radicals.
            if not page_cls.has_katex_or_math_fonts and p_rads:
                p_rads = [
                    rb
                    for rb in p_rads
                    if (
                        rb.width >= 18.0
                        and any(
                            sp.bbox.page_number == p_num
                            and not (sp.bbox.x1 < rb.x0 or sp.bbox.x0 > rb.x1 or sp.bbox.y1 < rb.y0 or sp.bbox.y0 > rb.y1)
                            and ("\u200b" in sp.text or any(ch.isdigit() for ch in sp.text))
                            for sp in direct_spans
                        )
                        and not any(
                            sp.bbox.page_number == p_num
                            and not (sp.bbox.x1 < rb.x0 - 2.0 or sp.bbox.x0 > rb.x1 + 2.0 or sp.bbox.y1 < rb.y0 - 2.0 or sp.bbox.y0 > rb.y1 + 2.0)
                            and sp.text.strip().lower() in ("a.", "b.", "c.", "d.", "1.", "2.", "3.", "4.", "test")
                            for sp in direct_spans
                        )
                    )
                ]

            page_radical_boxes[p_num] = p_rads
            page_fraction_bars[p_num] = p_bars

            h_underline_boxes = self.rich_detector.extract_horizontal_underline_boxes_from_drawings(
                page_number=p_num,
                drawings=drawings,
                matrix_or_table_boxes=matrix_boxes + grid_border_boxes + p_bars,
            )
            if h_underline_boxes:
                if raw_dict and raw_dict.get("blocks"):
                    direct_spans = self.loader.split_spans_at_underline_boxes(
                        p_num, direct_spans, raw_dict, h_underline_boxes
                    )
                direct_spans = self.rich_detector.detect_vector_underlines_on_spans(
                    direct_spans, h_underline_boxes
                )

            # Record KaTeX / math font spans on this page for band grouping
            page_katex_spans[p_num] = [
                sp
                for sp in direct_spans
                if any(
                    kw in sp.font_name.lower()
                    for kw in ("katex", "cmmi", "cmsy", "cmex", "math")
                )
            ]

            direct_lines = self.text_extractor.sort_and_group_spans_into_lines(
                direct_spans,
                fraction_bars=p_bars,
                radical_boxes=p_rads,
                math_extractor=self.math_extractor,
            )
            page_line_boxes[p_num] = [
                ln.bbox for ln in direct_lines if ln.bbox is not None
            ]

            # ADR-002 Revision 2: Only retain UNCONSUMED vector fraction bars and radicals
            # so cleanly collapsed Pure Unicode 2D math questions/options keep image_url = None
            collapse_meta = self.text_extractor.last_collapse_metadata.get(p_num, {})
            if collapse_meta:
                page_fraction_bars[p_num] = list(collapse_meta.get("unconsumed_bars", []))
                page_radical_boxes[p_num] = list(collapse_meta.get("unconsumed_rads", []))

            page_lines = direct_lines
            needs_page_ocr = (
                page_cls.category in (PDFCategory.SCANNED, PDFCategory.IMAGE_ONLY)
                or page_cls.has_corrupted_cmap
                or (
                    page_cls.category == PDFCategory.HYBRID
                    and len(direct_lines) < 3
                )
            )
            if needs_page_ocr and self.ocr_engine.capabilities.has_any_ocr:
                ocr_dpi = self.config.resources.render_dpi or 200
                coord_scale = 72.0 / float(ocr_dpi)
                png_bytes = self.loader.render_page_region_png_bytes(path, p_num, dpi=ocr_dpi)
                ocr_results = self.ocr_engine.run_ocr_on_png_bytes(png_bytes, p_num)
                if ocr_results:
                    page_ocr_confidences[p_num] = sum(
                        r.confidence for r in ocr_results
                    ) / len(ocr_results)
                ocr_reconstructed = [
                    ReconstructedLine(
                        page_number=p_num,
                        text=r.text,
                        bbox=BoundingBox(
                            page_number=p_num,
                            x0=r.bbox.x0 * coord_scale,
                            y0=r.bbox.y0 * coord_scale,
                            x1=r.bbox.x1 * coord_scale,
                            y1=r.bbox.y1 * coord_scale,
                        ),
                    )
                    for r in ocr_results
                ]
                if page_cls.has_corrupted_cmap:
                    # On corrupted ToUnicode CMap pages (e.g. broken Hindi CID), prefer OCR over garbled native spans
                    page_lines = ocr_reconstructed or direct_lines
                else:
                    page_lines = self.text_extractor.merge_hybrid_text_and_ocr(
                        direct_lines, ocr_reconstructed
                    )

            all_lines.extend(page_lines)

            self.database.save_checkpoint(
                CheckpointState(
                    job_id=job_id,
                    source_filename=doc_meta.filename,
                    source_sha256=doc_meta.sha256_hash,
                    total_pages=doc_meta.total_pages,
                    last_completed_page=p_num,
                    extracted_question_count=0,
                    status=PipelineJobStatus.IN_PROGRESS,
                )
            )
            if self.config.resources.enable_gc_per_page:
                gc.collect()

        # Filter out repeated chrome/watermark XObjects (`xref` appearing on >=50% of pages when total_pages >= 2)
        watermark_threshold = max(2, (valid_page_count + 1) // 2) if valid_page_count >= 2 else 999999
        repeated_watermark_xrefs = {
            xr for xr, count in xref_page_occurrences.items() if count >= watermark_threshold
        }

        page_candidate_regions: Dict[int, List[Tuple[BoundingBox, str, bool]]] = {}
        for p_num, v_clusters in page_vector_clusters.items():
            regions: List[Tuple[BoundingBox, str, bool]] = []
            for v_box, is_matrix in v_clusters:
                regions.append((v_box, "vector_region_crop", is_matrix))
            for img_entry in page_image_bboxes.get(p_num, []):
                xr = int(img_entry.get("xref", 0))
                if xr in repeated_watermark_xrefs:
                    continue
                raw_b = img_entry.get("bbox")
                if raw_b and len(raw_b) == 4:
                    ib = BoundingBox(p_num, float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3]))
                    if (
                        ((ib.width >= 26.0 and ib.height >= 8.0) or (ib.width >= 18.0 and ib.height >= 20.0))
                        and not (ib.width <= 24.0 and ib.height <= 18.0)
                        and ib.y0 >= 3.0
                        and ib.y1 <= 855.0
                    ):
                        regions.append((ib, "embedded_raster", False))
            if regions:
                page_candidate_regions[p_num] = regions

        # Extract Testbook/mock Answers + Explanations appendix (if present) so it feeds
        # `external_answer_table` instead of creating spurious post-exam question blocks.
        cleaned_lines, testbook_answer_table, testbook_explanations = (
            self.layout_analyzer.split_testbook_questions_and_answers(all_lines)
        )

        blocks: List[PageRegionBlock] = (
            self.layout_analyzer.segment_lines_into_blocks(
                cleaned_lines,
                initial_section=active_sec,
                page_fraction_bars=page_fraction_bars,
                page_radical_boxes=page_radical_boxes,
            )
        )
        primary_method = (
            ExtractionMethod.VECTOR_MATH_RECONSTRUCTOR
            if any(p.has_katex_or_math_fonts for p in doc_meta.page_classifications)
            else ExtractionMethod.PYMUPDF_SPANS
        )
        questions = self.question_parser.parse_blocks_into_questions(
            blocks=blocks,
            source_filename=doc_meta.filename,
            source_sha256=doc_meta.sha256_hash,
            extraction_method=primary_method,
            page_fraction_bars=page_fraction_bars,
            page_radical_boxes=page_radical_boxes,
        )

        # Normalize document-level language mode for single-language TCS/Testbook sheets
        # (ENGLISH_ONLY or HINDI_ONLY) while preserving strict BILINGUAL_EN_HI on bilingual papers.
        self._apply_document_language_governance(questions, testbook_explanations)

        # Bind vector matrix diagrams, non-watermark embedded images, stem math crops, and exact-column option crops
        diagram_dir = self.config.paths.output_cbt_dir / "assets" / Path(doc_meta.filename).stem
        self._bind_page_diagrams_and_katex_crops_to_questions(
            questions=questions,
            page_candidate_regions=page_candidate_regions,
            page_katex_spans=page_katex_spans,
            pdf_path=path,
            diagram_output_dir=diagram_dir,
            page_fraction_bars=page_fraction_bars,
            page_radical_boxes=page_radical_boxes,
            page_line_boxes=page_line_boxes,
        )

        if page_ocr_confidences:
            for q in questions:
                if q.source_page in page_ocr_confidences:
                    q.ocr_confidence = round(page_ocr_confidences[q.source_page], 4)
                    if not q.ocr_extracted_text and q.text_en:
                        q.ocr_extracted_text = q.text_en

        artifact = self.process_extracted_questions(
            doc_metadata=doc_meta,
            questions=questions,
            expected_total_questions=expected_total_questions,
            external_answer_table=testbook_answer_table or None,
            write_outputs=True,
            source_pdf_path=path,
        )

        final_job_status = (
            PipelineJobStatus.COMPLETED_READY
            if artifact.quality_report.is_ready_for_publish
            else PipelineJobStatus.COMPLETED_BLOCKED
        )
        self.database.save_checkpoint(
            CheckpointState(
                job_id=job_id,
                source_filename=doc_meta.filename,
                source_sha256=doc_meta.sha256_hash,
                total_pages=doc_meta.total_pages,
                last_completed_page=doc_meta.total_pages,
                extracted_question_count=len(artifact.questions),
                status=final_job_status,
            )
        )
        return artifact

    def run_diagnostic_fixture_verification(
        self,
        enable_self_correction: bool = True,
        shift_size: int = 10,
        start_original_number: int = 201,
    ) -> Dict[str, Any]:
        """
        Execute the actual Python verification, AI-First Hybrid Router, Self-Correction Engine,
        U7CBTFormatter, SchemaValidator, and 9-Layer Zero-Tolerance Quality Gate on an isolated
        diagnostic verification fixture (including 01 Oct 2026 Tier-1 Shift 1 regression patterns:
        detached KaTeX math, multi-line option split failure, HTML underline residue, Section 4
        Hindi leak, and non-1-indexed original numbering Q201+).
        Explicitly tagged `isDiagnosticFixture: True` so it is never confused with a live PDF run.
        """
        doc_meta = SourceDocumentMetadata(
            file_path="tests/fixtures/SSC_CGL_01_Oct_2026_Tier1_Shift1_DiagnosticFixture.pdf",
            filename="SSC_CGL_01_Oct_2026_Tier1_Shift1_DiagnosticFixture.pdf",
            sha256_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            file_size_bytes=2_450_112,
            total_pages=24,
            overall_category=PDFCategory.HYBRID,
            exam_date="2026-10-01",
            tier="Tier-1",
            shift="Shift 1",
        )

        sections = [
            ("SEC_1_REASONING", "General Intelligence and Reasoning", LanguageMode.BILINGUAL_EN_HI),
            ("SEC_2_GA", "General Awareness", LanguageMode.BILINGUAL_EN_HI),
            ("SEC_3_QUANT", "Quantitative Aptitude", LanguageMode.BILINGUAL_EN_HI),
            ("SEC_4_ENGLISH", "English Comprehension", LanguageMode.ENGLISH_ONLY),
        ]

        questions: List[ExtractedQuestion] = []
        for idx in range(1, shift_size + 1):
            orig_num = start_original_number + idx - 1
            sec_idx = min(3, ((idx - 1) * 4) // max(1, shift_size))
            sec_id, sec_name, lang_mode = sections[sec_idx]
            page_num = ((idx - 1) // 4) + 1
            bbox = BoundingBox(page_num, 36.0, 115.0 + (idx % 4) * 140.0, 550.0, 225.0 + (idx % 4) * 140.0)

            raw_en = f"In the given series (Q.{orig_num}), find the value of {idx} × 15 + 25 = ?"
            text_en = raw_en
            raw_hi: Optional[str] = f"दी गई श्रृंखला (प्रश्न {orig_num}) में {idx} × 15 + 25 का मान ज्ञात कीजिए।"
            text_hi: Optional[str] = raw_hi
            if lang_mode == LanguageMode.ENGLISH_ONLY:
                raw_en = f"Select the most appropriate synonym of the __resilient__ word in item {orig_num}."
                text_en = raw_en
                raw_hi = None
                text_hi = None

            opts = [
                ExtractedOption("A", f"{idx * 15 + 10}", f"{idx * 15 + 10}", f"{idx * 15 + 10}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, f"{idx * 15 + 10}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, False, bbox),
                ExtractedOption("B", f"{idx * 15 + 25}", f"{idx * 15 + 25}", f"{idx * 15 + 25}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, f"{idx * 15 + 25}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, True, bbox),
                ExtractedOption("C", f"{idx * 15 + 30}", f"{idx * 15 + 30}", f"{idx * 15 + 30}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, f"{idx * 15 + 30}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, False, bbox),
                ExtractedOption("D", f"{idx * 15 + 45}", f"{idx * 15 + 45}", f"{idx * 15 + 45}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, f"{idx * 15 + 45}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, False, bbox),
            ]
            raw_lines: List[Any] = [
                ReconstructedLine(page_num, raw_en, bbox),
            ]
            if raw_hi:
                raw_lines.append(ReconstructedLine(page_num, raw_hi, bbox))
            for o in opts:
                raw_lines.append(ReconstructedLine(page_num, f"({o.option_id}) {o.raw_text_en}", bbox))
            raw_lines.append(ReconstructedLine(page_num, "Correct Ans: B", bbox))
            has_katex = False

            # Inject real 01 Oct 2026 Tier-1 Shift 1 defects into specific questions so the Python
            # SourceVerificationEngine and SelfCorrectionEngine genuinely detect and remediate them:
            if idx == 2:
                # Defect 1: Detached KaTeX / raw LaTeX residue
                raw_en = r"If \frac{x^2 + 1}{x} = 5, find \sqrt{x^3} \times 4."
                text_en = raw_en  # Un-normalized LaTeX before self-correction
                has_katex = True
            elif idx == 3 and shift_size >= 4:
                # Defect 2: Collapsed multi-line options with ReconstructedLine objects in raw_source_lines
                raw_lines = [
                    ReconstructedLine(page_num, "Which of the following statements is true regarding prism dispersion?", bbox),
                    ReconstructedLine(page_num, "प्रिज्म विक्षेपण के संबंध में निम्नलिखित में से कौन सा कथन सत्य है?", bbox),
                    ReconstructedLine(page_num, "(A) Violet bends the most (बैंगनी सबसे अधिक मुड़ता है)", bbox),
                    ReconstructedLine(page_num, "(B) Red has the longest wavelength (लाल रंग की तरंगदैर्ध्य सबसे अधिक होती है)", bbox),
                    ReconstructedLine(page_num, "(C) Both I and II follow (I और II दोनों अनुसरण करते हैं)", bbox),
                    ReconstructedLine(page_num, "(D) Neither I nor II follows (न तो I और न ही II अनुसरण करता है) Correct Ans: B", bbox),
                ]
                raw_en = "Which of the following statements is true regarding prism dispersion?"
                text_en = raw_en
                raw_hi = "प्रिज्म विक्षेपण के संबंध में निम्नलिखित में से कौन सा कथन सत्य है?"
                text_hi = raw_hi
                # Initial broken parse only captured 2 options
                opts = opts[:2]
            elif idx == shift_size:
                # Defect 3: Section 4 English Comprehension question with raw HTML <u> tag and leaked textHi
                lang_mode = LanguageMode.ENGLISH_ONLY
                sec_id = "SEC_4_ENGLISH"
                sec_name = "English Comprehension"
                raw_en = "Identify the segment that contains a grammatical error in the <u>underlined phrase</u>."
                text_en = raw_en  # Contains raw HTML <u> before self-correction
                text_hi = "रेखांकित वाक्यांश में व्याकरणिक त्रुटि पहचानें।"  # Illegal Hindi leak in Section 4

            q_obj = ExtractedQuestion(
                question_id=f"DIAG_Q{idx:03d}",
                question_number=idx,
                original_question_number=orig_num,
                original_number_label=f"Q.{orig_num}",
                section_id=sec_id,
                section_name=sec_name,
                language_mode=lang_mode,
                source_filename=doc_meta.filename,
                source_sha256=doc_meta.sha256_hash,
                source_page=page_num,
                question_bbox=bbox,
                reading_order_index=idx,
                raw_text_en=raw_en,
                text_en=text_en,
                raw_text_hi=raw_hi,
                text_hi=text_hi,
                options=opts,
                expected_option_count=4,
                answer_evidence=AnswerEvidence(
                    question_number=idx,
                    selected_option_ids=["B"],
                    source_type=AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
                    source_reference=f"Page {page_num} Official Answer Key Marker Q.{orig_num}",
                    confidence=1.0,
                ),
                has_detached_katex=has_katex,
                native_extracted_text=raw_en,
                raw_source_lines=raw_lines,
            )
            questions.append(q_obj)

        if not enable_self_correction:
            verifications, quality_report = self.quality_gate.evaluate_shift(
                questions=questions,
                source_filename=doc_meta.filename,
                source_sha256=doc_meta.sha256_hash,
                expected_total_questions=shift_size,
            )
            cbt_payload = self.cbt_formatter.format_shift_cbt_payload(
                doc_metadata=doc_meta,
                questions=questions,
                verifications=verifications,
                publish_status=quality_report.publish_status.value,
            )
            schema_outcome = self.schema_validator.validate_cbt_payload(cbt_payload)
            return {
                "isDiagnosticFixture": True,
                "enableSelfCorrection": False,
                "documentMetadata": doc_meta.to_dict(),
                "qualityReport": quality_report.to_dict(),
                "schemaValidation": schema_outcome.to_dict(),
                "verifications": [v.to_dict() for v in verifications],
                "correctionRecords": [],
                "routingDecisions": [
                    self.hybrid_router.classify_question_route(q, doc_meta.overall_category).to_dict()
                    for q in questions
                ],
                "cbtPayload": cbt_payload,
            }

        correction_records: List[CorrectionRecord] = []
        corrected_questions: List[ExtractedQuestion] = []
        routing_decisions: List[QuestionRoutingDecision] = []

        for q in questions:
            decision = self.hybrid_router.classify_question_route(
                q, doc_meta.overall_category
            )
            routing_decisions.append(decision)
            init_ver = self.verification_engine.verify_question(q)
            if init_ver.status != VerificationStatus.VERIFIED:
                fixed_q, final_ver, corr_rec = (
                    self.self_correction.attempt_self_correction(
                        question=q,
                        initial_verification=init_ver,
                        pdf_category=doc_meta.overall_category.value,
                    )
                )
                corrected_questions.append(fixed_q)
                if corr_rec.attempts:
                    correction_records.append(corr_rec)
            else:
                corrected_questions.append(q)

        draft_cbt = self.cbt_formatter.format_shift_cbt_payload(
            doc_metadata=doc_meta,
            questions=corrected_questions,
            publish_status="EVALUATING",
        )
        schema_outcome = self.schema_validator.validate_cbt_payload(draft_cbt)
        verifications, quality_report = self.quality_gate.evaluate_shift(
            questions=corrected_questions,
            source_filename=doc_meta.filename,
            source_sha256=doc_meta.sha256_hash,
            expected_total_questions=shift_size,
            schema_validation_errors=schema_outcome.errors,
        )
        corrected_nums = {
            c.question_number for c in correction_records if c.accepted_correction
        }
        attempt_counts = {
            c.question_number: len(c.attempts) for c in correction_records
        }
        for v in verifications:
            if v.question_number in corrected_nums:
                v.was_self_corrected = True
                if v.question_number not in quality_report.self_corrected_question_numbers:
                    quality_report.self_corrected_question_numbers.append(
                        v.question_number
                    )
            if v.question_number in attempt_counts:
                v.correction_attempts_count = attempt_counts[v.question_number]

        final_cbt = self.cbt_formatter.format_shift_cbt_payload(
            doc_metadata=doc_meta,
            questions=corrected_questions,
            verifications=verifications,
            publish_status=quality_report.publish_status.value,
        )

        return {
            "isDiagnosticFixture": True,
            "enableSelfCorrection": True,
            "documentMetadata": doc_meta.to_dict(),
            "qualityReport": quality_report.to_dict(),
            "schemaValidation": schema_outcome.to_dict(),
            "verifications": [v.to_dict() for v in verifications],
            "correctionRecords": [c.to_dict() for c in correction_records],
            "routingDecisions": [d.to_dict() for d in routing_decisions],
            "cbtPayload": final_cbt,
        }

    def inspect_corpus_inventory(
        self,
        source_dir: Optional[Path | str] = None,
        limit: int = 200,
    ) -> Dict[str, Any]:
        """
        Inspect the local PDF corpus directory (default `config.paths.source_pdf_dir` or
        `D:\\SSC_PYQ_PDFs\\SSC_CGL\\` when configured on Windows) without processing the 796 PDFs,
        and correlate discovered files with SQLite checkpoints.
        """
        target_dir = Path(source_dir) if source_dir else self.config.paths.source_pdf_dir
        checkpoints = self.database.list_checkpoints()
        ckpt_by_name = {c["source_filename"]: c for c in checkpoints}

        if not target_dir.exists():
            return {
                "directoryExists": False,
                "sourceDir": str(target_dir),
                "totalPdfCount": 0,
                "totalSizeBytes": 0,
                "files": [],
                "checkpoints": checkpoints,
                "note": (
                    f"Directory '{target_dir}' not found on this host. "
                    "On Windows, configure U7_SOURCE_PDF_DIR=D:\\SSC_PYQ_PDFs\\SSC_CGL or pass ?sourceDir=..."
                ),
            }

        all_pdfs = sorted(target_dir.rglob("*.pdf"))
        total_bytes = sum(p.stat().st_size for p in all_pdfs if p.is_file())
        files_info: List[Dict[str, Any]] = []

        for p in all_pdfs[: max(1, limit)]:
            st = p.stat()
            ck = ckpt_by_name.get(p.name)
            files_info.append(
                {
                    "filename": p.name,
                    "filePath": str(p.resolve()),
                    "sizeBytes": st.st_size,
                    "checkpointStatus": ck["status"] if ck else "UNPROCESSED",
                    "extractedQuestionCount": ck["extracted_question_count"] if ck else None,
                    "lastUpdated": ck["updated_at"] if ck else None,
                }
            )

        return {
            "directoryExists": True,
            "sourceDir": str(target_dir.resolve()),
            "totalPdfCount": len(all_pdfs),
            "totalSizeBytes": total_bytes,
            "files": files_info,
            "checkpoints": checkpoints,
        }

    def diagnostic_environment_summary(self) -> Dict[str, Any]:
        """Return a complete environment and capability diagnostic report for Antigravity."""
        return {
            "python_version": sys.version,
            "python_executable": sys.executable,
            "target_windows_destination": r"D:\SSC_PYQ_PDFs\pyq_pipeline",
            "config_summary": self.config.summary_dict(),
            "pdf_backends": self.loader.backends,
            "ocr_capabilities": self.ocr_engine.capabilities.to_dict(),
            "gemini_ai_capabilities": self.ai_manager.detector.inspect_capabilities().to_dict(),
            "gemini_token_usage": self.ai_manager.adapter.usage.to_dict(),
            "error_learning_patterns_count": len(
                self.database.load_seed_error_catalog()
            ),
        }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="U7 Academy — Universal SSC CGL PDF-to-CBT Automation Pipeline"
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Run environment, PDF backend, OCR, and Gemini API capability diagnostics.",
    )
    parser.add_argument(
        "--inventory",
        action="store_true",
        help="Inspect local PDF corpus inventory and SQLite checkpoint statuses without processing PDFs.",
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default=None,
        help="Optional PDF corpus directory to inspect with --inventory.",
    )
    parser.add_argument(
        "--run-diagnostic-fixture",
        action="store_true",
        help="Run the real Python verification, self-correction, and 9-layer quality gate on the diagnostic regression fixture and emit JSON.",
    )
    parser.add_argument(
        "--no-self-correction",
        action="store_true",
        help="Disable autonomous self-correction during --run-diagnostic-fixture.",
    )
    parser.add_argument(
        "--fixture-size",
        type=int,
        default=10,
        help="Number of questions in diagnostic fixture run (default: 10).",
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default=None,
        help="Path to a single SSC CGL PDF file to convert and verify.",
    )
    parser.add_argument(
        "--json-full",
        action="store_true",
        help="When used with --pdf, emit the full PipelineExecutionArtifact JSON (metadata, qualityReport, schemaValidation, verifications, correctionRecords, cbtPayload).",
    )
    parser.add_argument(
        "--expected-questions",
        type=int,
        default=None,
        help="Expected total question count for the shift (optional; inferred from source if omitted).",
    )
    parser.add_argument(
        "--disable-ai",
        action="store_true",
        help="Force 100%% deterministic offline mode (disable Gemini API calls).",
    )
    args = parser.parse_args(argv)

    cfg = PipelineConfig()
    if args.disable_ai:
        cfg.ai.enable_ai = False

    pipeline = U7SSCPipeline(cfg)

    if args.check_env:
        diag = pipeline.diagnostic_environment_summary()
        print(json.dumps(diag, indent=2))
        return 0

    if args.inventory:
        inv = pipeline.inspect_corpus_inventory(source_dir=args.source_dir)
        print(json.dumps(inv, indent=2, ensure_ascii=False))
        return 0

    if args.run_diagnostic_fixture:
        out = pipeline.run_diagnostic_fixture_verification(
            enable_self_correction=not args.no_self_correction,
            shift_size=max(4, min(100, args.fixture_size)),
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.pdf:
        artifact = pipeline.process_pdf_file(
            pdf_path=args.pdf,
            expected_total_questions=args.expected_questions,
        )
        if args.json_full:
            full_out = {
                "isDiagnosticFixture": False,
                "documentMetadata": artifact.document_metadata.to_dict(),
                "qualityReport": artifact.quality_report.to_dict(),
                "schemaValidation": artifact.schema_validation.to_dict(),
                "verifications": [v.to_dict() for v in artifact.verifications],
                "correctionRecords": [c.to_dict() for c in artifact.correction_records],
                "routingDecisions": [d.to_dict() for d in artifact.routing_decisions],
                "reportPaths": artifact.report_paths,
                "cbtOutputPath": artifact.cbt_output_path,
                "cbtPayload": artifact.cbt_payload,
            }
            print(json.dumps(full_out, indent=2, ensure_ascii=False))
        else:
            print(json.dumps(artifact.quality_report.to_dict(), indent=2))
        return 0 if artifact.quality_report.is_ready_for_publish else 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
