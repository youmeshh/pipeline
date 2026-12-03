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
- Checkpointing and safe job resume via SQLite (`LocalPipelineDatabase`)
- Selective & Primary Google Gemini API integration with SHA-256 response cache, fallback model,
  token/USD cost tracking, and strict offline fallback
- Autonomous Self-Correction Engine with real re-extraction from `raw_source_lines`
- 9-Layer Zero-Tolerance Quality Gate (`READY` vs `BLOCKED`) supporting dynamic question counts
  and non-1-indexed original numbering (`Q201..Q300`, `Q2101..Q2200`)
- Configurable U7 CBT JSON formatting (`FullTest.js` schema adapter)
- Side-by-side HTML, JSON, and CSV verification reports
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai.ai_manager import AIManager
from config import PipelineConfig, configure_structured_logger
from core.answer_key_verifier import AnswerKeyVerifier
from core.diagram_extractor import DiagramExtractor
from core.hybrid_router import HybridExtractionRouter, QuestionRoutingDecision
from core.layout_analyzer import LayoutAnalyzer, PageRegionBlock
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
    ExtractedOption,
    ExtractedQuestion,
    ExtractionMethod,
    LanguageMode,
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

    def process_extracted_questions(
        self,
        doc_metadata: SourceDocumentMetadata,
        questions: List[ExtractedQuestion],
        expected_total_questions: Optional[int] = None,
        external_answer_table: Optional[Dict[int, Any]] = None,
        enable_self_correction: bool = True,
        write_outputs: bool = True,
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
            enriched_q, decision = self.hybrid_router.route_and_enrich_question(
                q, page_category=doc_metadata.overall_category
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
                fixed_q, final_ver, corr_rec = (
                    self.self_correction.attempt_self_correction(
                        question=q,
                        initial_verification=initial_ver,
                        pdf_category=doc_metadata.overall_category.value,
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
        controls and SQLite checkpointing.
        """
        path = Path(pdf_path)
        doc_meta = self.classifier.classify_pdf_file(
            path, exam_date=exam_date, tier=tier, shift=shift
        )
        job_id = f"JOB_{doc_meta.sha256_hash[:16]}"

        if doc_meta.overall_category in (
            PDFCategory.CORRUPTED_OR_INCOMPLETE,
            PDFCategory.NOTICE_OR_NON_EXAM,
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

        for page_cls in doc_meta.page_classifications:
            p_num = page_cls.page_number
            if page_cls.category in (
                PDFCategory.CORRUPTED_OR_INCOMPLETE,
                PDFCategory.NOTICE_OR_NON_EXAM,
            ):
                continue

            raw_page = self.loader.extract_page_raw_dict(path, p_num)

            direct_spans = self.loader.parse_spans_from_text_dict(
                p_num, raw_page.get("text_dict", {})
            )
            direct_lines = self.text_extractor.sort_and_group_spans_into_lines(
                direct_spans
            )

            page_lines = direct_lines
            if page_cls.category in (
                PDFCategory.SCANNED,
                PDFCategory.IMAGE_ONLY,
                PDFCategory.HYBRID,
            ) and self.ocr_engine.capabilities.has_any_ocr:
                png_bytes = self.loader.render_page_region_png_bytes(path, p_num)
                ocr_results = self.ocr_engine.run_ocr_on_png_bytes(png_bytes, p_num)
                ocr_reconstructed = [
                    ReconstructedLine(
                        page_number=p_num,
                        text=r.text,
                        bbox=r.bbox,
                    )
                    for r in ocr_results
                ]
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

        blocks: List[PageRegionBlock] = (
            self.layout_analyzer.segment_lines_into_blocks(
                all_lines, initial_section=active_sec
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
        )

        artifact = self.process_extracted_questions(
            doc_metadata=doc_meta,
            questions=questions,
            expected_total_questions=expected_total_questions,
            write_outputs=True,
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
            bbox = BoundingBox(page_num, 40.0, 60.0 + (idx % 4) * 140.0, 550.0, 180.0 + (idx % 4) * 140.0)

            raw_en = f"In the given series (Q.{orig_num}), find the value of {idx} × 15 + 25 = ?"
            text_en = raw_en
            raw_hi: Optional[str] = f"दी गई श्रृंखला (प्रश्न {orig_num}) में {idx} × 15 + 25 का मान ज्ञात कीजिए।"
            text_hi: Optional[str] = raw_hi
            if lang_mode == LanguageMode.ENGLISH_ONLY:
                raw_en = f"Select the most appropriate synonym of the [underline:resilient] word in item {orig_num}."
                text_en = raw_en
                raw_hi = None
                text_hi = None

            opts = [
                ExtractedOption("A", f"{idx * 15 + 10}", f"{idx * 15 + 10}", f"{idx * 15 + 10}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, f"{idx * 15 + 10}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, False, bbox),
                ExtractedOption("B", f"{idx * 15 + 25}", f"{idx * 15 + 25}", f"{idx * 15 + 25}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, f"{idx * 15 + 25}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, True, bbox),
                ExtractedOption("C", f"{idx * 15 + 30}", f"{idx * 15 + 30}", f"{idx * 15 + 30}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, f"{idx * 15 + 30}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, False, bbox),
                ExtractedOption("D", f"{idx * 15 + 45}", f"{idx * 15 + 45}", f"{idx * 15 + 45}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, f"{idx * 15 + 45}" if lang_mode != LanguageMode.ENGLISH_ONLY else None, False, bbox),
            ]
            raw_lines = [raw_en] + ([raw_hi] if raw_hi else []) + [f"({o.option_id}) {o.raw_text_en}" for o in opts]
            has_katex = False

            # Inject real 01 Oct 2026 Tier-1 Shift 1 defects into specific questions so the Python
            # SourceVerificationEngine and SelfCorrectionEngine genuinely detect and remediate them:
            if idx == 2:
                # Defect 1: Detached KaTeX / raw LaTeX residue
                raw_en = r"If \frac{x^2 + 1}{x} = 5, find \sqrt{x^3} \times 4."
                text_en = raw_en  # Un-normalized LaTeX before self-correction
                has_katex = True
            elif idx == 3 and shift_size >= 4:
                # Defect 2: Collapsed multi-line options where initial extraction missed options C and D
                raw_lines = [
                    "Which of the following statements is true regarding prism dispersion?",
                    "प्रिज्म विक्षेपण के संबंध में निम्नलिखित में से कौन सा कथन सत्य है?",
                    "(A) Violet bends the most / बैंगनी सबसे अधिक मुड़ता है",
                    "(B) Red has the longest wavelength / लाल रंग की तरंगदैर्ध्य सबसे अधिक होती है",
                    "(C) Both I and II follow / I और II दोनों अनुसरण करते हैं",
                    "(D) Neither I nor II follows / न तो I और न ही II अनुसरण करता है",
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
                    source_reference=f"Page {page_num} Official Green Badge Q.{orig_num}",
                    confidence=1.0,
                ),
                has_detached_katex=has_katex,
                native_extracted_text=raw_en,
                raw_source_lines=raw_lines,
            )
            questions.append(q_obj)

        # Notice: If self-correction is disabled, we do NOT run HybridExtractionRouter's auto-sanitizer
        # on the intentionally un-normalized defects so the caller can see the raw initial failures!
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

        # When enable_self_correction=True, run initial verification first so SelfCorrectionEngine
        # captures the genuine before/after audit records for Q2, Q3, and Q_last!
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

    def diagnostic_environment_summary(self) -> Dict[str, Any]:
        """Return a complete environment and capability diagnostic report for Antigravity."""
        return {
            "python_version": sys.version,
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
        print(json.dumps(artifact.quality_report.to_dict(), indent=2))
        return 0 if artifact.quality_report.is_ready_for_publish else 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
