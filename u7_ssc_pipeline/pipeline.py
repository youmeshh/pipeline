"""
U7 ACADEMY — UNIVERSAL SSC CGL PDF-TO-CBT AUTOMATION PIPELINE
Master Orchestrator & CLI Entry Point (`pipeline.py`)

Target Hardware Profile:
- Windows 10 64-bit, Python 3.10.11 (64-bit)
- 4 CPU cores, ~7.8 GB RAM, No NVIDIA GPU

Features:
- Page-by-page memory-controlled PDF classification and extraction
- Checkpointing and safe job resume via SQLite (`LocalPipelineDatabase`)
- Selective Google Gemini API integration with strict offline fallback
- Autonomous Self-Correction Engine with before/after evidence tracking
- 9-Layer Zero-Tolerance Quality Gate (`READY` vs `BLOCKED`)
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
    BoundingBox,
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
        self.rich_detector = RichTextDetector()
        self.question_parser = QuestionParser(self.config)
        self.answer_verifier = AnswerKeyVerifier()
        self.verification_engine = SourceVerificationEngine(
            self.config, self.answer_verifier
        )
        self.ai_manager = AIManager(self.config)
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
        expected_total_questions: int = 100,
        external_answer_table: Optional[Dict[int, Any]] = None,
        write_outputs: bool = True,
    ) -> PipelineExecutionArtifact:
        """
        Execute answer verification, source verification, autonomous self-correction,
        U7 CBT schema formatting, 9-layer Zero-Tolerance Quality Gate evaluation,
        and HTML/JSON/CSV report generation on extracted questions.
        """
        self.config.paths.ensure_runtime_dirs()

        if external_answer_table:
            for q in questions:
                self.answer_verifier.bind_and_verify_answer(
                    q, external_answer_table=external_answer_table
                )

        corrected_questions: List[ExtractedQuestion] = []
        correction_records: List[CorrectionRecord] = []

        for q in questions:
            initial_ver = self.verification_engine.verify_question(q)
            if initial_ver.status != VerificationStatus.VERIFIED:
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
            quality_report=quality_report,
            cbt_payload=final_cbt,
            schema_validation=schema_outcome,
            report_paths=report_paths,
            cbt_output_path=cbt_output_path,
        )

    def process_pdf_file(
        self,
        pdf_path: Path | str,
        expected_total_questions: int = 100,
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

        all_lines: List[ReconstructedLine] = []
        active_sec = (
            "SEC_1_REASONING",
            "General Intelligence and Reasoning",
            LanguageMode.BILINGUAL_EN_HI,
        )

        for page_cls in doc_meta.page_classifications:
            p_num = page_cls.page_number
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

    def diagnostic_environment_summary(self) -> Dict[str, Any]:
        """Return a complete environment and capability diagnostic report for Antigravity."""
        return {
            "python_version": sys.version,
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
        "--pdf",
        type=str,
        default=None,
        help="Path to a single SSC CGL PDF file to convert and verify.",
    )
    parser.add_argument(
        "--expected-questions",
        type=int,
        default=100,
        help="Expected total question count for the shift (default: 100).",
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
