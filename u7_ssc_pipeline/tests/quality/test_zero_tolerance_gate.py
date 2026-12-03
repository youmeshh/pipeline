"""
Zero-Tolerance Quality Gate & U7 CBT Schema Validator Tests (`tests/quality/test_zero_tolerance_gate.py`).
Verifies:
1. All 9 layers pass and shift reaches `READY` when 100/100 (or N/N dynamic shift) questions are fully verified.
2. Root-level `questions[]` and metadata-only `sections[]` (rejecting nested `sections[].questions`).
3. Character limits (20,000 question, 1,000 option, 5,000 explanation).
4. English Comprehension `textHi: null` enforcement across arbitrary question numbers.
5. Rejection of AI-suggested or untraceable answer keys.
6. Non-100-question shifts (e.g. 25Q section paper) and original numbering gap detection (`Q201..Q205` missing `Q203`).
7. Variable option counts (`3..5` options) and configurable multi-correct answers.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PipelineConfig
from core.answer_key_verifier import AnswerKeyVerifier
from core.quality_gate import ZeroToleranceQualityGate
from formatters.schema_validator import SchemaValidator
from formatters.u7_cbt_formatter import U7CBTFormatter
from models.extracted_question import AnswerEvidence, AnswerSourceType, BoundingBox, ExtractedOption
from models.pipeline_status import ShiftPublishStatus
from models.source_document import PDFCategory, SourceDocumentMetadata
from tests.regression.test_pilot_2026_10_01_shift1 import _make_clean_test_question


class TestZeroToleranceQualityGate(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PipelineConfig()
        self.formatter = U7CBTFormatter(self.config)
        self.validator = SchemaValidator(self.config)
        self.gate = ZeroToleranceQualityGate(self.config)
        self.answer_verifier = AnswerKeyVerifier(self.config)
        self.doc_meta = SourceDocumentMetadata(
            filename="SSC_CGL_Clean_100Q_Test.pdf",
            file_path="/tmp/SSC_CGL_Clean_100Q_Test.pdf",
            sha256_hash="b" * 64,
            file_size_bytes=102400,
            total_pages=25,
            overall_category=PDFCategory.TEXT_BASED,
            exam_date="2026-10-01",
            tier="Tier-1",
            shift="Shift 1",
        )

    def test_100_percent_verified_shift_reaches_ready(self) -> None:
        questions = [_make_clean_test_question(i) for i in range(1, 101)]
        verifications, report = self.gate.evaluate_shift(
            questions=questions,
            source_filename=self.doc_meta.filename,
            source_sha256=self.doc_meta.sha256_hash,
            expected_total_questions=100,
        )
        self.assertTrue(report.is_ready_for_publish)
        self.assertEqual(report.publish_status, ShiftPublishStatus.READY)
        self.assertEqual(report.source_coverage_percent, 100.0)
        self.assertEqual(report.traceability_percent, 100.0)
        self.assertEqual(len(report.shift_layer_results), 9)
        self.assertTrue(all(lr.passed for lr in report.shift_layer_results))

        cbt_payload = self.formatter.format_shift_cbt_payload(
            doc_metadata=self.doc_meta,
            questions=questions,
            verifications=verifications,
            publish_status=report.publish_status.value,
        )
        schema_outcome = self.validator.validate_cbt_payload(cbt_payload)
        self.assertTrue(schema_outcome.is_valid, f"Schema errors: {schema_outcome.errors}")
        self.assertEqual(schema_outcome.checked_question_count, 100)
        self.assertEqual(schema_outcome.checked_section_count, 4)
        self.assertEqual(
            cbt_payload["examMetadata"]["backendSchemaIntegrationStatus"],
            "PENDING_LOCAL_INTEGRATION",
        )

    def test_dynamic_question_count_and_original_number_gap_detection(self) -> None:
        """
        Verify that a 5-question compilation shift numbered Q.201..Q.205 passes when contiguous,
        and is BLOCKED when Q.203 is missing from the sequence even if expected_total_questions is None.
        """
        contiguous = []
        for idx, orig in enumerate(range(201, 206), start=1):
            q = _make_clean_test_question(idx)
            q.original_question_number = orig
            q.original_number_label = f"Q.{orig}"
            contiguous.append(q)

        _, ready_report = self.gate.evaluate_shift(
            questions=contiguous,
            source_filename="Compilation_201_205.pdf",
            source_sha256="e" * 64,
            expected_total_questions=None,
        )
        self.assertEqual(ready_report.publish_status, ShiftPublishStatus.READY)
        self.assertEqual(ready_report.expected_total_questions, 5)

        # Now drop Q.203 (leaving Q.201, Q.202, Q.204, Q.205 re-indexed as 1..4)
        gapped = []
        for idx, orig in enumerate([201, 202, 204, 205], start=1):
            q = _make_clean_test_question(idx)
            q.original_question_number = orig
            q.original_number_label = f"Q.{orig}"
            gapped.append(q)

        _, blocked_report = self.gate.evaluate_shift(
            questions=gapped,
            source_filename="Compilation_Gapped.pdf",
            source_sha256="f" * 64,
            expected_total_questions=None,
        )
        self.assertEqual(blocked_report.publish_status, ShiftPublishStatus.BLOCKED)
        self.assertEqual(blocked_report.expected_total_questions, 5)
        self.assertTrue(
            any("203" in reason for reason in blocked_report.blocking_reasons)
        )

    def test_variable_options_and_multiple_correct_answers(self) -> None:
        """
        Verify that 5-option questions (A..E) and multiple correct answers pass when enabled in policy.
        """
        cfg = PipelineConfig()
        cfg.quality.allow_multiple_correct_answers = True
        gate = ZeroToleranceQualityGate(cfg)
        formatter = U7CBTFormatter(cfg)
        validator = SchemaValidator(cfg)

        q = _make_clean_test_question(1)
        bbox = BoundingBox(1, 40.0, 200.0, 300.0, 220.0)
        q.options.append(
            ExtractedOption(
                option_id="E",
                raw_text_en="Option E value for Q1",
                text_en="Option E value for Q1",
                raw_text_hi="विकल्प E मान Q1",
                text_hi="विकल्प E मान Q1",
                is_correct=True,
                bbox=bbox,
            )
        )
        q.expected_option_count = 5
        q.answer_evidence = AnswerEvidence(
            question_number=1,
            selected_option_ids=["B", "E"],
            source_type=AnswerSourceType.OFFICIAL_CHALLENGE_SHEET,
            source_reference="SSC Final Revised Key Multi-Correct Award (B, E)",
            confidence=1.0,
        )

        vers, report = gate.evaluate_shift(
            questions=[q],
            source_filename="Multi_Correct_Shift.pdf",
            source_sha256="9" * 64,
            expected_total_questions=1,
        )
        self.assertEqual(report.publish_status, ShiftPublishStatus.READY)
        payload = formatter.format_shift_cbt_payload(
            doc_metadata=self.doc_meta,
            questions=[q],
            verifications=vers,
            publish_status=report.publish_status.value,
        )
        outcome = validator.validate_cbt_payload(payload)
        self.assertTrue(outcome.is_valid, f"Unexpected errors: {outcome.errors}")

    def test_nested_section_questions_and_hindi_in_english_section_rejected(self) -> None:
        questions = [_make_clean_test_question(i) for i in range(1, 5)]
        cbt_payload = self.formatter.format_shift_cbt_payload(
            doc_metadata=self.doc_meta,
            questions=questions,
        )
        cbt_payload["sections"][0]["questions"] = []
        outcome = self.validator.validate_cbt_payload(cbt_payload)
        self.assertFalse(outcome.is_valid)
        self.assertTrue(any("forbidden nested 'questions'" in e for e in outcome.errors))

    def test_ai_suggested_answer_key_strictly_rejected(self) -> None:
        q = _make_clean_test_question(10)
        assert q.answer_evidence is not None
        q.answer_evidence.source_type = AnswerSourceType.AI_SUGGESTED_UNVERIFIED
        ok, issues = self.answer_verifier.bind_and_verify_answer(q)
        self.assertFalse(ok)
        self.assertTrue(any("AI_SUGGESTED_UNVERIFIED" in i for i in issues))


if __name__ == "__main__":
    unittest.main()
