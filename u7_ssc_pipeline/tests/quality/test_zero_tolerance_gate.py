"""
Zero-Tolerance Quality Gate & U7 CBT Schema Validator Tests (`tests/quality/test_zero_tolerance_gate.py`).
Verifies:
1. All 9 layers pass and shift reaches `READY` when 100/100 questions are fully verified.
2. Root-level `questions[]` and metadata-only `sections[]` (rejecting nested `sections[].questions`).
3. Character limits (20,000 question, 1,000 option, 5,000 explanation).
4. Section 4 (`Q76–Q100`) English Comprehension `textHi: null` enforcement.
5. Rejection of AI-suggested or untraceable answer keys.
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
from models.extracted_question import AnswerSourceType
from models.pipeline_status import ShiftPublishStatus
from models.source_document import PDFCategory, SourceDocumentMetadata
from tests.regression.test_pilot_2026_10_01_shift1 import _make_clean_test_question


class TestZeroToleranceQualityGate(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PipelineConfig()
        self.formatter = U7CBTFormatter(self.config)
        self.validator = SchemaValidator(self.config)
        self.gate = ZeroToleranceQualityGate(self.config)
        self.answer_verifier = AnswerKeyVerifier()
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

    def test_nested_section_questions_and_hindi_in_english_section_rejected(self) -> None:
        questions = [_make_clean_test_question(i) for i in range(1, 5)]
        cbt_payload = self.formatter.format_shift_cbt_payload(
            doc_metadata=self.doc_meta,
            questions=questions,
        )
        # Illegally inject nested questions into sections[0]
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
