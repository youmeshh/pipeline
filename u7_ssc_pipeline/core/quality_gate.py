"""
9-Layer Zero-Tolerance Quality Gate (`core/quality_gate.py`)
Implements the 9 independent validation layers required by the U7 Academy specification:
Layer 1: Extraction completeness.
Layer 2: Text and option verification.
Layer 3: Mathematical verification.
Layer 4: Diagram verification.
Layer 5: Rich-text verification.
Layer 6: Answer-key verification.
Layer 7: Schema verification.
Layer 8: Duplicate and sequence verification.
Layer 9: Final publishing gate.

A shift reaches `READY` if and only if all 9 mandatory layers pass with 0 unresolved errors.
Otherwise the entire shift remains `BLOCKED`.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

from config import PipelineConfig
from core.source_verification_engine import SourceVerificationEngine
from models.extracted_question import ExtractedQuestion
from models.pipeline_status import ShiftPublishStatus, ShiftQualityReport
from models.verification_result import (
    LayerValidationResult,
    QuestionVerificationResult,
    VerificationStatus,
)


class ZeroToleranceQualityGate:
    """
    Executes all 9 independent validation layers across a shift's extracted questions
    and determines whether the shift is `READY` or `BLOCKED`.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        verification_engine: Optional[SourceVerificationEngine] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.verification_engine = verification_engine or SourceVerificationEngine(
            self.config
        )

    def evaluate_shift(
        self,
        questions: List[ExtractedQuestion],
        source_filename: str,
        source_sha256: str,
        expected_total_questions: int = 100,
        schema_validation_errors: Optional[List[str]] = None,
    ) -> Tuple[List[QuestionVerificationResult], ShiftQualityReport]:
        """
        Verify every question across all 9 layers and return
        `(per_question_results, shift_quality_report)`.
        """
        per_q_results: List[QuestionVerificationResult] = [
            self.verification_engine.verify_question(q) for q in questions
        ]
        q_by_num: Dict[int, ExtractedQuestion] = {
            q.question_number: q for q in questions
        }

        # Check for duplicate question numbers or duplicate question stem texts
        num_counts = Counter(q.question_number for q in questions)
        stem_counts = Counter(
            q.text_en.strip().lower() for q in questions if q.text_en.strip()
        )

        for res in per_q_results:
            q = q_by_num[res.question_number]
            if num_counts[res.question_number] > 1 or (
                q.text_en.strip()
                and stem_counts[q.text_en.strip().lower()] > 1
            ):
                res.status = VerificationStatus.DUPLICATE
                res.blocking_errors.append(
                    f"Duplicate question number or duplicate stem text detected for Q{res.question_number}."
                )

        # Build the 9 shift-level validation layers
        shift_layers: List[LayerValidationResult] = []

        # Layer 1: Extraction completeness
        expected_nums = set(range(1, expected_total_questions + 1))
        actual_nums = {q.question_number for q in questions}
        missing_nums = sorted(expected_nums - actual_nums)
        l1_issues = (
            [f"Missing question numbers: {missing_nums}"] if missing_nums else []
        )
        if len(questions) != expected_total_questions:
            l1_issues.append(
                f"Expected {expected_total_questions} questions, extracted {len(questions)}."
            )
        shift_layers.append(
            LayerValidationResult(
                layer_number=1,
                layer_name="Extraction Completeness",
                passed=(len(l1_issues) == 0),
                status=(
                    VerificationStatus.VERIFIED
                    if not l1_issues
                    else VerificationStatus.MISSING
                ),
                issues=l1_issues,
                metrics={
                    "expected_count": expected_total_questions,
                    "extracted_count": len(questions),
                    "missing_count": len(missing_nums),
                },
            )
        )

        # Layer 2: Text and option verification
        l2_issues = [
            f"Q{r.question_number}: {c.discrepancy_reason}"
            for r in per_q_results
            for c in r.comparisons
            if c.field_name
            in ("question_text_en", "options_A_B_C_D", "english_section_hindi_null_rule")
            and not c.matches
        ]
        shift_layers.append(
            LayerValidationResult(
                layer_number=2,
                layer_name="Text and Option Verification",
                passed=(len(l2_issues) == 0),
                status=(
                    VerificationStatus.VERIFIED
                    if not l2_issues
                    else VerificationStatus.MISMATCH
                ),
                issues=l2_issues,
            )
        )

        # Layer 3: Mathematical verification
        l3_issues = [
            f"Q{r.question_number}: {c.discrepancy_reason}"
            for r in per_q_results
            for c in r.comparisons
            if c.field_name == "mathematical_expressions" and not c.matches
        ]
        shift_layers.append(
            LayerValidationResult(
                layer_number=3,
                layer_name="Mathematical Verification",
                passed=(len(l3_issues) == 0),
                status=(
                    VerificationStatus.VERIFIED
                    if not l3_issues
                    else VerificationStatus.MISMATCH
                ),
                issues=l3_issues,
            )
        )

        # Layer 4: Diagram verification
        l4_issues = [
            f"Q{r.question_number}: {c.discrepancy_reason}"
            for r in per_q_results
            for c in r.comparisons
            if c.field_name == "visual_diagram_parity" and not c.matches
        ]
        shift_layers.append(
            LayerValidationResult(
                layer_number=4,
                layer_name="Diagram Verification",
                passed=(len(l4_issues) == 0),
                status=(
                    VerificationStatus.VERIFIED
                    if not l4_issues
                    else VerificationStatus.NEEDS_REVIEW
                ),
                issues=l4_issues,
            )
        )

        # Layer 5: Rich-text verification
        l5_issues = [
            f"Q{r.question_number}: {c.discrepancy_reason}"
            for r in per_q_results
            for c in r.comparisons
            if c.field_name == "rich_text_flutter_formatting" and not c.matches
        ]
        shift_layers.append(
            LayerValidationResult(
                layer_number=5,
                layer_name="Rich-Text Verification",
                passed=(len(l5_issues) == 0),
                status=(
                    VerificationStatus.VERIFIED
                    if not l5_issues
                    else VerificationStatus.MISMATCH
                ),
                issues=l5_issues,
            )
        )

        # Layer 6: Answer-key verification
        l6_issues = [
            err
            for r in per_q_results
            for err in r.blocking_errors
            if "answer" in err.lower() or "marked correct" in err.lower()
        ]
        shift_layers.append(
            LayerValidationResult(
                layer_number=6,
                layer_name="Answer-Key Verification",
                passed=(len(l6_issues) == 0),
                status=(
                    VerificationStatus.VERIFIED
                    if not l6_issues
                    else VerificationStatus.NEEDS_REVIEW
                ),
                issues=l6_issues,
            )
        )

        # Layer 7: Schema verification
        l7_issues = list(schema_validation_errors or [])
        for q in questions:
            if len(q.text_en) > self.config.quality.max_question_length:
                l7_issues.append(
                    f"Q{q.question_number} exceeds max question length ({len(q.text_en)} > {self.config.quality.max_question_length})."
                )
            for opt in q.options:
                if len(opt.text_en) > self.config.quality.max_option_length:
                    l7_issues.append(
                        f"Q{q.question_number} Option {opt.option_id} exceeds max option length ({len(opt.text_en)} > {self.config.quality.max_option_length})."
                    )
        shift_layers.append(
            LayerValidationResult(
                layer_number=7,
                layer_name="Schema Verification",
                passed=(len(l7_issues) == 0),
                status=(
                    VerificationStatus.VERIFIED
                    if not l7_issues
                    else VerificationStatus.FAILED
                ),
                issues=l7_issues,
            )
        )

        # Layer 8: Duplicate and sequence verification
        l8_issues = [
            f"Q{r.question_number}: Duplicate detected."
            for r in per_q_results
            if r.status == VerificationStatus.DUPLICATE
        ]
        sorted_nums = [q.question_number for q in questions]
        if sorted_nums != sorted(sorted_nums):
            l8_issues.append("Questions are not ordered in strictly ascending sequence.")
        shift_layers.append(
            LayerValidationResult(
                layer_number=8,
                layer_name="Duplicate and Sequence Verification",
                passed=(len(l8_issues) == 0),
                status=(
                    VerificationStatus.VERIFIED
                    if not l8_issues
                    else VerificationStatus.DUPLICATE
                ),
                issues=l8_issues,
            )
        )

        # Tally per-question statuses
        status_counts: Dict[str, int] = {
            VerificationStatus.VERIFIED.value: 0,
            VerificationStatus.MISMATCH.value: 0,
            VerificationStatus.NEEDS_REVIEW.value: 0,
            VerificationStatus.MISSING.value: len(missing_nums),
            VerificationStatus.DUPLICATE.value: 0,
            VerificationStatus.FAILED.value: 0,
        }
        unresolved_q_nums: List[int] = []
        self_corrected_q_nums: List[int] = []

        for r in per_q_results:
            status_counts[r.status.value] = status_counts.get(r.status.value, 0) + 1
            if r.status != VerificationStatus.VERIFIED:
                unresolved_q_nums.append(r.question_number)
            if r.was_self_corrected:
                self_corrected_q_nums.append(r.question_number)

        # Layer 9: Final publishing gate
        all_prior_layers_passed = all(layer.passed for layer in shift_layers)
        all_questions_verified = (
            status_counts[VerificationStatus.VERIFIED.value] == expected_total_questions
            and len(unresolved_q_nums) == 0
            and len(missing_nums) == 0
        )
        gate_passed = all_prior_layers_passed and all_questions_verified

        l9_issues: List[str] = []
        if not gate_passed:
            l9_issues.append(
                f"Zero-Tolerance Publishing Gate BLOCKED: "
                f"{status_counts[VerificationStatus.VERIFIED.value]}/{expected_total_questions} VERIFIED, "
                f"{len(unresolved_q_nums)} unresolved, {len(missing_nums)} missing."
            )

        shift_layers.append(
            LayerValidationResult(
                layer_number=9,
                layer_name="Final Publishing Gate",
                passed=gate_passed,
                status=(
                    VerificationStatus.VERIFIED
                    if gate_passed
                    else VerificationStatus.FAILED
                ),
                issues=l9_issues,
            )
        )

        traceable_count = sum(
            1
            for q in questions
            if q.source_filename
            and q.source_sha256
            and q.question_bbox is not None
            and q.question_bbox.is_valid()
        )
        coverage_pct = (
            (len(questions) / max(1, expected_total_questions)) * 100.0
        )
        trace_pct = (
            (traceable_count / max(1, len(questions))) * 100.0 if questions else 0.0
        )

        blocking_reasons = [
            issue for layer in shift_layers for issue in layer.issues
        ]

        report = ShiftQualityReport(
            source_filename=source_filename,
            source_sha256=source_sha256,
            expected_total_questions=expected_total_questions,
            extracted_total_questions=len(questions),
            publish_status=(
                ShiftPublishStatus.READY
                if gate_passed
                else ShiftPublishStatus.BLOCKED
            ),
            status_counts=status_counts,
            shift_layer_results=shift_layers,
            blocking_reasons=blocking_reasons,
            unresolved_question_numbers=sorted(set(unresolved_q_nums + missing_nums)),
            self_corrected_question_numbers=sorted(self_corrected_q_nums),
            source_coverage_percent=coverage_pct,
            traceability_percent=trace_pct,
        )

        return per_q_results, report
