"""
9-Layer Zero-Tolerance Quality Gate (`core/quality_gate.py`)
Upgraded to address Defect C (Hardcoded Question Count & Numbering) & Defect G (Genuine Zero-Tolerance Quality Gate):
- Does NOT assume every shift has 100 questions or 25 questions per section.
- Supports dynamic expected question count inference from source evidence when `expected_total_questions` is `None`,
  while also supporting explicit shift expectations (e.g., 25, 50, 60, 100, 200).
- Validates both normalized sequential CBT numbering (`1..N`) AND original PDF numbering sequence continuity
  (e.g., `Q201..Q300` or `Q2101..Q2200`), detecting any gaps in the original numbering range.
- Tamper-proof verification: always executes `self.verification_engine.verify_question(q)` freshly on every question
  so simulated results, manually altered status labels, or AI confidence scores can NEVER bypass the gate.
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

    @staticmethod
    def infer_expected_question_sequence(
        questions: List[ExtractedQuestion],
        expected_total_questions: Optional[int] = None,
    ) -> Tuple[int, List[int], List[int]]:
        """
        Determine `(resolved_expected_count, missing_cbt_numbers, missing_original_numbers)`
        from source evidence without assuming a fixed 100-question paper.
        - If `questions` carry non-1-based `original_question_number` (e.g., `201..300` or `2101..2200`),
          detects any gaps between `min(orig_nums)` and `max(orig_nums)`.
        - If `expected_total_questions` is `None`, derives expected total from the span of
          `original_question_number` (or `1..max(question_number)`).
        """
        if not questions:
            exp = expected_total_questions if expected_total_questions is not None else 1
            return exp, list(range(1, exp + 1)), []

        cbt_nums = sorted({q.question_number for q in questions})
        orig_nums = sorted(
            {
                q.original_question_number
                for q in questions
                if q.original_question_number is not None and q.original_question_number >= 1
            }
        )

        missing_orig_nums: List[int] = []
        inferred_from_orig_span = 0
        if len(orig_nums) >= 2:
            min_orig = orig_nums[0]
            max_orig = orig_nums[-1]
            span_len = max_orig - min_orig + 1
            # Only treat as contiguous span if reasonable (<= 500 questions in a shift)
            if 1 <= span_len <= 500:
                inferred_from_orig_span = span_len
                expected_orig_set = set(range(min_orig, max_orig + 1))
                missing_orig_nums = sorted(expected_orig_set - set(orig_nums))

        if expected_total_questions is not None:
            resolved_expected = expected_total_questions
        else:
            max_cbt = max(cbt_nums) if cbt_nums else len(questions)
            resolved_expected = max(len(questions), max_cbt, inferred_from_orig_span)

        expected_cbt_set = set(range(1, resolved_expected + 1))
        missing_cbt_nums = sorted(expected_cbt_set - set(cbt_nums))

        return resolved_expected, missing_cbt_nums, missing_orig_nums

    def evaluate_shift(
        self,
        questions: List[ExtractedQuestion],
        source_filename: str,
        source_sha256: str,
        expected_total_questions: Optional[int] = None,
        schema_validation_errors: Optional[List[str]] = None,
    ) -> Tuple[List[QuestionVerificationResult], ShiftQualityReport]:
        """
        Verify every question across all 9 layers and return
        `(per_question_results, shift_quality_report)`.
        """
        resolved_expected, missing_nums, missing_orig_nums = (
            self.infer_expected_question_sequence(questions, expected_total_questions)
        )

        # Freshly run SourceVerificationEngine on every question (prevents any status tampering)
        per_q_results: List[QuestionVerificationResult] = [
            self.verification_engine.verify_question(q) for q in questions
        ]
        q_by_num: Dict[int, ExtractedQuestion] = {
            q.question_number: q for q in questions
        }

        # Check for duplicate question numbers, duplicate original numbers within the same section occurrence
        # (Official TCS resets Q.1..Q.25 across each Section), or duplicate (stem, options) pairs
        num_counts = Counter(q.question_number for q in questions)
        section_occ_keys: Dict[int, Tuple[int, str, int]] = {}
        sec_occ_idx = 0
        prev_sec_key: Optional[str] = None
        prev_orig_num: Optional[int] = None
        for q in sorted(questions, key=lambda item: item.question_number):
            sec_k = q.section_id or "UNKNOWN"
            orig_k = q.original_question_number
            if (
                prev_sec_key is None
                or sec_k != prev_sec_key
                or (orig_k == 1 and prev_orig_num is not None and prev_orig_num > 1)
            ):
                sec_occ_idx += 1
            prev_sec_key = sec_k
            if orig_k is not None:
                prev_orig_num = orig_k
                section_occ_keys[q.question_number] = (sec_occ_idx, sec_k, orig_k)

        orig_counts = Counter(section_occ_keys.values())
        stem_counts = Counter(
            (
                q.text_en.strip().lower(),
                tuple(o.text_en.strip().lower() for o in q.options),
            )
            for q in questions
            if q.text_en.strip() and not (q.is_visual or q.image_url or q.diagram_assets)
        )
        visual_sig_counts = Counter(
            (
                q.text_en.strip().lower(),
                tuple(sorted(d.sha256_hash for d in q.diagram_assets if d.sha256_hash)),
            )
            for q in questions
            if q.text_en.strip()
            and (q.is_visual or q.image_url or q.diagram_assets)
            and any(d.sha256_hash for d in q.diagram_assets)
        )

        for res in per_q_results:
            q = q_by_num[res.question_number]
            has_dup_cbt = num_counts[res.question_number] > 1
            occ_key = section_occ_keys.get(res.question_number)
            has_dup_orig = occ_key is not None and orig_counts[occ_key] > 1
            is_vis_q = bool(q.is_visual or q.image_url or q.diagram_assets)
            nonvis_sig = (
                q.text_en.strip().lower(),
                tuple(o.text_en.strip().lower() for o in q.options),
            )
            has_dup_stem = bool(
                q.text_en.strip()
                and not is_vis_q
                and stem_counts[nonvis_sig] > 1
            )
            if not has_dup_stem and is_vis_q and q.text_en.strip() and any(d.sha256_hash for d in q.diagram_assets):
                vis_sig = (
                    q.text_en.strip().lower(),
                    tuple(sorted(d.sha256_hash for d in q.diagram_assets if d.sha256_hash)),
                )
                has_dup_stem = visual_sig_counts[vis_sig] > 1
            if has_dup_cbt or has_dup_orig or has_dup_stem:
                res.status = VerificationStatus.DUPLICATE
                res.blocking_errors.append(
                    f"Duplicate question number or duplicate stem text detected for Q{res.question_number}."
                )

        # Build the 9 shift-level validation layers
        shift_layers: List[LayerValidationResult] = []

        # Layer 1: Extraction completeness
        l1_issues: List[str] = []
        if not questions:
            l1_issues.append("Zero questions extracted from source document.")
        if missing_nums:
            l1_issues.append(f"Missing normalized question numbers: {missing_nums}")
        if missing_orig_nums:
            l1_issues.append(
                f"Missing original PDF question numbers in sequence: {missing_orig_nums}"
            )
        if len(questions) != resolved_expected:
            l1_issues.append(
                f"Expected {resolved_expected} questions, extracted {len(questions)}."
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
                    "expected_count": resolved_expected,
                    "extracted_count": len(questions),
                    "missing_count": max(len(missing_nums), len(missing_orig_nums)),
                },
            )
        )

        # Layer 2: Text and option verification
        l2_issues = [
            f"Q{r.question_number}: {c.discrepancy_reason}"
            for r in per_q_results
            for c in r.comparisons
            if c.field_name
            in (
                "source_traceability_and_coordinates",
                "question_text_en",
                "multi_source_cross_verification",
                "options_A_B_C_D",
                "english_section_hindi_null_rule",
                "passage_text",
            )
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
        orig_seq = [
            q.original_question_number
            for q in questions
            if q.original_question_number is not None
        ]
        if orig_seq and orig_seq != sorted(orig_seq):
            l8_issues.append(
                "Original PDF question numbers are out of ascending reading order."
            )
        if missing_orig_nums:
            l8_issues.append(
                f"Sequence gap detected in original PDF question numbers: {missing_orig_nums}"
            )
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
        total_missing = max(len(missing_nums), len(missing_orig_nums))
        status_counts: Dict[str, int] = {
            VerificationStatus.VERIFIED.value: 0,
            VerificationStatus.MISMATCH.value: 0,
            VerificationStatus.NEEDS_REVIEW.value: 0,
            VerificationStatus.MISSING.value: total_missing,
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
            len(questions) > 0
            and status_counts[VerificationStatus.VERIFIED.value] == resolved_expected
            and len(unresolved_q_nums) == 0
            and total_missing == 0
        )
        gate_passed = all_prior_layers_passed and all_questions_verified

        l9_issues: List[str] = []
        if not gate_passed:
            l9_issues.append(
                f"Zero-Tolerance Publishing Gate BLOCKED: "
                f"{status_counts[VerificationStatus.VERIFIED.value]}/{resolved_expected} VERIFIED, "
                f"{len(unresolved_q_nums)} unresolved, {total_missing} missing."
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
            (len(questions) / max(1, resolved_expected)) * 100.0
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
            expected_total_questions=resolved_expected,
            extracted_total_questions=len(questions),
            publish_status=(
                ShiftPublishStatus.READY
                if gate_passed
                else ShiftPublishStatus.BLOCKED
            ),
            status_counts=status_counts,
            shift_layer_results=shift_layers,
            blocking_reasons=blocking_reasons,
            unresolved_question_numbers=sorted(
                set(unresolved_q_nums + missing_nums)
            ),
            self_corrected_question_numbers=sorted(self_corrected_q_nums),
            source_coverage_percent=coverage_pct,
            traceability_percent=trace_pct,
        )

        return per_q_results, report
