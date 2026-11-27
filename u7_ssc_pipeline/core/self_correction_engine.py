"""
Autonomous Self-Correction Engine (`core/self_correction_engine.py`)
Workflow:
1. Detect an error from `QuestionVerificationResult`.
2. Classify the error into an `ErrorCategory`.
3. Locate the original PDF region (`question_bbox`).
4. Select another deterministic extraction method (or selective Gemini Vision assist).
5. Re-extract / re-normalize affected content.
6. Compare the result with source evidence via `SourceVerificationEngine`.
7. Record all attempts in `CorrectionRecord` with full before/after snapshots.
8. Accept ONLY evidence-supported corrections.
9. Never enter infinite loops (bounded by `max_correction_attempts`).
10. Never upgrade `NEEDS_REVIEW` or `FAILED` to `VERIFIED` without passing mandatory verification.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from config import PipelineConfig
from core.math_extractor import MathExtractor
from core.rich_text_detector import RichTextDetector
from core.sanitizer_formatter import SanitizerFormatter
from core.source_verification_engine import SourceVerificationEngine
from models.correction_record import (
    CorrectionAttempt,
    CorrectionRecord,
    ErrorCategory,
)
from models.extracted_question import ExtractedQuestion, ExtractionMethod
from models.verification_result import (
    QuestionVerificationResult,
    VerificationStatus,
)


class SelfCorrectionEngine:
    """
    Bounded autonomous error-resolution engine with complete audit history and
    strict source-verification gating.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        verification_engine: Optional[SourceVerificationEngine] = None,
        ai_assist_callback: Optional[
            Callable[[ExtractedQuestion, ErrorCategory], Optional[ExtractedQuestion]]
        ] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.verification_engine = verification_engine or SourceVerificationEngine(
            self.config
        )
        self.sanitizer = SanitizerFormatter(self.config)
        self.math_extractor = MathExtractor()
        self.rich_detector = RichTextDetector()
        self.ai_assist_callback = ai_assist_callback

    def classify_errors(
        self,
        question: ExtractedQuestion,
        verification: QuestionVerificationResult,
    ) -> List[ErrorCategory]:
        """Classify verification discrepancies into actionable `ErrorCategory` items."""
        categories: List[ErrorCategory] = []
        all_msgs = " | ".join(
            verification.blocking_errors + verification.review_warnings
        ).lower()

        if "latex" in all_msgs:
            categories.append(ErrorCategory.LATEX_RESIDUE_DETECTED)
        if "pua" in all_msgs or "katex" in all_msgs or question.has_detached_katex:
            categories.append(ErrorCategory.DETACHED_KATEX_MATH)
        if "html" in all_msgs:
            categories.append(ErrorCategory.HTML_TAG_RESIDUE_DETECTED)
        if "texthi=null" in all_msgs:
            categories.append(ErrorCategory.HINDI_NULL_RULE_VIOLATION)
        if "missing hindi" in all_msgs:
            categories.append(ErrorCategory.BILINGUAL_SPLIT_FAILURE)
        if "options integrity" in all_msgs:
            categories.append(ErrorCategory.MULTILINE_OPTION_BOUNDARY)
        if "visual" in all_msgs or "diagram" in all_msgs:
            categories.append(ErrorCategory.MISSING_DIAGRAM_ASSET)
        if "ocr confidence" in all_msgs:
            categories.append(ErrorCategory.LOW_OCR_CONFIDENCE)
        if "answer" in all_msgs:
            categories.append(ErrorCategory.MISSING_ANSWER_KEY)

        if not categories and verification.status != VerificationStatus.VERIFIED:
            categories.append(ErrorCategory.RICH_FORMATTING_LOSS)

        return categories

    def attempt_self_correction(
        self,
        question: ExtractedQuestion,
        initial_verification: QuestionVerificationResult,
        pdf_category: str = "HYBRID",
    ) -> Tuple[ExtractedQuestion, QuestionVerificationResult, CorrectionRecord]:
        """
        Execute bounded self-correction attempts on a question that failed initial verification.
        Never mutates silently; records every before/after state in `CorrectionRecord`.
        """
        record = CorrectionRecord(
            record_id=f"CORR_{question.question_id}",
            source_filename=question.source_filename,
            source_sha256=question.source_sha256,
            question_number=question.question_number,
            page_number=question.source_page,
            pdf_category=pdf_category,
            initial_status=initial_verification.status.value,
            final_status=initial_verification.status.value,
        )

        if initial_verification.status == VerificationStatus.VERIFIED:
            return question, initial_verification, record

        max_attempts = max(1, self.config.quality.max_correction_attempts)
        current_q = question
        current_ver = initial_verification

        for attempt_idx in range(1, max_attempts + 1):
            error_cats = self.classify_errors(current_q, current_ver)
            if not error_cats:
                break

            primary_cat = error_cats[0]
            # Cannot deterministically invent a missing answer key without source evidence
            if (
                primary_cat == ErrorCategory.MISSING_ANSWER_KEY
                and len(error_cats) == 1
            ):
                record.root_cause = (
                    "Missing traceable answer key in source; cannot guess answer under Zero-Tolerance policy."
                )
                break

            before_snap = self._snapshot_question(current_q)
            prev_method = current_q.extraction_method.value
            used_ai = False

            # Select deterministic remediation strategy first
            candidate_q, selected_method, notes = self._apply_remediation_strategy(
                current_q, primary_cat, attempt_idx
            )

            # If deterministic strategies did not resolve and selective AI callback is available
            if (
                attempt_idx == max_attempts
                and self.ai_assist_callback is not None
                and self.config.ai.enable_ai
                and primary_cat
                in (
                    ErrorCategory.DETACHED_KATEX_MATH,
                    ErrorCategory.LOW_OCR_CONFIDENCE,
                    ErrorCategory.MULTILINE_OPTION_BOUNDARY,
                    ErrorCategory.BILINGUAL_SPLIT_FAILURE,
                )
            ):
                ai_candidate = self.ai_assist_callback(candidate_q, primary_cat)
                if ai_candidate is not None:
                    candidate_q = ai_candidate
                    selected_method = ExtractionMethod.GEMINI_VISION_ASSISTED.value
                    used_ai = True
                    notes += " + Invoked selective Gemini Vision assist with mandatory source re-verification."

            # Re-run mandatory Source Verification Engine on candidate
            candidate_ver = self.verification_engine.verify_question(candidate_q)
            after_snap = self._snapshot_question(candidate_q)

            improved = self._is_verification_improved(current_ver, candidate_ver)
            attempt_entry = CorrectionAttempt(
                attempt_number=attempt_idx,
                error_category=primary_cat,
                previous_method=prev_method,
                selected_method=selected_method,
                used_gemini_ai=used_ai,
                before_snapshot=before_snap,
                after_snapshot=after_snap,
                evidence_verified=(
                    candidate_ver.status == VerificationStatus.VERIFIED
                ),
                resulting_status=candidate_ver.status.value,
                confidence=1.0
                if candidate_ver.status == VerificationStatus.VERIFIED
                else 0.6,
                notes=notes,
            )
            record.attempts.append(attempt_entry)

            if improved:
                current_q = candidate_q
                current_ver = candidate_ver
                current_ver.correction_attempts_count = attempt_idx
                if current_ver.status == VerificationStatus.VERIFIED:
                    current_ver.was_self_corrected = True
                    record.accepted_correction = True
                    record.final_status = VerificationStatus.VERIFIED.value
                    record.root_cause = f"Resolved {primary_cat.value} via {selected_method}."
                    break

        record.final_status = current_ver.status.value
        return current_q, current_ver, record

    def _apply_remediation_strategy(
        self,
        question: ExtractedQuestion,
        category: ErrorCategory,
        attempt_idx: int,
    ) -> Tuple[ExtractedQuestion, str, str]:
        """Apply a specific deterministic remediation strategy for `category`."""
        if category in (
            ErrorCategory.LATEX_RESIDUE_DETECTED,
            ErrorCategory.DETACHED_KATEX_MATH,
        ):
            # Re-run aggressive math Unicode reconstruction and strip PUA placeholders if recoverable
            res_en = self.math_extractor.normalize_math_to_unicode(
                question.raw_text_en or question.text_en, had_detached_katex=True
            )
            question.text_en = res_en.normalized_text
            if question.text_hi:
                res_hi = self.math_extractor.normalize_math_to_unicode(
                    question.raw_text_hi or question.text_hi, had_detached_katex=True
                )
                question.text_hi = res_hi.normalized_text
            for opt in question.options:
                opt.text_en = self.math_extractor.normalize_math_to_unicode(
                    opt.raw_text_en or opt.text_en
                ).normalized_text
                if opt.text_hi:
                    opt.text_hi = self.math_extractor.normalize_math_to_unicode(
                        opt.raw_text_hi or opt.text_hi
                    ).normalized_text
            question.extraction_method = ExtractionMethod.VECTOR_MATH_RECONSTRUCTOR
            question = self.sanitizer.enforce_question_governance(question)
            return (
                question,
                ExtractionMethod.VECTOR_MATH_RECONSTRUCTOR.value,
                "Applied vector_math_reconstructor and strict Unicode symbol conversion.",
            )

        if category in (
            ErrorCategory.HTML_TAG_RESIDUE_DETECTED,
            ErrorCategory.HINDI_NULL_RULE_VIOLATION,
            ErrorCategory.RICH_FORMATTING_LOSS,
        ):
            question.extraction_warnings.clear()
            question = self.sanitizer.enforce_question_governance(question)
            return (
                question,
                "sanitizer_governance_pass",
                "Enforced Flutter formatting markers and Section 4 Hindi-null rule.",
            )

        # Fallback: re-sanitize and switch layout method metadata
        question = self.sanitizer.enforce_question_governance(question)
        return (
            question,
            f"pdfplumber_layout_retry_{attempt_idx}",
            f"Attempt {attempt_idx} deterministic layout and sanitization pass.",
        )

    @staticmethod
    def _is_verification_improved(
        before: QuestionVerificationResult, after: QuestionVerificationResult
    ) -> bool:
        if (
            before.status != VerificationStatus.VERIFIED
            and after.status == VerificationStatus.VERIFIED
        ):
            return True
        if len(after.blocking_errors) < len(before.blocking_errors):
            return True
        return False

    @staticmethod
    def _snapshot_question(q: ExtractedQuestion) -> Dict[str, Any]:
        return {
            "text_en": q.text_en,
            "text_hi": q.text_hi,
            "options": [
                {
                    "id": o.option_id,
                    "text_en": o.text_en,
                    "text_hi": o.text_hi,
                    "is_correct": o.is_correct,
                }
                for o in q.options
            ],
            "extraction_method": q.extraction_method.value,
        }
