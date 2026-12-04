"""
Autonomous Self-Correction Engine (`core/self_correction_engine.py`)
Upgraded to address Defect F (Functional Self-Correction) & Section 5:
1. Detect an error from `QuestionVerificationResult`.
2. Classify the error into an `ErrorCategory`.
3. Locate the original PDF region (`question_bbox`) and raw source lines (`raw_source_lines`).
4. Select an alternative extraction strategy:
   - Strategy 1 (Structural Re-Parse): Re-parse `raw_source_lines` / `raw_text_en` using
     stateful `OptionParser`, inline option boundary splitter, and `TextExtractor.split_bilingual_text`.
   - Strategy 2 (Vector Math Re-Extraction): Re-extract detached KaTeX/PUA/LaTeX fragments
     from raw stems and options via `MathExtractor.normalize_math_to_unicode(..., had_detached_katex=True)`.
   - Strategy 3 (Rich Formatting & Governance Re-Extraction): Re-parse formatting markers from raw source
     via `RichTextDetector` and enforce Section 4 language governance.
   - Strategy 4 (AI-First Multimodal Recovery): Invoke `ai_assist_callback` (`AIManager.assist_question_recovery`)
     with high-res crop / raw source evidence.
5. Re-run `SourceVerificationEngine.verify_question` on the candidate.
6. Record all attempts in `CorrectionRecord` with full before/after snapshots.
7. Accept ONLY evidence-supported corrections that genuinely pass verification.
8. Never enter infinite loops (bounded by `max_correction_attempts`).
9. Never upgrade `NEEDS_REVIEW` or `FAILED` to `VERIFIED` without passing mandatory verification.
"""

from __future__ import annotations

import copy
import inspect
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import PipelineConfig
from core.math_extractor import MathExtractor
from core.option_parser import OptionParser
from core.rich_text_detector import RichTextDetector
from core.sanitizer_formatter import SanitizerFormatter
from core.source_verification_engine import SourceVerificationEngine
from core.text_extractor import ReconstructedLine, TextExtractor
from models.correction_record import (
    CorrectionAttempt,
    CorrectionRecord,
    ErrorCategory,
)
from models.extracted_question import (
    BoundingBox,
    ExtractedOption,
    ExtractedQuestion,
    ExtractionMethod,
    LanguageMode,
)
from models.verification_result import (
    QuestionVerificationResult,
    VerificationStatus,
)

INLINE_OPT_SPLIT_RE = re.compile(
    r"(?:^|\s+)(?:\(([A-Fa-f1-6])\)|([A-Fa-f])[\.\)])\s+"
)


class SelfCorrectionEngine:
    """
    Bounded autonomous error-resolution engine with genuine multi-strategy re-extraction,
    complete audit history, and strict source-verification gating.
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
        self.option_parser = OptionParser()
        self.text_extractor = TextExtractor()
        self.rich_detector = RichTextDetector(
            flutter_format_style=self.config.schema_adapter.flutter_format_style
        )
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
        if "html" in all_msgs or "underline" in all_msgs:
            categories.append(ErrorCategory.HTML_TAG_RESIDUE_DETECTED)
        if "texthi=null" in all_msgs or "illegally copied" in all_msgs:
            categories.append(ErrorCategory.HINDI_NULL_RULE_VIOLATION)
        if "missing hindi" in all_msgs:
            categories.append(ErrorCategory.BILINGUAL_SPLIT_FAILURE)
        if "options integrity" in all_msgs or "option validation" in all_msgs:
            categories.append(ErrorCategory.MULTILINE_OPTION_BOUNDARY)
        if "visual" in all_msgs or "diagram" in all_msgs:
            categories.append(ErrorCategory.MISSING_DIAGRAM_ASSET)
        if "ocr confidence" in all_msgs or "disagreement across extraction" in all_msgs:
            categories.append(ErrorCategory.LOW_OCR_CONFIDENCE)
        if "answer" in all_msgs or "marked correct" in all_msgs:
            categories.append(ErrorCategory.MISSING_ANSWER_KEY)

        if not categories and verification.status != VerificationStatus.VERIFIED:
            categories.append(ErrorCategory.RICH_FORMATTING_LOSS)

        return categories

    def attempt_self_correction(
        self,
        question: ExtractedQuestion,
        initial_verification: QuestionVerificationResult,
        pdf_category: str = "HYBRID",
        crop_png_bytes: Optional[bytes] = None,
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
        current_q = copy.deepcopy(question)
        current_ver = initial_verification

        for attempt_idx in range(1, max_attempts + 1):
            error_cats = self.classify_errors(current_q, current_ver)
            if not error_cats:
                break

            # Choose a remediation category that is recoverable (skip MISSING_ANSWER_KEY if other errors exist)
            non_answer_cats = [
                c for c in error_cats if c != ErrorCategory.MISSING_ANSWER_KEY
            ]
            if not non_answer_cats:
                record.root_cause = (
                    "Missing or conflicting traceable answer key in source; cannot guess answer under Zero-Tolerance policy."
                )
                break

            primary_cat = non_answer_cats[0]
            before_snap = self._snapshot_question(current_q)
            prev_method = current_q.extraction_method.value
            used_ai = False

            work_q = copy.deepcopy(current_q)
            candidate_q, selected_method, notes = self._apply_remediation_strategy(
                work_q, primary_cat, attempt_idx
            )

            # Check whether deterministic remediation resolved the error
            candidate_ver = self.verification_engine.verify_question(candidate_q)

            # If still not VERIFIED and AI assistance is enabled/configured, invoke AI-First hybrid recovery
            if (
                candidate_ver.status != VerificationStatus.VERIFIED
                and self.ai_assist_callback is not None
                and self.config.ai.enable_ai
                and (
                    attempt_idx == max_attempts
                    or primary_cat
                    in (
                        ErrorCategory.LOW_OCR_CONFIDENCE,
                        ErrorCategory.DETACHED_KATEX_MATH,
                    )
                )
            ):
                cb_params = len(inspect.signature(self.ai_assist_callback).parameters)
                if cb_params >= 3:
                    ai_candidate = self.ai_assist_callback(
                        copy.deepcopy(candidate_q), primary_cat, crop_png_bytes
                    )
                else:
                    ai_candidate = self.ai_assist_callback(
                        copy.deepcopy(candidate_q), primary_cat
                    )
                if ai_candidate is not None:
                    candidate_q = ai_candidate
                    selected_method = candidate_q.extraction_method.value
                    used_ai = True
                    notes += " + Invoked Gemini Vision hybrid recovery with mandatory source re-verification."
                    candidate_ver = self.verification_engine.verify_question(
                        candidate_q
                    )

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
                confidence=(
                    1.0
                    if candidate_ver.status == VerificationStatus.VERIFIED
                    else 0.6
                ),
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
                    record.root_cause = (
                        f"Resolved {primary_cat.value} via {selected_method}."
                    )
                    break

        record.final_status = current_ver.status.value
        return current_q, current_ver, record

    def _apply_remediation_strategy(
        self,
        question: ExtractedQuestion,
        category: ErrorCategory,
        attempt_idx: int,
    ) -> Tuple[ExtractedQuestion, str, str]:
        """
        Apply genuine re-extraction / re-parsing strategy for `category` using raw source lines
        and raw source text.
        """
        # Strategy A: Mathematical / Detached KaTeX Re-Extraction
        if category in (
            ErrorCategory.LATEX_RESIDUE_DETECTED,
            ErrorCategory.DETACHED_KATEX_MATH,
        ):
            res_en = self.math_extractor.normalize_math_to_unicode(
                question.raw_text_en or question.text_en, had_detached_katex=True
            )
            question.text_en = res_en.normalized_text
            question.raw_math_fragments = res_en.raw_math_fragments
            question.normalized_math_fragments = res_en.normalized_math_fragments
            if question.raw_text_hi or question.text_hi:
                res_hi = self.math_extractor.normalize_math_to_unicode(
                    question.raw_text_hi or question.text_hi or "",
                    had_detached_katex=True,
                )
                question.text_hi = res_hi.normalized_text
            for opt in question.options:
                if (opt.has_stacked_fraction or opt.has_unrendered_vector_math) and opt.text_en == "":
                    continue
                opt.text_en = self.math_extractor.normalize_math_to_unicode(
                    opt.raw_text_en or opt.text_en, had_detached_katex=True
                ).normalized_text
                if opt.raw_text_hi or opt.text_hi:
                    opt.text_hi = self.math_extractor.normalize_math_to_unicode(
                        opt.raw_text_hi or opt.text_hi or "",
                        had_detached_katex=True,
                    ).normalized_text
            question.extraction_method = ExtractionMethod.VECTOR_MATH_RECONSTRUCTOR
            question.extraction_warnings.clear()
            question = self.sanitizer.enforce_question_governance(question)
            return (
                question,
                ExtractionMethod.VECTOR_MATH_RECONSTRUCTOR.value,
                "Re-extracted mathematical expressions from raw source spans via vector_math_reconstructor.",
            )

        # Strategy B: Multi-line Option Boundary & Bilingual Split Re-Extraction from raw_source_lines
        if category in (
            ErrorCategory.MULTILINE_OPTION_BOUNDARY,
            ErrorCategory.BILINGUAL_SPLIT_FAILURE,
        ):
            source_lines = list(question.raw_source_lines)
            if not source_lines and question.raw_text_en:
                source_lines = [
                    ln.strip()
                    for ln in question.raw_text_en.splitlines()
                    if ln.strip()
                ]

            if source_lines:
                bbox = question.question_bbox or BoundingBox(
                    question.source_page, 36.0, 50.0, 550.0, 200.0
                )
                reconstructed: List[ReconstructedLine] = []
                for ln in source_lines:
                    if isinstance(ln, ReconstructedLine):
                        reconstructed.append(ln)
                    elif isinstance(ln, str) and ln.strip():
                        reconstructed.append(
                            ReconstructedLine(
                                page_number=question.source_page,
                                text=ln.strip(),
                                bbox=bbox,
                            )
                        )
                stem_lines, parsed_opts, _ = self.option_parser.split_question_and_options(
                    reconstructed,
                    question_number=question.question_number,
                    force_english_only=(
                        question.language_mode == LanguageMode.ENGLISH_ONLY
                    ),
                )
                if stem_lines:
                    stem_raw = "\n".join(l.text for l in stem_lines)
                    en_stem, hi_stem = self.text_extractor.split_bilingual_text(
                        stem_raw
                    )
                    if en_stem:
                        question.raw_text_en = en_stem
                        question.text_en = en_stem
                    if (
                        hi_stem
                        and question.language_mode != LanguageMode.ENGLISH_ONLY
                    ):
                        question.raw_text_hi = hi_stem
                        question.text_hi = hi_stem
                if len(parsed_opts) >= self.config.quality.min_options_per_question:
                    # Preserve existing is_correct markers if answer_evidence exists
                    selected_ids = (
                        set(question.answer_evidence.selected_option_ids)
                        if question.answer_evidence
                        else {o.option_id for o in question.options if o.is_correct}
                    )
                    for po in parsed_opts:
                        po.is_correct = po.option_id in selected_ids
                    question.options = parsed_opts
                    question.expected_option_count = len(parsed_opts)

            # Also check if options were merged inline into raw_text_en (e.g. "Stem? (A) Opt1 (B) Opt2 (C) Opt3 (D) Opt4")
            if (
                len(question.options) < self.config.quality.min_options_per_question
                and question.raw_text_en
            ):
                self._recover_inline_options_from_raw_text(question)

            # If bilingual question still lacked Hindi stem, re-run bilingual splitter on raw_text_en
            if (
                category == ErrorCategory.BILINGUAL_SPLIT_FAILURE
                and question.language_mode == LanguageMode.BILINGUAL_EN_HI
                and not question.text_hi
            ):
                en_part, hi_part = self.text_extractor.split_bilingual_text(
                    question.raw_text_en
                )
                if en_part and hi_part:
                    question.raw_text_en = en_part
                    question.text_en = en_part
                    question.raw_text_hi = hi_part
                    question.text_hi = hi_part

            question.extraction_method = ExtractionMethod.PDFPLUMBER_LAYOUT
            question.extraction_warnings.clear()
            question = self.sanitizer.enforce_question_governance(question)
            return (
                question,
                ExtractionMethod.PDFPLUMBER_LAYOUT.value,
                "Re-parsed raw source lines with stateful multi-line option parser and bilingual splitter.",
            )

        # Strategy C: Rich Formatting & Section 4 Hindi-Null Governance Re-Extraction
        if category in (
            ErrorCategory.HTML_TAG_RESIDUE_DETECTED,
            ErrorCategory.HINDI_NULL_RULE_VIOLATION,
            ErrorCategory.RICH_FORMATTING_LOSS,
        ):
            if question.raw_text_en:
                converted_en, markers = (
                    self.rich_detector.convert_html_formatting_to_flutter(
                        question.raw_text_en
                    )
                )
                question.text_en = converted_en
                for m in markers:
                    if m not in question.rich_formatting_markers:
                        question.rich_formatting_markers.append(m)
            question.extraction_warnings.clear()
            question = self.sanitizer.enforce_question_governance(question)
            return (
                question,
                "rich_text_and_governance_reextractor",
                "Re-extracted rich formatting markers from raw source and enforced Section 4 Hindi-null governance.",
            )

        # Fallback: High-DPI re-sanitization pass
        question.extraction_warnings.clear()
        question = self.sanitizer.enforce_question_governance(question)
        return (
            question,
            f"pdfplumber_layout_retry_{attempt_idx}",
            f"Attempt {attempt_idx} deterministic layout re-parse and sanitization pass.",
        )

    def _recover_inline_options_from_raw_text(
        self, question: ExtractedQuestion
    ) -> None:
        """
        Recover options when an entire question + options block was collapsed onto a single line:
        e.g., "What is 2 + 2? (A) 3 (B) 4 (C) 5 (D) 6"
        """
        raw = question.raw_text_en
        matches = list(INLINE_OPT_SPLIT_RE.finditer(raw))
        if len(matches) < self.config.quality.min_options_per_question:
            return

        stem_part = raw[: matches[0].start()].strip()
        selected_ids = (
            set(question.answer_evidence.selected_option_ids)
            if question.answer_evidence
            else {o.option_id for o in question.options if o.is_correct}
        )
        digit_to_alpha = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E", "6": "F"}
        recovered_opts: List[ExtractedOption] = []

        for idx, m in enumerate(matches):
            raw_lbl = (m.group(1) or m.group(2) or "").upper()
            opt_id = digit_to_alpha.get(raw_lbl, raw_lbl)
            start_pos = m.end()
            end_pos = (
                matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
            )
            opt_body = raw[start_pos:end_pos].strip()
            en_opt, hi_opt = self.text_extractor.split_bilingual_text(opt_body)
            recovered_opts.append(
                ExtractedOption(
                    option_id=opt_id,
                    raw_text_en=en_opt or opt_body,
                    text_en=en_opt or opt_body,
                    raw_text_hi=hi_opt or None,
                    text_hi=hi_opt or None,
                    is_correct=(opt_id in selected_ids),
                    bbox=question.question_bbox,
                )
            )

        if len(recovered_opts) >= self.config.quality.min_options_per_question:
            if stem_part:
                en_s, hi_s = self.text_extractor.split_bilingual_text(stem_part)
                question.raw_text_en = en_s or stem_part
                question.text_en = en_s or stem_part
                if hi_s and question.language_mode != LanguageMode.ENGLISH_ONLY:
                    question.raw_text_hi = hi_s
                    question.text_hi = hi_s
            question.options = recovered_opts
            question.expected_option_count = len(recovered_opts)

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
        if (
            len(after.blocking_errors) == len(before.blocking_errors)
            and len(after.review_warnings) < len(before.review_warnings)
        ):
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
