"""
Source Verification Engine (`core/source_verification_engine.py`)
Compares every extracted question against original PDF source evidence:
- Original question vs Extracted question
- Original options vs Extracted options
- Original passage vs Extracted passage
- Original mathematical expressions vs Extracted mathematical expressions
- Original diagrams vs Extracted diagrams
- Original formatting vs CBT formatting
- Original numbering vs CBT numbering

Maintains complete traceability (source filename, SHA-256 hash, source page,
question coordinates, option coordinates, diagram references, extraction method,
verification status).
NEVER marks a question VERIFIED merely because JSON validation succeeds.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import List, Optional

from config import PipelineConfig
from core.answer_key_verifier import AnswerKeyVerifier
from models.extracted_question import ExtractedQuestion, LanguageMode
from models.verification_result import (
    FieldComparison,
    QuestionVerificationResult,
    VerificationStatus,
)

LATEX_RESIDUE_RE = re.compile(r"\\(?:frac|sqrt|times|div|alpha|beta|theta|pi|angle|triangle|cong|leq|geq|neq|pm)\b|\$")
HTML_UNDERLINE_OR_TAG_RE = re.compile(r"</?(?:u|b|i|s|strike|span|div)\b[^>]*>", re.IGNORECASE)
PUA_UNMAPPED_RE = re.compile(r"[\uE000-\uF8FF\uFFFD]")


class SourceVerificationEngine:
    """
    Performs side-by-side field comparisons between original PDF evidence and extracted
    CBT representations to assign an authoritative `VerificationStatus`.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        answer_verifier: Optional[AnswerKeyVerifier] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.answer_verifier = answer_verifier or AnswerKeyVerifier()

    def verify_question(
        self, question: ExtractedQuestion
    ) -> QuestionVerificationResult:
        """
        Execute comprehensive source-to-CBT verification on a single `ExtractedQuestion`.
        """
        comparisons: List[FieldComparison] = []
        blocking_errors: List[str] = []
        review_warnings: List[str] = list(question.extraction_warnings)

        # 0. Traceability Integrity Check
        if not question.source_filename or not question.source_sha256:
            blocking_errors.append(
                "Missing mandatory source traceability (source_filename or source_sha256)."
            )
        if question.question_bbox is None or not question.question_bbox.is_valid():
            blocking_errors.append(
                "Missing or invalid source page bounding box (question_bbox)."
            )

        # 1. Original Question vs Extracted Question Comparison
        q_sim = self._normalized_similarity(question.raw_text_en, question.text_en)
        q_matches = bool(question.text_en.strip()) and q_sim >= 0.80
        comparisons.append(
            FieldComparison(
                field_name="question_text_en",
                original_value=question.raw_text_en,
                extracted_value=question.text_en,
                matches=q_matches,
                similarity_score=q_sim,
                discrepancy_reason=(
                    None
                    if q_matches
                    else "Extracted question text is empty or diverges excessively from raw source."
                ),
            )
        )
        if not q_matches:
            blocking_errors.append(
                f"Question text mismatch or empty (similarity={q_sim:.2f})."
            )

        # Language governance check (Bilingual vs Section 4 English Comprehension)
        if question.language_mode == LanguageMode.ENGLISH_ONLY:
            hi_is_null = question.text_hi is None and all(
                opt.text_hi is None for opt in question.options
            )
            comparisons.append(
                FieldComparison(
                    field_name="english_section_hindi_null_rule",
                    original_value="ENGLISH_ONLY (textHi must be null)",
                    extracted_value=f"question.textHi={question.text_hi}",
                    matches=hi_is_null,
                    similarity_score=1.0 if hi_is_null else 0.0,
                    discrepancy_reason=(
                        None
                        if hi_is_null
                        else "English Comprehension question or option contains non-null textHi."
                    ),
                )
            )
            if not hi_is_null:
                blocking_errors.append(
                    "Section 4 (English Comprehension) violated strict textHi=null rule."
                )
        else:
            # Bilingual section (Sections 1, 2, 3)
            has_hi = bool(question.text_hi and question.text_hi.strip())
            if not has_hi:
                review_warnings.append(
                    f"Q{question.question_number}: Bilingual section question is missing Hindi translation (textHi)."
                )

        # 2. Original Options vs Extracted Options Comparison
        opt_ids = [o.option_id for o in question.options]
        has_four_options = opt_ids == ["A", "B", "C", "D"]
        non_empty_opts = all(
            bool(o.text_en.strip() or o.svg_code or o.diagram_asset)
            for o in question.options
        )
        distinct_texts = [
            (o.text_en.strip() or o.svg_code or f"asset_{o.option_id}")
            for o in question.options
        ]
        all_distinct = len(set(distinct_texts)) == 4 if has_four_options else False

        opts_ok = has_four_options and non_empty_opts and all_distinct
        comparisons.append(
            FieldComparison(
                field_name="options_A_B_C_D",
                original_value=" | ".join(
                    f"({o.option_id}) {o.raw_text_en}" for o in question.options
                ),
                extracted_value=" | ".join(
                    f"({o.option_id}) {o.text_en}" for o in question.options
                ),
                matches=opts_ok,
                similarity_score=1.0 if opts_ok else 0.5,
                discrepancy_reason=(
                    None
                    if opts_ok
                    else f"Option validation failed: ids={opt_ids}, non_empty={non_empty_opts}, distinct={all_distinct}"
                ),
            )
        )
        if not opts_ok:
            blocking_errors.append(
                f"Options integrity failure (count={len(question.options)}, distinct={all_distinct})."
            )

        # 3. Original Passage vs Extracted Passage Comparison
        if question.passage is not None:
            p_sim = self._normalized_similarity(
                question.passage.raw_text_en, question.passage.text_en
            )
            p_ok = bool(question.passage.text_en.strip()) and p_sim >= 0.85
            comparisons.append(
                FieldComparison(
                    field_name="passage_text",
                    original_value=question.passage.raw_text_en[:200],
                    extracted_value=question.passage.text_en[:200],
                    matches=p_ok,
                    similarity_score=p_sim,
                    discrepancy_reason=None if p_ok else "Passage text mismatch or empty.",
                )
            )
            if not p_ok:
                blocking_errors.append("Linked reading passage failed verification.")

        # 4. Mathematical Expressions Verification (Zero LaTeX & Zero Unresolved Glyphs)
        all_texts_to_check = [question.text_en, question.text_hi or ""] + [
            o.text_en for o in question.options
        ] + [o.text_hi or "" for o in question.options]
        combined_all = " ".join(all_texts_to_check)

        has_latex_residue = bool(LATEX_RESIDUE_RE.search(combined_all))
        has_pua_glyphs = bool(PUA_UNMAPPED_RE.search(combined_all))
        math_ok = not has_latex_residue and not has_pua_glyphs

        comparisons.append(
            FieldComparison(
                field_name="mathematical_expressions",
                original_value=", ".join(question.raw_math_fragments) or "Standard text/math",
                extracted_value=", ".join(question.normalized_math_fragments) or "Unicode normalized",
                matches=math_ok,
                similarity_score=1.0 if math_ok else 0.0,
                discrepancy_reason=(
                    None
                    if math_ok
                    else f"Math error: latex_residue={has_latex_residue}, unresolved_glyphs={has_pua_glyphs}"
                ),
            )
        )
        if has_latex_residue:
            blocking_errors.append("Forbidden LaTeX mathematical markup detected in CBT text.")
        if has_pua_glyphs:
            blocking_errors.append(
                "Unresolved Private Use Area (PUA) or detached KaTeX glyph detected."
            )

        # 5. Visual Diagrams & SVG Verification
        if question.is_visual:
            has_valid_visual = bool(
                (question.svg_question and "<svg" in question.svg_question)
                or len(question.diagram_assets) > 0
            )
            comparisons.append(
                FieldComparison(
                    field_name="visual_diagram_parity",
                    original_value=f"is_visual=True (page {question.source_page})",
                    extracted_value=(
                        f"svg_question={bool(question.svg_question)}, "
                        f"diagram_assets={len(question.diagram_assets)}"
                    ),
                    matches=has_valid_visual,
                    similarity_score=1.0 if has_valid_visual else 0.0,
                    discrepancy_reason=(
                        None
                        if has_valid_visual
                        else "Visual question is missing both extracted diagram assets and SVG representation."
                    ),
                )
            )
            if not has_valid_visual:
                blocking_errors.append(
                    "Visual/diagram question is missing linked original diagram or SVG."
                )

        # 6. Rich Formatting Verification (No HTML underline tags)
        has_forbidden_html = bool(HTML_UNDERLINE_OR_TAG_RE.search(combined_all))
        comparisons.append(
            FieldComparison(
                field_name="rich_text_flutter_formatting",
                original_value=",".join(question.rich_formatting_markers) or "plain",
                extracted_value="Clean Flutter formatting" if not has_forbidden_html else "Contains raw HTML tag",
                matches=not has_forbidden_html,
                similarity_score=1.0 if not has_forbidden_html else 0.0,
                discrepancy_reason=(
                    None
                    if not has_forbidden_html
                    else "Forbidden raw HTML formatting tag (e.g. <u>) detected."
                ),
            )
        )
        if has_forbidden_html:
            blocking_errors.append("Forbidden HTML formatting tag detected in CBT output.")

        # 7. Original Numbering vs CBT Numbering
        num_ok = question.question_number >= 1 and bool(question.original_number_label)
        comparisons.append(
            FieldComparison(
                field_name="question_numbering",
                original_value=question.original_number_label,
                extracted_value=str(question.question_number),
                matches=num_ok,
                similarity_score=1.0 if num_ok else 0.0,
            )
        )

        # 8. Answer Key Verification
        ans_ok, ans_issues = self.answer_verifier.bind_and_verify_answer(question)
        if not ans_ok:
            blocking_errors.extend(ans_issues)

        # 9. OCR Confidence Check
        if (
            question.ocr_confidence is not None
            and question.ocr_confidence < self.config.quality.min_ocr_confidence
        ):
            review_warnings.append(
                f"Low OCR confidence ({question.ocr_confidence:.2f} < {self.config.quality.min_ocr_confidence:.2f})."
            )

        # Determine final VerificationStatus
        if blocking_errors:
            # Distinguish MISMATCH vs NEEDS_REVIEW
            if any(
                "mismatch" in err.lower()
                or "latex" in err.lower()
                or "html" in err.lower()
                or "textHi=null" in err
                or "options integrity" in err.lower()
                for err in blocking_errors
            ):
                status = VerificationStatus.MISMATCH
            else:
                status = VerificationStatus.NEEDS_REVIEW
        elif review_warnings:
            status = VerificationStatus.NEEDS_REVIEW
        else:
            status = VerificationStatus.VERIFIED

        return QuestionVerificationResult(
            question_id=question.question_id,
            question_number=question.question_number,
            source_filename=question.source_filename,
            source_sha256=question.source_sha256,
            source_page=question.source_page,
            extraction_method=question.extraction_method.value,
            status=status,
            comparisons=comparisons,
            blocking_errors=blocking_errors,
            review_warnings=review_warnings,
        )

    @staticmethod
    def _normalized_similarity(raw_a: str, norm_b: str) -> float:
        """
        Compute similarity between raw extracted text and Unicode-normalized text,
        accounting for expected math symbol replacements (e.g. \\frac, \\times -> ×).
        """
        from core.math_extractor import MathExtractor

        a = re.sub(r"\s+", " ", (raw_a or "").strip())
        b = re.sub(r"\s+", " ", (norm_b or "").strip())
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        a_clean = MathExtractor().normalize_math_to_unicode(a).normalized_text
        a_clean = re.sub(r"</?(?:u|b|i|s|strike)>", "", a_clean, flags=re.IGNORECASE)
        b_clean = re.sub(r"\[(?:bold|underline):([^\]]+)\]", r"\1", b)
        return SequenceMatcher(None, a_clean, b_clean).ratio()
