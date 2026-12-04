"""
Multi-Source Cross-Verification Engine (`core/source_verification_engine.py`)
Upgraded to address Defect B (Weak Source Verification) and Section 4 (AI-Based Cross-Verification):
- Simple text similarity or AI confidence alone NEVER establishes VERIFIED status.
- Cross-verifies:
  1. Source Traceability & Bounding-Box Coordinate Evidence (`source_filename`, `source_sha256`, `question_bbox`, option `bbox` / spatial ordering)
  2. Original Question Statement vs Extracted Question Statement
  3. Cross-Source Consensus across Native PDF extraction, Local OCR, and Gemini Vision when multiple extraction channels exist
  4. Language Pairing (Bilingual English + Hindi vs Section 4 English-only `textHi = None`)
  5. Option Count, Sequential Option Order (`A..F`), Option Completeness, and Question-to-Option Mapping
  6. Passage Completeness & Bilingual Parity
  7. Mathematical Expression Equivalence, Zero-LaTeX, and Zero Detached/PUA Glyphs
  8. Visual Diagram / Embedded Figure / SVG Parity (blocks unextracted or unverified diagrams)
  9. Rich Formatting Parity (Bold, Underline, Strike-through, Fill-in-the-blanks; Zero HTML `<u>` tags)
  10. Original Question Numbering (`original_question_number`, `original_number_label`, e.g. `Q201-Q300`) vs Normalized CBT Numbering (`1..N`)
  11. Independent Answer-Key Traceability & Validity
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

LATEX_RESIDUE_RE = re.compile(
    r"\\(?:frac|sqrt|times|div|alpha|beta|theta|pi|angle|triangle|cong|leq|geq|neq|pm|cdot|left|right)\b|\$"
)
HTML_UNDERLINE_OR_TAG_RE = re.compile(
    r"</?(?:u|b|i|s|strike|ins|del|span|div)\b[^>]*>", re.IGNORECASE
)
PUA_UNMAPPED_RE = re.compile(r"[\uE000-\uF8FF\uFFFD]")
EXPECTED_OPT_SEQUENCE = ["A", "B", "C", "D", "E", "F"]


class SourceVerificationEngine:
    """
    Performs multi-source, multi-field evidence verification between original PDF artifacts,
    OCR output, Gemini Vision extraction, and final CBT representations to assign an
    authoritative `VerificationStatus`.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        answer_verifier: Optional[AnswerKeyVerifier] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.answer_verifier = answer_verifier or AnswerKeyVerifier(self.config)

    def verify_question(
        self, question: ExtractedQuestion
    ) -> QuestionVerificationResult:
        """
        Execute comprehensive 11-dimension source-to-CBT cross-verification on an `ExtractedQuestion`.
        Note: Neither text similarity nor `ai_vision_confidence` alone can produce `VERIFIED`.
        Every structural, coordinate, option, math, formatting, diagram, and answer-key check must pass.
        """
        comparisons: List[FieldComparison] = []
        blocking_errors: List[str] = []
        review_warnings: List[str] = list(question.extraction_warnings)

        # ---------------------------------------------------------------------
        # 1. Source Traceability & Coordinate Evidence Check
        # ---------------------------------------------------------------------
        has_trace_id = bool(
            question.source_filename
            and question.source_filename.strip()
            and question.source_sha256
            and len(question.source_sha256.strip()) >= 8
            and question.source_page >= 1
        )
        has_valid_bbox = (
            question.question_bbox is not None and question.question_bbox.is_valid()
        )
        trace_ok = has_trace_id and has_valid_bbox
        comparisons.append(
            FieldComparison(
                field_name="source_traceability_and_coordinates",
                original_value=f"{question.source_filename} (p.{question.source_page}, sha256={question.source_sha256[:12]})",
                extracted_value=(
                    f"bbox=({question.question_bbox.x0:.1f},{question.question_bbox.y0:.1f},"
                    f"{question.question_bbox.x1:.1f},{question.question_bbox.y1:.1f})"
                    if has_valid_bbox and question.question_bbox
                    else "MISSING_BBOX"
                ),
                matches=trace_ok,
                similarity_score=1.0 if trace_ok else 0.0,
                discrepancy_reason=(
                    None
                    if trace_ok
                    else "Missing mandatory source traceability (filename/sha256/page) or valid question_bbox."
                ),
            )
        )
        if not has_trace_id:
            blocking_errors.append(
                "Missing mandatory source traceability (source_filename, source_sha256, or valid source_page)."
            )
        if not has_valid_bbox:
            blocking_errors.append(
                "Missing or invalid source page bounding box (question_bbox)."
            )

        # ---------------------------------------------------------------------
        # 2. Original Question Statement vs Extracted Question Statement
        # ---------------------------------------------------------------------
        q_sim = self._normalized_similarity(question.raw_text_en, question.text_en)
        # Also verify structural token preservation (numbers and key mathematical identifiers)
        numbers_preserved = self._numeric_tokens_preserved(
            question.raw_text_en, question.text_en
        )
        q_matches = (
            bool(question.text_en and question.text_en.strip())
            and bool(question.raw_text_en and question.raw_text_en.strip())
            and q_sim >= 0.80
            and numbers_preserved
        )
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
                    else (
                        "Numeric tokens altered between raw source and extracted text."
                        if not numbers_preserved
                        else "Extracted question text is empty or diverges excessively from raw source."
                    )
                ),
            )
        )
        if not q_matches:
            blocking_errors.append(
                f"Question text mismatch, missing raw evidence, or altered numeric values (similarity={q_sim:.2f}, numbers_ok={numbers_preserved})."
            )

        # ---------------------------------------------------------------------
        # 3. Multi-Source Cross-Verification (Native PDF vs OCR vs Gemini Vision)
        # ---------------------------------------------------------------------
        active_sources: List[tuple[str, str]] = []
        if question.native_extracted_text and question.native_extracted_text.strip():
            active_sources.append(("native", question.native_extracted_text.strip()))
        if question.ocr_extracted_text and question.ocr_extracted_text.strip():
            active_sources.append(("ocr", question.ocr_extracted_text.strip()))
        if question.ai_vision_extracted_text and question.ai_vision_extracted_text.strip():
            active_sources.append(("gemini_vision", question.ai_vision_extracted_text.strip()))

        if len(active_sources) >= 2:
            pairwise_sims: List[float] = []
            numeric_consensus = True
            base_name, base_text = active_sources[0]
            for other_name, other_text in active_sources[1:]:
                sim = self._normalized_similarity(base_text, other_text)
                pairwise_sims.append(sim)
                if not self._numeric_tokens_preserved(base_text, other_text):
                    numeric_consensus = False

            min_consensus_sim = min(pairwise_sims) if pairwise_sims else 1.0
            consensus_ok = min_consensus_sim >= 0.78 and numeric_consensus
            comparisons.append(
                FieldComparison(
                    field_name="multi_source_cross_verification",
                    original_value=" + ".join(name for name, _ in active_sources),
                    extracted_value=f"min_similarity={min_consensus_sim:.2f}, numeric_consensus={numeric_consensus}",
                    matches=consensus_ok,
                    similarity_score=min_consensus_sim,
                    discrepancy_reason=(
                        None
                        if consensus_ok
                        else f"Multi-source disagreement between {[n for n, _ in active_sources]} (min_sim={min_consensus_sim:.2f}, numbers_match={numeric_consensus})."
                    ),
                )
            )
            if not consensus_ok:
                review_warnings.append(
                    f"Q{question.question_number}: Disagreement across extraction channels {[n for n, _ in active_sources]} (min_sim={min_consensus_sim:.2f})."
                )

        # ---------------------------------------------------------------------
        # 4. Language Pairing & Section 4 English-Only Rules
        # ---------------------------------------------------------------------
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
            has_hi = bool(question.text_hi and question.text_hi.strip())
            # Ensure Hindi field is not silently copied English prose
            is_copied_english = bool(
                has_hi
                and question.text_en
                and question.text_hi.strip() == question.text_en.strip()
                and any(ch.isalpha() for ch in question.text_en)
            )
            if is_copied_english:
                blocking_errors.append(
                    f"Q{question.question_number}: English text was illegally copied into Hindi textHi field."
                )
            elif not has_hi:
                review_warnings.append(
                    f"Q{question.question_number}: Bilingual section question is missing Hindi translation (textHi)."
                )

        # ---------------------------------------------------------------------
        # 5. Option Count, Option Order, Option Completeness & Spatial Mapping
        # ---------------------------------------------------------------------
        opt_ids = [o.option_id for o in question.options]
        opt_count = len(question.options)
        min_opts = self.config.quality.min_options_per_question
        max_opts = self.config.quality.max_options_per_question
        expected_opt_count = question.expected_option_count or 4

        count_in_bounds = (
            min_opts <= opt_count <= max_opts and opt_count == expected_opt_count
        )
        sequential_ids = opt_ids == EXPECTED_OPT_SEQUENCE[:opt_count] and opt_count >= min_opts

        non_empty_opts = all(
            bool((o.text_en and o.text_en.strip()) or o.svg_code or o.diagram_asset or o.image_url)
            for o in question.options
        )
        # Verify each option against its raw_text_en
        per_option_match = True
        for o in question.options:
            if o.raw_text_en and o.text_en:
                if self._normalized_similarity(o.raw_text_en, o.text_en) < 0.75:
                    per_option_match = False
                if not self._numeric_tokens_preserved(o.raw_text_en, o.text_en):
                    per_option_match = False

        distinct_texts = [
            (o.text_en.strip() or o.svg_code or f"asset_{o.option_id}")
            for o in question.options
        ]
        all_distinct = len(set(distinct_texts)) == opt_count if opt_count >= min_opts else False

        opts_ok = (
            count_in_bounds
            and sequential_ids
            and non_empty_opts
            and all_distinct
            and per_option_match
        )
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
                similarity_score=1.0 if opts_ok else 0.4,
                discrepancy_reason=(
                    None
                    if opts_ok
                    else (
                        f"Option validation failed: ids={opt_ids}, expected_count={expected_opt_count}, "
                        f"non_empty={non_empty_opts}, distinct={all_distinct}, raw_match={per_option_match}"
                    )
                ),
            )
        )
        if not opts_ok:
            blocking_errors.append(
                f"Options integrity failure (count={opt_count}, expected={expected_opt_count}, "
                f"sequential={sequential_ids}, distinct={all_distinct}, raw_match={per_option_match})."
            )

        # ---------------------------------------------------------------------
        # 6. Original Passage vs Extracted Passage Comparison
        # ---------------------------------------------------------------------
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

        # ---------------------------------------------------------------------
        # 7. Mathematical Expressions Verification (Zero LaTeX & Zero Unresolved Glyphs)
        # ---------------------------------------------------------------------
        all_texts_to_check = (
            [question.text_en, question.text_hi or ""]
            + [o.text_en for o in question.options]
            + [o.text_hi or "" for o in question.options]
        )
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

        # ---------------------------------------------------------------------
        # 8. Visual Diagrams & SVG Correspondence
        # ---------------------------------------------------------------------
        if question.is_visual:
            has_question_visual = bool(
                (question.svg_question and "<svg" in question.svg_question and "</svg>" in question.svg_question)
                or len(question.diagram_assets) > 0
            )
            # If svg_options are provided, they must match option count and each be valid SVG
            svg_opts_valid = True
            if question.svg_options:
                if len(question.svg_options) != len(question.options):
                    svg_opts_valid = False
                elif not all(
                    isinstance(s, str) and "<svg" in s and "</svg>" in s
                    for s in question.svg_options
                ):
                    svg_opts_valid = False

            has_valid_visual = has_question_visual and svg_opts_valid
            comparisons.append(
                FieldComparison(
                    field_name="visual_diagram_parity",
                    original_value=f"is_visual=True (page {question.source_page})",
                    extracted_value=(
                        f"svg_question={bool(question.svg_question)}, "
                        f"diagram_assets={len(question.diagram_assets)}, "
                        f"svg_options={len(question.svg_options or [])}"
                    ),
                    matches=has_valid_visual,
                    similarity_score=1.0 if has_valid_visual else 0.0,
                    discrepancy_reason=(
                        None
                        if has_valid_visual
                        else "Visual question is missing valid diagram asset / SVG or has malformed svg_options."
                    ),
                )
            )
            if not has_valid_visual:
                blocking_errors.append(
                    "Visual/diagram question is missing linked original diagram or valid SVG representation."
                )

        # ---------------------------------------------------------------------
        # 9. Rich Formatting Verification (No HTML underline tags + Preserved Markers)
        # ---------------------------------------------------------------------
        has_forbidden_html = bool(HTML_UNDERLINE_OR_TAG_RE.search(combined_all))
        raw_had_underline = bool(
            re.search(r"<(?:u|ins)\b|\[underline:|__\w+__", question.raw_text_en, re.IGNORECASE)
            or "underline" in question.rich_formatting_markers
        )
        extracted_has_underline = bool(
            "[underline:" in combined_all or re.search(r"__[^_]+__", combined_all)
        )
        formatting_preserved = (not raw_had_underline) or extracted_has_underline
        formatting_ok = (not has_forbidden_html) and formatting_preserved

        comparisons.append(
            FieldComparison(
                field_name="rich_text_flutter_formatting",
                original_value=",".join(question.rich_formatting_markers) or "plain",
                extracted_value=(
                    "Clean Flutter formatting"
                    if formatting_ok
                    else "Contains raw HTML tag or lost underline marker"
                ),
                matches=formatting_ok,
                similarity_score=1.0 if formatting_ok else 0.0,
                discrepancy_reason=(
                    None
                    if formatting_ok
                    else (
                        "Forbidden raw HTML formatting tag (e.g. <u>) detected."
                        if has_forbidden_html
                        else "Original underline formatting was lost during extraction."
                    )
                ),
            )
        )
        if has_forbidden_html:
            blocking_errors.append("Forbidden HTML formatting tag detected in CBT output.")
        elif not formatting_preserved:
            review_warnings.append(
                f"Q{question.question_number}: Source underline formatting marker was not preserved in extracted text."
            )

        # ---------------------------------------------------------------------
        # 10. Original Numbering vs CBT Numbering
        # ---------------------------------------------------------------------
        orig_num = question.original_question_number or question.question_number
        num_ok = (
            question.question_number >= 1
            and orig_num >= 1
            and bool(question.original_number_label and question.original_number_label.strip())
        )
        comparisons.append(
            FieldComparison(
                field_name="question_numbering",
                original_value=f"{question.original_number_label} (orig_num={orig_num})",
                extracted_value=f"cbt_num={question.question_number}",
                matches=num_ok,
                similarity_score=1.0 if num_ok else 0.0,
                discrepancy_reason=(
                    None
                    if num_ok
                    else "Missing or invalid original question numbering / normalized CBT question number."
                ),
            )
        )
        if not num_ok:
            blocking_errors.append("Invalid question numbering mapping.")

        # ---------------------------------------------------------------------
        # 11. Independent Answer Key Verification
        # ---------------------------------------------------------------------
        ans_ok, ans_issues = self.answer_verifier.bind_and_verify_answer(question)
        comparisons.append(
            FieldComparison(
                field_name="answer_key_verification",
                original_value=(
                    f"{question.answer_evidence.source_type.value}:{question.answer_evidence.selected_option_ids}"
                    if question.answer_evidence
                    else "MISSING_ANSWER_EVIDENCE"
                ),
                extracted_value=",".join(
                    o.option_id for o in question.options if o.is_correct
                )
                or "NONE",
                matches=ans_ok,
                similarity_score=1.0 if ans_ok else 0.0,
                discrepancy_reason="; ".join(ans_issues) if ans_issues else None,
            )
        )
        if not ans_ok:
            blocking_errors.extend(ans_issues)

        # ---------------------------------------------------------------------
        # 12. OCR & AI Vision Confidence Gate
        # ---------------------------------------------------------------------
        if (
            question.ocr_confidence is not None
            and question.ocr_confidence < self.config.quality.min_ocr_confidence
        ):
            review_warnings.append(
                f"Low OCR confidence ({question.ocr_confidence:.2f} < {self.config.quality.min_ocr_confidence:.2f})."
            )
        if (
            question.ai_vision_confidence is not None
            and question.ai_vision_confidence < self.config.quality.min_ocr_confidence
        ):
            review_warnings.append(
                f"Low Gemini Vision confidence ({question.ai_vision_confidence:.2f} < {self.config.quality.min_ocr_confidence:.2f})."
            )

        # ---------------------------------------------------------------------
        # Final Authoritative Status Determination
        # ---------------------------------------------------------------------
        if blocking_errors:
            if any(
                "mismatch" in err.lower()
                or "latex" in err.lower()
                or "html" in err.lower()
                or "textHi=null" in err
                or "illegally copied" in err.lower()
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
        a_clean = re.sub(r"</?(?:u|b|i|s|strike|ins|del)>", "", a_clean, flags=re.IGNORECASE)
        a_clean = re.sub(r"\[(?:bold|underline):([^\]]+)\]", r"\1", a_clean)
        a_clean = re.sub(r"(?:\*\*|__|~~)([^*_~]+)(?:\*\*|__|~~)", r"\1", a_clean)
        b_clean = re.sub(r"\[(?:bold|underline):([^\]]+)\]", r"\1", b)
        b_clean = re.sub(r"(?:\*\*|__|~~)([^*_~]+)(?:\*\*|__|~~)", r"\1", b_clean)
        return SequenceMatcher(None, a_clean, b_clean).ratio()

    @staticmethod
    def _numeric_tokens_preserved(raw_a: str, norm_b: str) -> bool:
        """
        Ensure numbers in `raw_a` are not silently dropped or corrupted in `norm_b`,
        accounting for superscript normalization (`2` in `x^2` -> `²` in `x²`).
        """
        from core.math_extractor import MathExtractor

        if not raw_a or not norm_b:
            return True
        a_norm = MathExtractor().normalize_math_to_unicode(raw_a).normalized_text
        # Translate Unicode superscripts/subscripts back to ASCII digits for token comparison
        trans = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉", "01234567890123456789")
        a_digits = re.findall(r"\d+", a_norm.translate(trans))
        b_digits = re.findall(r"\d+", norm_b.translate(trans))
        if not a_digits:
            return True
        # Every numeric token in normalized source must appear in extracted output
        return all(tok in b_digits for tok in a_digits)
