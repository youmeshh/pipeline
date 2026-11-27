"""
Sanitizer & Language Governance Formatter (`core/sanitizer_formatter.py`)
Enforces strict U7 Academy content rules:
1. ZERO LATEX MATHEMATICAL NOTATION:
   Purges any residual LaTeX tags ($, \\frac, \\sqrt, \\times, etc.) and normalizes
   exclusively to standard Unicode: √, ÷, ×, +, −, =, ², ³, ⁴, °, ∠, ≅, π, θ, α, β, %.
2. SECTION-SPECIFIC LANGUAGE GOVERNANCE:
   - Sections 1, 2, 3 (Reasoning, GA, Quant): Bilingual ("text" and "textHi").
     Never silently copy English into Hindi fields.
   - Section 4 (English Comprehension, or Q76-Q100 in standard 100Q shift):
     MUST STRICTLY REMAIN IN ENGLISH. "textHi": None and all options "textHi": None.
3. FLUTTER FORMATTING COMPATIBILITY:
   - Never generate HTML underline tags (`<u>...</u>`).
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Tuple

from config import PipelineConfig
from core.math_extractor import MathExtractor
from core.rich_text_detector import RichTextDetector
from models.extracted_question import ExtractedQuestion, LanguageMode

RESIDUAL_LATEX_COMMAND_RE = re.compile(r"\\[a-zA-Z]+")
HTML_TAG_STRIP_RE = re.compile(r"</?(?:u|b|i|s|strike|span|div|p|br)\b[^>]*>", re.IGNORECASE)
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


class SanitizerFormatter:
    """
    Sanitizes and normalizes extracted questions and options before verification
    and CBT schema formatting.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.math_extractor = MathExtractor()
        self.rich_detector = RichTextDetector()

    def sanitize_text(
        self, text: Optional[str]
    ) -> Tuple[Optional[str], List[str]]:
        """
        Clean and normalize a single text field:
        - Normalize Unicode NFC
        - Convert HTML formatting tags to Flutter-compatible markers
        - Convert any LaTeX math expressions to clean Unicode
        - Collapse redundant horizontal spaces while preserving intentional line breaks
        """
        if text is None:
            return None, []

        warnings: List[str] = []
        working = unicodedata.normalize("NFC", text).strip()
        if not working:
            return "", warnings

        # 1. Convert HTML formatting tags (<b>, <u>, <s>) to Flutter markers
        working, _ = self.rich_detector.convert_html_formatting_to_flutter(working)

        # 2. Strip any remaining disallowed raw HTML tags
        if HTML_TAG_STRIP_RE.search(working):
            warnings.append("Stripped residual raw HTML tags.")
            working = HTML_TAG_STRIP_RE.sub("", working)

        # 3. Normalize mathematical notation to strict Unicode
        math_res = self.math_extractor.normalize_math_to_unicode(working)
        working = math_res.normalized_text
        warnings.extend(math_res.warnings)

        # 4. Check if any residual LaTeX backslash command survived
        if RESIDUAL_LATEX_COMMAND_RE.search(working) or "$" in working:
            warnings.append("Residual LaTeX syntax detected after Unicode normalization.")

        # 5. Clean whitespace
        lines = [MULTI_SPACE_RE.sub(" ", ln).strip() for ln in working.splitlines()]
        working = "\n".join(ln for ln in lines if ln)

        return working, warnings

    def enforce_question_governance(
        self, question: ExtractedQuestion
    ) -> ExtractedQuestion:
        """
        Apply all sanitization, Unicode math normalization, Flutter formatting,
        and Section 4 English-only (`textHi = None`) rules to an `ExtractedQuestion`.
        """
        is_english_section = (
            question.language_mode == LanguageMode.ENGLISH_ONLY
            or "english" in question.section_name.lower()
            or (
                self.config.quality.strict_hindi_null_for_english_section
                and 76 <= question.question_number <= 100
                and question.section_id == "SEC_4_ENGLISH"
            )
        )

        if is_english_section:
            question.language_mode = LanguageMode.ENGLISH_ONLY

        # Sanitize question stem
        clean_en, warn_en = self.sanitize_text(question.text_en or question.raw_text_en)
        question.text_en = clean_en or ""
        question.extraction_warnings.extend(warn_en)

        if is_english_section:
            question.raw_text_hi = None
            question.text_hi = None
            if question.passage is not None:
                question.passage.raw_text_hi = None
                question.passage.text_hi = None
        else:
            clean_hi, warn_hi = self.sanitize_text(question.text_hi or question.raw_text_hi)
            # Never silently copy English text into Hindi field
            if clean_hi and clean_hi.strip() == question.text_en.strip():
                question.text_hi = None
                question.extraction_warnings.append(
                    "Prevented duplicate English text from occupying Hindi textHi field."
                )
            else:
                question.text_hi = clean_hi
            question.extraction_warnings.extend(warn_hi)

        # Sanitize options
        for opt in question.options:
            opt_en, opt_warn_en = self.sanitize_text(opt.text_en or opt.raw_text_en)
            opt.text_en = opt_en or ""
            question.extraction_warnings.extend(opt_warn_en)

            if is_english_section:
                opt.raw_text_hi = None
                opt.text_hi = None
            else:
                opt_hi, opt_warn_hi = self.sanitize_text(opt.text_hi or opt.raw_text_hi)
                # For purely numeric/symbolic options (e.g. "45°", "12.5"), both English and Hindi
                # share the same universal numerical value; for prose options, never copy English prose into Hindi
                if opt_hi is not None:
                    opt.text_hi = opt_hi
                elif opt.text_en and not any(ch.isalpha() for ch in opt.text_en):
                    opt.text_hi = opt.text_en
                question.extraction_warnings.extend(opt_warn_hi)

        return question
