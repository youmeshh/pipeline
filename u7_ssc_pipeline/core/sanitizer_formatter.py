"""
Sanitizer & Language Governance Formatter (`core/sanitizer_formatter.py`)
Enforces strict U7 Academy content rules:
1. ZERO LATEX MATHEMATICAL NOTATION:
   Purges any residual LaTeX tags ($, \\frac, \\sqrt, \\times, etc.) and normalizes
   exclusively to standard Unicode: √, ÷, ×, +, −, =, ², ³, ⁴, °, ∠, ≅, π, θ, α, β, %.
2. SECTION-SPECIFIC LANGUAGE GOVERNANCE:
   - Bilingual sections (Reasoning, GA, Quant, Computer): Bilingual ("text" and "textHi").
     Never silently copy English prose into Hindi fields.
   - English Comprehension section (`SEC_4_ENGLISH` / `ENGLISH_ONLY`):
     MUST STRICTLY REMAIN IN ENGLISH regardless of question numbering (supports 25Q, 45Q, 100Q, Q201+, etc.).
     "textHi": None and all options "textHi": None.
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
from core.text_extractor import TextExtractor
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
        self.rich_detector = RichTextDetector(
            flutter_format_style=self.config.schema_adapter.flutter_format_style
        )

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
        working, detected_markers = self.rich_detector.convert_html_formatting_to_flutter(working)

        # 2. Strip any remaining disallowed raw HTML tags
        if HTML_TAG_STRIP_RE.search(working):
            warnings.append("Stripped residual raw HTML tags.")
            working = HTML_TAG_STRIP_RE.sub("", working)

        # 3. Normalize mathematical notation to strict Unicode and strip zero-width artifacts
        math_res = self.math_extractor.normalize_math_to_unicode(working)
        working = self.math_extractor.strip_zero_width_artifacts(
            math_res.normalized_text
        )
        warnings.extend(math_res.warnings)

        # 4. Check if any residual LaTeX backslash command survived
        if RESIDUAL_LATEX_COMMAND_RE.search(working) or "$" in working:
            warnings.append("Residual LaTeX syntax detected after Unicode normalization.")

        # 4b. Normalize Type3 duplicated Devanagari dependent vowel signs/matras (e.g. फ़ॉॉर्मैट -> फ़ॉर्मैट)
        working = re.sub(
            r"([\u093e-\u094c\u094e\u094f\u0962\u0963\u093c\u094d\u0901-\u0903])\1+",
            r"\1",
            working,
        )

        # 4c. Clean bold delimiters trapped across colons/slashes (e.g. `number**: 43...**`, `सा**/**से`)
        working = re.sub(r"\*\*\s*/\s*\*\*", "/", working)

        def _shift_unclosed_colon_bold(m: re.Match[str]) -> str:
            prefix = working[: m.start()]
            if prefix.count("**") % 2 == 0:
                return f"{m.group(1)}{m.group(2)}{m.group(3) or ' '}**"
            return m.group(0)

        working = re.sub(
            r"([A-Za-z0-9\u0900-\u097F])\*\*(:)(\s*)(?=[^\s\*])",
            _shift_unclosed_colon_bold,
            working,
        )
        working = re.sub(r"\*\*\s*\*\*", "", working)

        # 4d. Fix superscript spacing (`64x ²+` -> `64x² +`) and `△XY Z` -> `△XYZ`
        working = re.sub(r"([A-Za-z0-9\)])\s+([²³⁴])", r"\1\2", working)
        working = re.sub(r"([²³⁴])([+\−=])", r"\1 \2", working)
        working = re.sub(r"(△[A-Z]{1,2})\s+([A-Z]\b)", r"\1\2", working)

        # 4e. Ensure a clean space after lowercase sentence periods before Capitalized/numbered markers (`word.**Prudent**`, `.2. `)
        working = re.sub(
            r"([a-z]{2,}\.)(\*{0,2}_{0,2}(?:[A-Z][a-z]+|\d+\.))",
            r"\1 \2",
            working,
        )

        # 5. Clean whitespace and enforce Devanagari<->digit/% and blank spacing (ADR-006)
        lines = [
            TextExtractor.normalize_bilingual_and_blank_spacing(
                MULTI_SPACE_RE.sub(" ", ln).strip()
            )
            for ln in working.splitlines()
        ]
        working = "\n".join(ln for ln in lines if ln)

        return working, warnings

    def enforce_question_governance(
        self, question: ExtractedQuestion
    ) -> ExtractedQuestion:
        """
        Apply all sanitization, Unicode math normalization, Flutter formatting,
        and English Comprehension (`textHi = None`) rules to an `ExtractedQuestion`.
        Does NOT assume English Comprehension is fixed at Q76-Q100.
        """
        is_english_section = (
            question.language_mode == LanguageMode.ENGLISH_ONLY
            or "english" in question.section_name.lower()
            or (
                self.config.quality.strict_hindi_null_for_english_section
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
            # ADR-002 Lossless 2D Math Option Policy:
            # When an option has stacked 2D fractions or unrendered vector math and `text_en` was
            # intentionally cleared to `""` so the 300-DPI PNG crop (`image_url`) is authoritative,
            # never resurrect flattened garbage from `opt.raw_text_en`!
            if (opt.has_stacked_fraction or opt.has_unrendered_vector_math) and opt.text_en == "":
                opt.text_en = ""
                opt.text_hi = None if is_english_section else ""
                if is_english_section:
                    opt.raw_text_hi = None
                continue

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
