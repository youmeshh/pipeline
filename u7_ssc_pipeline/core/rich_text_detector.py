"""
Rich Formatting Detector (`core/rich_text_detector.py`)
Addresses the known 01 Oct 2026 Tier-1 Shift 1 regression issue:
"Formatting detection" & Flutter formatting compatibility.

Rules enforced:
- Preserve Bold, Underline, Strike-through, Fill-in-the-blanks, Passages, Multi-line options,
  and Special symbols.
- Configurable Flutter formatting compatibility (`flutter_format_style`):
  • "BRACKET_TAG" (default): `[bold:word]`, `[underline:word]`, `/strike/`
  • "SYMBOL_DELIMITED": `**word**`, `__word__`, `/strike/`
- NEVER generate HTML underline tags (<u>...</u>) or raw HTML tags.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from models.extracted_question import BoundingBox, RichTextSpan

HTML_BOLD_RE = re.compile(r"<(?:b|strong)>(.*?)</(?:b|strong)>", re.IGNORECASE | re.DOTALL)
HTML_UNDERLINE_RE = re.compile(r"<(?:u|ins)>(.*?)</(?:u|ins)>", re.IGNORECASE | re.DOTALL)
HTML_STRIKE_RE = re.compile(r"<(?:s|strike|del)>(.*?)</(?:s|strike|del)>", re.IGNORECASE | re.DOTALL)
FILL_BLANK_RE = re.compile(r"_{3,}|\.{4,}")


class RichTextDetector:
    """
    Detects bold, underline (including vector horizontal line segments directly beneath
    words in English Comprehension / Reasoning), strike-through, and fill-in-the-blanks,
    converting them into U7 Flutter-compatible markers without HTML tags.
    """

    def __init__(self, flutter_format_style: str = "BRACKET_TAG") -> None:
        self.flutter_format_style = flutter_format_style

    def _wrap_bold(self, value: str) -> str:
        if self.flutter_format_style == "SYMBOL_DELIMITED":
            return f"**{value}**"
        return f"[bold:{value}]"

    def _wrap_underline(self, value: str) -> str:
        if self.flutter_format_style == "SYMBOL_DELIMITED":
            return f"__{value}__"
        return f"[underline:{value}]"

    @staticmethod
    def _wrap_strike(value: str) -> str:
        return f"/{value}/"

    def detect_vector_underlines_on_spans(
        self,
        spans: List[RichTextSpan],
        horizontal_lines: List[BoundingBox],
        y_tolerance: float = 4.0,
    ) -> List[RichTextSpan]:
        """
        Many SSC CGL PDFs draw underlines as vector horizontal lines slightly below the
        text baseline rather than setting a font underline flag. This method inspects
        vector horizontal segments and marks overlapping spans as `is_underlined=True`
        or `is_strikethrough=True`.
        """
        updated: List[RichTextSpan] = []
        for sp in spans:
            is_u = sp.is_underlined
            is_s = sp.is_strikethrough
            sp_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0

            for hline in horizontal_lines:
                if hline.page_number != sp.bbox.page_number:
                    continue
                # Check horizontal overlap (>= 50% of span width)
                ox0 = max(sp.bbox.x0, hline.x0)
                ox1 = min(sp.bbox.x1, hline.x1)
                if (ox1 - ox0) < max(2.0, sp.bbox.width * 0.45):
                    continue

                hline_y = (hline.y0 + hline.y1) / 2.0
                # Underline lies near bottom edge (y1) of span
                if abs(hline_y - sp.bbox.y1) <= y_tolerance:
                    is_u = True
                # Strikethrough passes near vertical center of span
                elif abs(hline_y - sp_mid_y) <= (sp.bbox.height * 0.25):
                    is_s = True

            sp.is_underlined = is_u
            sp.is_strikethrough = is_s
            updated.append(sp)

        return updated

    def apply_flutter_rich_markers_to_spans(
        self, spans: List[RichTextSpan]
    ) -> Tuple[str, List[str]]:
        """
        Serialize a sequence of `RichTextSpan` objects into U7 Flutter-compatible text
        and return `(formatted_text, detected_markers)`.
        """
        if not spans:
            return "", []

        chunks: List[str] = []
        detected: List[str] = []
        prev_x1: float | None = None

        for sp in spans:
            raw = sp.text
            if not raw:
                continue
            lead_space = ""
            if (
                prev_x1 is not None
                and (sp.bbox.x0 - prev_x1) > 2.0
                and chunks
                and not chunks[-1].endswith(" ")
                and not raw.startswith(" ")
            ):
                lead_space = " "

            core = raw.strip()
            if not core:
                chunks.append(raw)
                prev_x1 = sp.bbox.x1
                continue

            formatted = core
            if sp.is_strikethrough:
                formatted = self._wrap_strike(formatted)
                if "strike" not in detected:
                    detected.append("strike")
            if sp.is_underlined:
                formatted = self._wrap_underline(formatted)
                if "underline" not in detected:
                    detected.append("underline")
            if sp.is_bold:
                formatted = self._wrap_bold(formatted)
                if "bold" not in detected:
                    detected.append("bold")

            chunks.append(f"{lead_space}{formatted}")
            prev_x1 = sp.bbox.x1

        full = "".join(chunks).strip()
        full, blank_detected = self.normalize_fill_in_the_blanks(full)
        if blank_detected and "fill_in_the_blank" not in detected:
            detected.append("fill_in_the_blank")

        return full, detected

    def convert_html_formatting_to_flutter(
        self, text: str
    ) -> Tuple[str, List[str]]:
        """
        Convert any legacy HTML `<b>`, `<u>`, `<s>`, `<strike>` tags into U7 Flutter
        compatible formatting markers, ensuring zero HTML underline tags remain.
        """
        if not text:
            return "", []

        detected: List[str] = []
        out = text

        if HTML_UNDERLINE_RE.search(out):
            detected.append("underline")
            out = HTML_UNDERLINE_RE.sub(lambda m: self._wrap_underline(m.group(1)), out)

        if HTML_BOLD_RE.search(out):
            detected.append("bold")
            out = HTML_BOLD_RE.sub(lambda m: self._wrap_bold(m.group(1)), out)

        if HTML_STRIKE_RE.search(out):
            detected.append("strike")
            out = HTML_STRIKE_RE.sub(lambda m: self._wrap_strike(m.group(1)), out)

        out, has_blank = self.normalize_fill_in_the_blanks(out)
        if has_blank:
            detected.append("fill_in_the_blank")

        return out, detected

    @staticmethod
    def normalize_fill_in_the_blanks(text: str) -> Tuple[str, bool]:
        """Standardize variable-length underscore or dot blanks into a clean 5-underscore blank `_____`."""
        if not FILL_BLANK_RE.search(text):
            return text, False
        normalized = FILL_BLANK_RE.sub("_____", text)
        return normalized, True
