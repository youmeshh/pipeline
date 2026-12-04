"""
Rich Formatting Detector (`core/rich_text_detector.py`)
Addresses the known 01 Oct 2026 Tier-1 Shift 1 regression issue:
"Formatting detection" & Authoritative Flutter `FormattedText` compatibility (Bugs 7 & 8).

Rules enforced:
- Preserve Bold, Underline, Strike-through, Fill-in-the-blanks, Passages, Multi-line options,
  and Special symbols.
- Authoritative Flutter `FormattedText` (`lib/widget/formatted_text.dart`) compatibility:
  • Default `flutter_format_style = "SYMBOL_DELIMITED"` (`_delimiters = ['**', '__', '~~']`; `___+` = literal blank):
    - Bold: `**word**`
    - Underline: `__word__`
    - Strike-through: `~~word~~`
  • Legacy/Optional `"BRACKET_TAG"`: `[bold:word]`, `[underline:word]`, `/strike/`
- Excludes table/matrix border rects when extracting horizontal vector underlines so grid lines
  never create fake underlines.
- NEVER generate HTML underline tags (`<u>...</u>`) or raw HTML tags.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from core.math_extractor import SUBSCRIPT_MAP, SUPERSCRIPT_MAP
from core.text_extractor import TextExtractor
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

    def __init__(self, flutter_format_style: str = "SYMBOL_DELIMITED") -> None:
        style_norm = (flutter_format_style or "SYMBOL_DELIMITED").strip().upper()
        if style_norm in ("DELIMITER", "SYMBOL_DELIMITED"):
            self.flutter_format_style = "SYMBOL_DELIMITED"
        elif style_norm in ("BRACKET", "BRACKET_TAG"):
            self.flutter_format_style = "BRACKET_TAG"
        else:
            self.flutter_format_style = "SYMBOL_DELIMITED"

    def _wrap_bold(self, value: str) -> str:
        if self.flutter_format_style == "SYMBOL_DELIMITED":
            return f"**{value}**"
        return f"[bold:{value}]"

    def _wrap_underline(self, value: str) -> str:
        if self.flutter_format_style == "SYMBOL_DELIMITED":
            return f"__{value}__"
        return f"[underline:{value}]"

    def _wrap_strike(self, value: str) -> str:
        if self.flutter_format_style == "SYMBOL_DELIMITED":
            return f"~~{value}~~"
        return f"/{value}/"

    @staticmethod
    def extract_horizontal_underline_boxes_from_drawings(
        page_number: int,
        drawings: List[Dict[str, Any]],
        matrix_or_table_boxes: List[BoundingBox] | None = None,
    ) -> List[BoundingBox]:
        """
        Extract candidate horizontal underline / strikethrough segments from PyMuPDF
        `page.get_drawings()`, explicitly excluding table/matrix grid borders and
        full-width page rules so matrix cells (e.g. Q213) never trigger fake underlines.
        """
        excluded = matrix_or_table_boxes or []
        h_lines: List[BoundingBox] = []

        for d in drawings:
            rect = d.get("rect")
            if not rect or len(rect) != 4:
                continue
            x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
            w = x1 - x0
            h = y1 - y0

            # Underline/strikethrough stroke is a thin horizontal segment (width 8..280pt, height <= 3.5pt)
            if w < 8.0 or w > 320.0 or h > 3.5:
                continue

            # If the drawing is a closed 4-sided rectangle or multi-segment table cell box, skip it
            items = d.get("items") or []
            if any(it[0] == "re" and (y1 - y0) > 4.0 for it in items if isinstance(it, (list, tuple)) and it):
                continue

            candidate = BoundingBox(page_number=page_number, x0=x0, y0=y0, x1=x1, y1=y1)

            # Skip if inside any detected matrix/table diagram bounding box
            in_matrix = False
            for mbox in excluded:
                if (
                    mbox.page_number == page_number
                    and candidate.x0 >= mbox.x0 - 4.0
                    and candidate.x1 <= mbox.x1 + 4.0
                    and candidate.y0 >= mbox.y0 - 4.0
                    and candidate.y1 <= mbox.y1 + 4.0
                ):
                    in_matrix = True
                    break
            if not in_matrix:
                h_lines.append(candidate)

        return h_lines

    def detect_vector_underlines_on_spans(
        self,
        spans: List[RichTextSpan],
        horizontal_lines: List[BoundingBox],
        y_tolerance: float = 4.5,
    ) -> List[RichTextSpan]:
        """
        Many SSC CGL PDFs draw underlines as vector horizontal lines slightly below the
        text baseline rather than setting a font underline flag. This method inspects
        vector horizontal segments and marks overlapping spans as `is_underlined=True`
        or `is_strikethrough=True`.
        Never marks fill-in-the-blank underscore/dot spans (`______`) as underlined.
        """
        updated: List[RichTextSpan] = []
        for sp in spans:
            if re.fullmatch(r"[_\.\s]+", sp.text or ""):
                sp.is_underlined = False
                sp.is_strikethrough = False
                updated.append(sp)
                continue

            is_u = sp.is_underlined
            is_s = sp.is_strikethrough
            sp_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0

            for hline in horizontal_lines:
                if hline.page_number != sp.bbox.page_number:
                    continue
                # Check horizontal overlap (>= 40% of span width or >= 8pt on multi-word span)
                ox0 = max(sp.bbox.x0, hline.x0)
                ox1 = min(sp.bbox.x1, hline.x1)
                overlap_w = ox1 - ox0
                if overlap_w < min(max(2.0, sp.bbox.width * 0.40), max(4.0, hline.width * 0.65)):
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
        Enforces ADR-006 (`BUG-P1-02`):
        1. Preserves boundary whitespace baked inside spans (`'वस्तु '`, `' रुपये'`, `' ______ '`)
           and inserts a space across Devanagari <-> Digit/% and Word <-> Blank transitions even
           when `sp.bbox.x0 - prev_x1 <= 2.0pt`.
        2. Coalesces contiguous spans sharing identical `(is_bold, is_underlined, is_strikethrough)`
           style tuples (including internal spaces between same-styled words) before wrapping once,
           eliminating fragmented `**i****n** **high**` and `**__p__****__e__**` tokens.
        """
        if not spans:
            return "", []

        StyleTuple = Tuple[bool, bool, bool]
        PLAIN_STYLE: StyleTuple = (False, False, False)
        # List of [text_piece, Optional[StyleTuple]]; None style represents a neutral space separator
        tokens: List[List[Any]] = []
        detected: List[str] = []
        prev_x1: float | None = None
        prev_had_trailing_space = False
        prev_last_char = ""

        def _append_space() -> None:
            if tokens and tokens[-1][0] != " ":
                tokens.append([" ", None])

        for sp in spans:
            raw = sp.text
            if not raw:
                continue
            if sp.is_superscript:
                raw = raw.translate(SUPERSCRIPT_MAP)
            elif sp.is_subscript:
                raw = raw.translate(SUBSCRIPT_MAP)

            has_lead_ws = bool(raw[:1].isspace())
            has_trail_ws = bool(raw[-1:].isspace())
            core = re.sub(r"[ \t]+", " ", raw.strip())

            if not core:
                if has_lead_ws or has_trail_ws:
                    _append_space()
                    prev_had_trailing_space = True
                prev_x1 = max(prev_x1, sp.bbox.x1) if prev_x1 is not None else sp.bbox.x1
                continue

            first_char = core[0]
            need_sep = False
            if tokens:
                if prev_had_trailing_space or has_lead_ws:
                    need_sep = True
                elif prev_x1 is not None and (sp.bbox.x0 - prev_x1) > 2.0:
                    need_sep = True
                elif prev_last_char and TextExtractor.needs_script_or_blank_boundary_space(
                    prev_last_char, first_char
                ):
                    need_sep = True

            if need_sep:
                _append_space()

            is_blank_token = bool(re.fullmatch(r"[_\.]+", core))
            style: StyleTuple = (
                PLAIN_STYLE
                if is_blank_token
                else (bool(sp.is_bold), bool(sp.is_underlined), bool(sp.is_strikethrough))
            )
            tokens.append([core, style])

            prev_x1 = max(prev_x1, sp.bbox.x1) if prev_x1 is not None else sp.bbox.x1
            prev_had_trailing_space = has_trail_ws
            prev_last_char = core[-1]

        # Resolve neutral space tokens: if a space sits strictly between two tokens that share
        # the exact same non-plain style (e.g. 'in' + ' ' + 'high' + ' ' + 'spirits'), include
        # the space inside the styled run so we emit `**in high spirits**`; otherwise keep the
        # space outside the style markers as PLAIN_STYLE.
        for idx, tok in enumerate(tokens):
            if tok[1] is None:
                left_style = tokens[idx - 1][1] if idx > 0 else PLAIN_STYLE
                right_style = tokens[idx + 1][1] if (idx + 1) < len(tokens) else PLAIN_STYLE
                if (
                    left_style is not None
                    and left_style == right_style
                    and left_style != PLAIN_STYLE
                ):
                    tok[1] = left_style
                else:
                    tok[1] = PLAIN_STYLE

        # Coalesce adjacent tokens with identical StyleTuple
        coalesced: List[Tuple[str, StyleTuple]] = []
        for text_piece, st in tokens:
            st_tuple: StyleTuple = st if st is not None else PLAIN_STYLE
            if coalesced and coalesced[-1][1] == st_tuple:
                coalesced[-1] = (coalesced[-1][0] + text_piece, st_tuple)
            else:
                coalesced.append((text_piece, st_tuple))

        chunks: List[str] = []
        for segment_text, (is_b, is_u, is_s) in coalesced:
            if not segment_text:
                continue
            if (is_b or is_u or is_s) and segment_text.strip():
                formatted = segment_text
                if is_s:
                    formatted = self._wrap_strike(formatted)
                    if "strike" not in detected:
                        detected.append("strike")
                if is_u:
                    formatted = self._wrap_underline(formatted)
                    if "underline" not in detected:
                        detected.append("underline")
                if is_b:
                    formatted = self._wrap_bold(formatted)
                    if "bold" not in detected:
                        detected.append("bold")
                chunks.append(formatted)
            else:
                chunks.append(segment_text)

        full = TextExtractor.normalize_bilingual_and_blank_spacing("".join(chunks).strip())
        full, blank_detected = self.normalize_fill_in_the_blanks(full)
        if blank_detected and "fill_in_the_blank" not in detected:
            detected.append("fill_in_the_blank")

        return full, detected

    def convert_html_formatting_to_flutter(
        self, text: str
    ) -> Tuple[str, List[str]]:
        """
        Convert any legacy HTML `<b>`, `<u>`, `<s>`, `<strike>` tags (or bracket tags when
        operating in SYMBOL_DELIMITED mode) into U7 Flutter `FormattedText` compatible
        formatting markers, ensuring zero HTML underline tags remain.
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

        # If configured for authoritative SYMBOL_DELIMITED (`**`, `__`, `~~`), also upgrade
        # any legacy `[bold:...]` or `[underline:...]` bracket tags to `**...**` and `__...__`
        if self.flutter_format_style == "SYMBOL_DELIMITED":
            if "[underline:" in out:
                if "underline" not in detected:
                    detected.append("underline")
                out = re.sub(r"\[underline:([^\]]+)\]", r"__\1__", out)
            if "[bold:" in out:
                if "bold" not in detected:
                    detected.append("bold")
                out = re.sub(r"\[bold:([^\]]+)\]", r"**\1**", out)

        out, has_blank = self.normalize_fill_in_the_blanks(out)
        if has_blank and "fill_in_the_blank" not in detected:
            detected.append("fill_in_the_blank")

        return out, detected

    @staticmethod
    def normalize_fill_in_the_blanks(text: str) -> Tuple[str, bool]:
        """
        Standardize variable-length underscore or dot blanks into a clean 5-underscore blank `_____`
        without corrupting `__underlined__` words.
        """
        if not FILL_BLANK_RE.search(text):
            return text, False
        normalized = FILL_BLANK_RE.sub("_____", text)
        return normalized, True
