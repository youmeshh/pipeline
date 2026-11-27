"""
Direct Text & Span Extractor (`core/text_extractor.py`)
Handles text ordering, baseline grouping, bilingual Hindi/English segmentation,
and deduplication between text and visual layers for Hybrid PDFs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from models.extracted_question import BoundingBox, RichTextSpan

DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")


@dataclass
class ReconstructedLine:
    """A single horizontal line reconstructed from spatially ordered spans."""

    page_number: int
    text: str
    bbox: BoundingBox
    spans: List[RichTextSpan] = field(default_factory=list)

    @property
    def has_hindi(self) -> bool:
        return bool(DEVANAGARI_CHAR_RE.search(self.text))

    @property
    def has_english(self) -> bool:
        return bool(LATIN_CHAR_RE.search(self.text))


class TextExtractor:
    """
    Extracts and orders text spans from text-based and hybrid PDF pages, preserving
    superscripts, subscripts, bilingual Hindi/English separation, and exact bounding boxes.
    """

    def __init__(self, line_y_tolerance: float = 3.5) -> None:
        self.line_y_tolerance = line_y_tolerance

    def sort_and_group_spans_into_lines(
        self, spans: List[RichTextSpan]
    ) -> List[ReconstructedLine]:
        """
        Group spans by baseline vertical proximity (`line_y_tolerance`) and sort
        left-to-right (`x0`), merging superscripts/subscripts onto their parent line.
        """
        if not spans:
            return []

        # Sort primarily by vertical midpoint, secondarily by x0
        sorted_spans = sorted(
            spans,
            key=lambda s: (
                s.bbox.page_number,
                round((s.bbox.y0 + s.bbox.y1) / 2.0, 1),
                s.bbox.x0,
            ),
        )

        lines: List[ReconstructedLine] = []
        current_group: List[RichTextSpan] = []
        current_mid_y: Optional[float] = None
        current_page: Optional[int] = None

        for sp in sorted_spans:
            if not sp.text.strip() and sp.text != " ":
                continue
            mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
            # Allow slightly larger vertical offset for superscripts/subscripts
            tol = self.line_y_tolerance * (1.8 if (sp.is_superscript or sp.is_subscript) else 1.0)
            if (
                current_group
                and current_page == sp.bbox.page_number
                and current_mid_y is not None
                and abs(mid_y - current_mid_y) <= tol
            ):
                current_group.append(sp)
            else:
                if current_group:
                    lines.append(self._build_line_from_group(current_group))
                current_group = [sp]
                current_mid_y = mid_y
                current_page = sp.bbox.page_number

        if current_group:
            lines.append(self._build_line_from_group(current_group))

        return lines

    def _build_line_from_group(self, group: List[RichTextSpan]) -> ReconstructedLine:
        ordered = sorted(group, key=lambda s: s.bbox.x0)
        parts: List[str] = []
        prev_x1: Optional[float] = None

        for sp in ordered:
            chunk = sp.text
            if prev_x1 is not None and (sp.bbox.x0 - prev_x1) > 2.0:
                if parts and not parts[-1].endswith(" ") and not chunk.startswith(" "):
                    parts.append(" ")
            parts.append(chunk)
            prev_x1 = sp.bbox.x1

        joined = "".join(parts).strip()
        page_num = ordered[0].bbox.page_number
        bbox = BoundingBox(
            page_number=page_num,
            x0=min(s.bbox.x0 for s in ordered),
            y0=min(s.bbox.y0 for s in ordered),
            x1=max(s.bbox.x1 for s in ordered),
            y1=max(s.bbox.y1 for s in ordered),
        )
        return ReconstructedLine(
            page_number=page_num,
            text=joined,
            bbox=bbox,
            spans=ordered,
        )

    def split_bilingual_text(
        self, raw_block_text: str, force_english_only: bool = False
    ) -> Tuple[str, Optional[str]]:
        """
        Separate an SSC bilingual text block into (english_text, hindi_text).
        Preserves original wording and never translates content automatically.
        If `force_english_only` is True (e.g., Section 4 English Comprehension Q76-Q100),
        returns `(raw_block_text.strip(), None)`.
        """
        cleaned = raw_block_text.strip()
        if not cleaned:
            return "", None

        if force_english_only:
            return cleaned, None

        if not DEVANAGARI_CHAR_RE.search(cleaned):
            # Pure English block; Hindi is genuinely absent in source
            return cleaned, None

        # Strategy 1: Explicit line-by-line bilingual separation
        en_lines: List[str] = []
        hi_lines: List[str] = []

        for raw_line in cleaned.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            hi_chars = len(DEVANAGARI_CHAR_RE.findall(line))
            has_hi = hi_chars > 0
            has_en = bool(LATIN_CHAR_RE.search(line))
            has_long_english_word = bool(re.search(r"[A-Za-z]{4,}", line))

            if has_hi and (not has_en or (hi_chars >= 3 and not has_long_english_word)):
                hi_lines.append(line)
            elif has_en and not has_hi:
                en_lines.append(line)
            else:
                # Mixed line (e.g., "In ΔABC / ΔABC में" or inline Separator)
                en_part, hi_part = self._split_inline_bilingual_line(line)
                if en_part:
                    en_lines.append(en_part)
                if hi_part:
                    hi_lines.append(hi_part)

        en_text = " ".join(en_lines).strip()
        hi_text = " ".join(hi_lines).strip() if hi_lines else None

        # Never silently copy English into Hindi
        if hi_text and hi_text == en_text:
            hi_text = None

        return en_text or cleaned, hi_text

    def _split_inline_bilingual_line(self, line: str) -> Tuple[str, Optional[str]]:
        """Split a single line that contains both English and Hindi segments."""
        # Check common SSC bilingual delimiters (" / ", " | ", " || ")
        for delim in (" || ", " | ", " / "):
            if delim in line:
                segments = [seg.strip() for seg in line.split(delim) if seg.strip()]
                en_segs = [s for s in segments if not DEVANAGARI_CHAR_RE.search(s)]
                hi_segs = [s for s in segments if DEVANAGARI_CHAR_RE.search(s)]
                if en_segs and hi_segs:
                    return " ".join(en_segs), " ".join(hi_segs)

        # Locate transition point where Devanagari script begins
        match = DEVANAGARI_CHAR_RE.search(line)
        if match and match.start() > 3:
            idx = match.start()
            en_candidate = line[:idx].strip(" -/|")
            hi_candidate = line[idx:].strip()
            if LATIN_CHAR_RE.search(en_candidate):
                return en_candidate, hi_candidate

        return line, None

    def merge_hybrid_text_and_ocr(
        self,
        direct_lines: List[ReconstructedLine],
        ocr_lines: List[ReconstructedLine],
        iou_threshold: float = 0.45,
    ) -> List[ReconstructedLine]:
        """
        Combine direct PDF text extraction with OCR lines for Hybrid PDFs.
        Prevents duplicate extraction by checking bounding box intersection-over-union (IoU)
        and fills in missing text regions (such as rasterized formulas or scanned fragments).
        """
        merged = list(direct_lines)
        for ocr_line in ocr_lines:
            is_duplicate = False
            for direct_line in direct_lines:
                if direct_line.page_number != ocr_line.page_number:
                    continue
                if self._compute_bbox_overlap_ratio(direct_line.bbox, ocr_line.bbox) >= iou_threshold:
                    is_duplicate = True
                    break
            if not is_duplicate and ocr_line.text.strip():
                merged.append(ocr_line)

        return sorted(
            merged,
            key=lambda ln: (ln.page_number, round(ln.bbox.y0, 1), round(ln.bbox.x0, 1)),
        )

    @staticmethod
    def _compute_bbox_overlap_ratio(a: BoundingBox, b: BoundingBox) -> float:
        """Return intersection area divided by the smaller box area."""
        ix0 = max(a.x0, b.x0)
        iy0 = max(a.y0, b.y0)
        ix1 = min(a.x1, b.x1)
        iy1 = min(a.y1, b.y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter_area = (ix1 - ix0) * (iy1 - iy0)
        min_area = min(max(1.0, a.area), max(1.0, b.area))
        return inter_area / min_area
