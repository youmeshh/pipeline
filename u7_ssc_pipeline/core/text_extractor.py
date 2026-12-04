"""
Direct Text & Span Extractor (`core/text_extractor.py`)
Handles text ordering, baseline grouping, horizontal row clustering (to eliminate
slight vertical jitter on option rows), bilingual Hindi/English segmentation
(including balanced-parenthesis trailing Hindi extraction for nested parens),
and deduplication between text and visual layers for Hybrid PDFs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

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
        Also clusters spans with slight vertical jitter (`|y0 - y0| <= 3.5pt`) on the
        same row so `(B)` at `y=141.0` and `(A)` at `y=141.3` sort left-to-right (`A` before `B`).
        """
        if not spans:
            return []

        valid_spans = [
            s for s in spans if s.text.strip() or s.text == " "
        ]
        if not valid_spans:
            return []

        # Separate normal baseline spans from detached KaTeX / superscripts so we can
        # establish clean row clusters first, then bind superscripts/KaTeX to their parent row.
        sorted_by_y = sorted(
            valid_spans,
            key=lambda s: (s.bbox.page_number, s.bbox.y0, s.bbox.x0),
        )

        row_clusters: List[List[RichTextSpan]] = []
        for sp in sorted_by_y:
            mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
            is_katex = any(
                kw in sp.font_name.lower()
                for kw in ("katex", "cmmi", "cmsy", "cmex", "math")
            )
            tol = self.line_y_tolerance * (
                2.4 if (sp.is_superscript or sp.is_subscript or is_katex) else 1.0
            )

            placed = False
            for cluster in reversed(row_clusters[-6:]):
                if cluster[0].bbox.page_number != sp.bbox.page_number:
                    continue
                cluster_y0 = sum(c.bbox.y0 for c in cluster) / len(cluster)
                cluster_mid_y = sum((c.bbox.y0 + c.bbox.y1) / 2.0 for c in cluster) / len(cluster)
                if (
                    abs(sp.bbox.y0 - cluster_y0) <= self.line_y_tolerance
                    or abs(mid_y - cluster_mid_y) <= tol
                ):
                    cluster.append(sp)
                    placed = True
                    break

            if not placed:
                row_clusters.append([sp])

        lines: List[ReconstructedLine] = [
            self._build_line_from_group(cluster) for cluster in row_clusters if cluster
        ]
        return self.cluster_and_order_lines_by_row(lines, y_tolerance=self.line_y_tolerance)

    def cluster_and_order_lines_by_row(
        self,
        lines: List[ReconstructedLine],
        y_tolerance: float = 3.5,
    ) -> List[ReconstructedLine]:
        """
        Cluster reconstructed lines into horizontal rows (`|y0 - row_y0| <= y_tolerance`)
        and sort lines within the same row strictly left-to-right by `bbox.x0`.
        Prevents vertical jitter (e.g. `(B)` at `y=141.0` vs `(A)` at `y=141.3`) from
        placing `(B)` or `Correct Ans` above `(A)`.
        """
        if not lines:
            return []

        by_page_and_y = sorted(
            lines,
            key=lambda ln: (ln.page_number, ln.bbox.y0, ln.bbox.x0),
        )
        rows: List[List[ReconstructedLine]] = []
        for ln in by_page_and_y:
            if (
                rows
                and rows[-1][0].page_number == ln.page_number
                and abs(ln.bbox.y0 - rows[-1][0].bbox.y0) <= y_tolerance
            ):
                rows[-1].append(ln)
            else:
                rows.append([ln])

        ordered: List[ReconstructedLine] = []
        for row in rows:
            row_sorted = sorted(row, key=lambda r: r.bbox.x0)
            ordered.extend(row_sorted)
        return ordered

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

    @staticmethod
    def extract_trailing_balanced_parenthesis_hindi(
        text: str,
    ) -> Optional[Tuple[str, str]]:
        """
        Balanced-parenthesis trailing Hindi extractor for strings formatted as:
        - `Rs. 1080 (1080 रुपये)` -> `("Rs. 1080", "1080 रुपये")`
        - `20 (gram) (20 (ग्राम))` -> `("20 (gram)", "20 (ग्राम)")`
        - `Option text (हिंदी (व्याख्या) पाठ)` -> `("Option text", "हिंदी (व्याख्या) पाठ")`
        Handles nested parentheses cleanly with zero orphan `(` or `)`.
        """
        s = text.strip()
        if not s.endswith(")") or "(" not in s:
            return None

        depth = 0
        open_idx = -1
        for i in range(len(s) - 1, -1, -1):
            ch = s[i]
            if ch == ")":
                depth += 1
            elif ch == "(":
                depth -= 1
                if depth == 0:
                    open_idx = i
                    break

        if open_idx <= 0:
            return None

        inner = s[open_idx + 1 : -1].strip()
        prefix = s[:open_idx].strip()
        if not prefix or not inner:
            return None

        # The trailing balanced parenthesis group must contain Devanagari characters
        # and the prefix must not contain Devanagari (or must be the English lead).
        if DEVANAGARI_CHAR_RE.search(inner) and not DEVANAGARI_CHAR_RE.search(prefix):
            return prefix, inner

        return None

    def split_bilingual_text(
        self, raw_block_text: str, force_english_only: bool = False
    ) -> Tuple[str, Optional[str]]:
        """
        Separate an SSC bilingual text block into (english_text, hindi_text).
        Preserves original wording and never translates content automatically.
        If `force_english_only` is True (e.g., Section 4 English Comprehension),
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

        # Strategy 0: Check if the entire block is `EN text (Hindi translation)` with balanced parentheses
        balanced = self.extract_trailing_balanced_parenthesis_hindi(cleaned)
        if balanced is not None:
            return balanced[0], balanced[1]

        # Strategy 1: Explicit line-by-line bilingual separation
        en_lines: List[str] = []
        hi_lines: List[str] = []

        for raw_line in cleaned.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            # Check balanced parenthetical Hindi on single line first
            line_balanced = self.extract_trailing_balanced_parenthesis_hindi(line)
            if line_balanced is not None:
                en_lines.append(line_balanced[0])
                hi_lines.append(line_balanced[1])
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
        # 1. Check balanced trailing parenthesis first: e.g. "Rs. 1080 (1080 रुपये)" or "20 (gram) (20 (ग्राम))"
        balanced = self.extract_trailing_balanced_parenthesis_hindi(line)
        if balanced is not None:
            return balanced[0], balanced[1]

        # 2. Check common SSC bilingual delimiters (" / ", " | ", " || ")
        for delim in (" || ", " | ", " / "):
            if delim in line:
                segments = [seg.strip() for seg in line.split(delim) if seg.strip()]
                en_segs = [s for s in segments if not DEVANAGARI_CHAR_RE.search(s)]
                hi_segs = [s for s in segments if DEVANAGARI_CHAR_RE.search(s)]
                if en_segs and hi_segs:
                    return " ".join(en_segs), " ".join(hi_segs)

        # 3. Locate transition point where Devanagari script begins, backing up to any
        # enclosing opening parenthesis `(` so `(1080 रुपये)` is never split into `(1080` and `रुपये)`.
        match = DEVANAGARI_CHAR_RE.search(line)
        if match and match.start() > 1:
            idx = match.start()
            # If Devanagari is preceded by `(1080 ` or `( `, back up to the `(`
            paren_pos = line.rfind("(", 0, idx)
            if paren_pos > 0 and not LATIN_CHAR_RE.search(line[paren_pos:idx]):
                en_candidate = line[:paren_pos].strip(" -/|")
                hi_candidate = line[paren_pos:].strip()
                if hi_candidate.startswith("(") and hi_candidate.endswith(")"):
                    hi_candidate = hi_candidate[1:-1].strip()
                if en_candidate:
                    return en_candidate, hi_candidate

            en_candidate = line[:idx].strip(" -/|")
            hi_candidate = line[idx:].strip()
            # Clean trailing unmatched closing paren if we split inside parens
            if en_candidate.endswith("("):
                en_candidate = en_candidate[:-1].strip()
                if hi_candidate.endswith(")"):
                    hi_candidate = hi_candidate[:-1].strip()
            if LATIN_CHAR_RE.search(en_candidate) or any(ch.isdigit() for ch in en_candidate):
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
