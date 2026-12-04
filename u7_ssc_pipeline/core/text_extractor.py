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
        self,
        spans: List[RichTextSpan],
        fraction_bars: Optional[List[BoundingBox]] = None,
    ) -> List[ReconstructedLine]:
        """
        Group spans by baseline vertical proximity (`line_y_tolerance`) and sort
        left-to-right (`x0`), merging true superscripts/subscripts onto their parent line
        while enforcing a strict Fraction-Bar Barrier so 3-tier mixed fractions (e.g. Q67
        `11 2/3` or Q64 `14 3/5`) are never crushed into `'1123 days'`.
        """
        if not spans:
            return []

        valid_spans = [
            s for s in spans if s.text.strip() or s.text == " "
        ]
        if not valid_spans:
            return []

        bars = fraction_bars or []
        non_empty_sizes = sorted(
            s.font_size for s in valid_spans if s.text.strip() and s.font_size > 0
        )
        baseline_size = (
            non_empty_sizes[len(non_empty_sizes) // 2] if non_empty_sizes else 10.0
        )

        sorted_by_y = sorted(
            valid_spans,
            key=lambda s: (s.bbox.page_number, s.bbox.y0, s.bbox.x0),
        )

        def _separated_by_or_tied_to_fraction_bar(
            sp_a: RichTextSpan, cluster_spans: List[RichTextSpan]
        ) -> bool:
            if not bars:
                return False
            a_mid_x = (sp_a.bbox.x0 + sp_a.bbox.x1) / 2.0
            a_mid_y = (sp_a.bbox.y0 + sp_a.bbox.y1) / 2.0
            page_bars = [b for b in bars if b.page_number == sp_a.bbox.page_number]
            if not page_bars:
                return False

            # Check if sp_a sits directly above or below a horizontal fraction bar
            a_over_bar: Optional[BoundingBox] = None
            for bar in page_bars:
                if (bar.x0 - 3.0) <= a_mid_x <= (bar.x1 + 3.0):
                    bar_mid_y = (bar.y0 + bar.y1) / 2.0
                    if abs(a_mid_y - bar_mid_y) <= 13.5:
                        a_over_bar = bar
                        break

            for c in cluster_spans:
                c_mid_x = (c.bbox.x0 + c.bbox.x1) / 2.0
                c_mid_y = (c.bbox.y0 + c.bbox.y1) / 2.0
                upper_y = min(a_mid_y, c_mid_y)
                lower_y = max(a_mid_y, c_mid_y)
                for bar in page_bars:
                    bar_mid_y = (bar.y0 + bar.y1) / 2.0
                    x_overlaps = (
                        (bar.x0 - 3.0) <= a_mid_x <= (bar.x1 + 3.0)
                        or (bar.x0 - 3.0) <= c_mid_x <= (bar.x1 + 3.0)
                    )
                    if x_overlaps and (upper_y - 0.5) <= bar_mid_y <= (lower_y + 0.5):
                        if abs(a_mid_y - c_mid_y) >= 1.5:
                            return True
                # Also prevent merging a fraction numerator/denominator into a whole-number baseline row
                if a_over_bar is not None and abs(sp_a.bbox.y0 - c.bbox.y0) > 2.2:
                    return True
                for bar in page_bars:
                    if (bar.x0 - 3.0) <= c_mid_x <= (bar.x1 + 3.0):
                        bar_mid_y = (bar.y0 + bar.y1) / 2.0
                        if abs(c_mid_y - bar_mid_y) <= 13.5 and abs(sp_a.bbox.y0 - c.bbox.y0) > 2.2:
                            return True
            return False

        row_clusters: List[List[RichTextSpan]] = []
        for sp in sorted_by_y:
            mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
            is_true_script = bool(
                sp.is_superscript
                or sp.is_subscript
                or (0 < sp.font_size <= baseline_size * 0.82)
            )

            placed = False
            for cluster in reversed(row_clusters[-8:]):
                if cluster[0].bbox.page_number != sp.bbox.page_number:
                    continue
                if _separated_by_or_tied_to_fraction_bar(sp, cluster):
                    continue

                cluster_y0 = sum(c.bbox.y0 for c in cluster) / len(cluster)
                cluster_mid_y = (
                    sum((c.bbox.y0 + c.bbox.y1) / 2.0 for c in cluster) / len(cluster)
                )

                # Tight baseline match for full-size spans (never use 2.4x blanket KaTeX tolerance!)
                if (
                    abs(sp.bbox.y0 - cluster_y0) <= self.line_y_tolerance
                    or abs(mid_y - cluster_mid_y) <= min(4.2, self.line_y_tolerance * 1.2)
                ):
                    cluster.append(sp)
                    placed = True
                    break

                # Restricted 2.2x vertical attachment ONLY for true superscript/subscript spans
                # horizontally adjacent to an existing span in the cluster
                if is_true_script and abs(mid_y - cluster_mid_y) <= (self.line_y_tolerance * 2.2):
                    has_adjacent_neighbor = any(
                        abs(sp.bbox.x0 - nb.bbox.x1) <= 6.0
                        or (sp.bbox.x0 <= nb.bbox.x1 + 2.0 and sp.bbox.x1 >= nb.bbox.x0 - 2.0)
                        for nb in cluster
                    )
                    if has_adjacent_neighbor:
                        cluster.append(sp)
                        placed = True
                        break

            if not placed:
                row_clusters.append([sp])

        # Second pass: attach any true superscript that sat slightly above its parent baseline span
        # (and was therefore visited before the baseline span in sorted_by_y)
        if len(row_clusters) >= 2:
            merged_clusters: List[List[RichTextSpan]] = []
            skip_indices = set()
            for i, cl in enumerate(row_clusters):
                if i in skip_indices:
                    continue
                if (
                    len(cl) == 1
                    and (
                        cl[0].is_superscript
                        or cl[0].is_subscript
                        or (0 < cl[0].font_size <= baseline_size * 0.82)
                    )
                ):
                    sp_script = cl[0]
                    script_mid_y = (sp_script.bbox.y0 + sp_script.bbox.y1) / 2.0
                    attached = False
                    for j in range(i + 1, min(len(row_clusters), i + 4)):
                        target_cl = row_clusters[j]
                        if target_cl[0].bbox.page_number != sp_script.bbox.page_number:
                            continue
                        if _separated_by_or_tied_to_fraction_bar(sp_script, target_cl):
                            continue
                        t_mid_y = sum((c.bbox.y0 + c.bbox.y1) / 2.0 for c in target_cl) / len(target_cl)
                        if abs(script_mid_y - t_mid_y) <= (self.line_y_tolerance * 2.2):
                            if any(
                                abs(sp_script.bbox.x0 - nb.bbox.x1) <= 6.0
                                or (sp_script.bbox.x0 <= nb.bbox.x1 + 2.0 and sp_script.bbox.x1 >= nb.bbox.x0 - 2.0)
                                for nb in target_cl
                            ):
                                target_cl.append(sp_script)
                                attached = True
                                break
                    if attached:
                        continue
                merged_clusters.append(cl)
            row_clusters = merged_clusters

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
        prev_text: str = ""

        for sp in ordered:
            chunk = sp.text
            if not chunk:
                continue
            needs_space = False
            if prev_x1 is not None and (sp.bbox.x0 - prev_x1) > 2.0:
                needs_space = True
            elif prev_text and chunk:
                # Script boundary between Devanagari word and inline Latin/KaTeX variable
                p_last = prev_text.rstrip()[-1:] if prev_text.rstrip() else ""
                c_first = chunk.lstrip()[:1] if chunk.lstrip() else ""
                if p_last and c_first:
                    if (
                        (DEVANAGARI_CHAR_RE.match(p_last) and LATIN_CHAR_RE.match(c_first))
                        or (LATIN_CHAR_RE.match(p_last) and DEVANAGARI_CHAR_RE.match(c_first))
                    ):
                        # Only insert space if not already separated by space
                        if not prev_text.endswith(" ") and not chunk.startswith(" "):
                            needs_space = True

            if needs_space and parts and not parts[-1].endswith(" ") and not chunk.startswith(" "):
                parts.append(" ")
            parts.append(chunk)
            prev_x1 = max(prev_x1, sp.bbox.x1) if prev_x1 is not None else sp.bbox.x1
            prev_text = chunk

        joined = re.sub(r" {2,}", " ", "".join(parts)).strip()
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
