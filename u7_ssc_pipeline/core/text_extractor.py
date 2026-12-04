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
        self.last_collapse_metadata: dict[int, dict] = {}

    @staticmethod
    def needs_script_or_blank_boundary_space(prev_char: str, next_char: str) -> bool:
        """
        Return True if a space must be inserted at the boundary between `prev_char`
        and `next_char` when joining adjacent spans:
        - Devanagari <-> ASCII letter, ASCII digit (0-9), '%', '°', or '√'
        - Alphanumeric/Devanagari <-> fill-in-the-blank underscore '_'
        - Word/operator <-> '√'
        Never inserts space before punctuation (,।?:;).) or inside algebraic terms (64x²).
        """
        if not prev_char or not next_char:
            return False
        if prev_char.isspace() or next_char.isspace():
            return False
        if next_char in (",", ".", "?", "!", ":", ";", ")", "]", "।", "%", "°"):
            return False
        if prev_char in ("(", "["):
            return False

        prev_is_dev = bool(DEVANAGARI_CHAR_RE.match(prev_char))
        next_is_dev = bool(DEVANAGARI_CHAR_RE.match(next_char))
        prev_is_lat = bool(LATIN_CHAR_RE.match(prev_char))
        next_is_lat = bool(LATIN_CHAR_RE.match(next_char))

        if prev_is_dev and (next_is_lat or next_char.isdigit() or next_char == "√"):
            return True
        if (prev_is_lat or prev_char.isdigit() or prev_char in ("%", "°", "²", "³", "⁴")) and next_is_dev:
            return True
        if prev_char == "_" and (next_is_lat or next_char.isdigit() or next_is_dev):
            return True
        if (prev_is_lat or prev_char.isdigit() or prev_is_dev) and next_char == "_":
            return True
        if next_char == "√" and (prev_is_lat or prev_is_dev or prev_char in ("+", "−", "=", ":")):
            return True
        return False

    @staticmethod
    def normalize_bilingual_and_blank_spacing(text: str) -> str:
        """
        Ensure clean whitespace around fill-in-the-blank runs (`_____`) and at
        Devanagari <-> multi-digit/percent boundaries (`वस्तु 1200 रुपये`, `उसे 10% की`)
        without altering punctuation or single-letter corruption test patterns.
        """
        if not text:
            return ""
        out = re.sub(r"([\u0900-\u097F])(\d)", r"\1 \2", text)
        out = re.sub(r"(\d+[%°]?)([\u0900-\u097F])", r"\1 \2", out)
        out = re.sub(r"([A-Za-z0-9\u0900-\u097F])(_{3,})", r"\1 \2", out)
        out = re.sub(r"(_{3,})([A-Za-z0-9\u0900-\u097F])", r"\1 \2", out)
        return out

    def sort_and_group_spans_into_lines(
        self,
        spans: List[RichTextSpan],
        fraction_bars: Optional[List[BoundingBox]] = None,
        radical_boxes: Optional[List[BoundingBox]] = None,
        math_extractor: Optional[object] = None,
    ) -> List[ReconstructedLine]:
        """
        Group spans by baseline vertical proximity (`line_y_tolerance`) and sort
        left-to-right (`x0`), running deterministic 2D math collapse (`collapse_2d_math_spans`)
        before row clustering when `fraction_bars` or `radical_boxes` are present, and
        keeping the Fraction-Bar Barrier active for any unconsumed fraction bar.
        """
        if not spans:
            return []

        valid_spans = [
            s for s in spans if s.text.strip() or s.text == " "
        ]
        if not valid_spans:
            return []

        bars = list(fraction_bars or [])
        rads = list(radical_boxes or [])
        self.last_collapse_metadata = {}

        if bars or rads or math_extractor is not None:
            from core.math_extractor import MathExtractor

            me = math_extractor if isinstance(math_extractor, MathExtractor) else MathExtractor()
            if bars or rads:
                pages = sorted({s.bbox.page_number for s in valid_spans})
                collapsed_all: List[RichTextSpan] = []
                remaining_bars: List[BoundingBox] = []
                for pg in pages:
                    pg_spans = [s for s in valid_spans if s.bbox.page_number == pg]
                    pg_bars = [b for b in bars if b.page_number == pg]
                    pg_rads = [r for r in rads if r.page_number == pg]
                    c_spans, meta = me.collapse_2d_math_spans(
                        page_number=pg,
                        spans=pg_spans,
                        radical_boxes=pg_rads,
                        fraction_bars=pg_bars,
                    )
                    self.last_collapse_metadata[pg] = meta
                    collapsed_all.extend(c_spans)
                    remaining_bars.extend(meta.get("unconsumed_bars", []))
                valid_spans = [
                    s for s in collapsed_all if s.text.strip() or s.text == " "
                ]
                bars = remaining_bars
                if not valid_spans:
                    return []

        non_empty_sizes = sorted(
            s.font_size
            for s in valid_spans
            if s.text.strip() and s.font_size >= 8.5 and not s.is_superscript and not s.is_subscript
        )
        if not non_empty_sizes:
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

        def _overlaps_bar_x(
            sp: RichTextSpan, bar: BoundingBox, margin: float = 8.0
        ) -> bool:
            mid_x = (sp.bbox.x0 + sp.bbox.x1) / 2.0
            return (
                (bar.x0 - margin) <= mid_x <= (bar.x1 + margin)
                or not (
                    sp.bbox.x1 < (bar.x0 - margin)
                    or sp.bbox.x0 > (bar.x1 + margin)
                )
            )

        def _separated_by_or_tied_to_fraction_bar(
            sp_a: RichTextSpan, cluster_spans: List[RichTextSpan]
        ) -> bool:
            if not bars:
                return False
            a_mid_y = (sp_a.bbox.y0 + sp_a.bbox.y1) / 2.0
            page_bars = [b for b in bars if b.page_number == sp_a.bbox.page_number]
            if not page_bars:
                return False

            a_candidate_bars = [
                bar
                for bar in page_bars
                if _overlaps_bar_x(sp_a, bar, margin=8.0)
                and abs(a_mid_y - ((bar.y0 + bar.y1) / 2.0)) <= 13.5
            ]
            if not a_candidate_bars:
                return False

            for c in cluster_spans:
                c_mid_y = (c.bbox.y0 + c.bbox.y1) / 2.0
                upper_y = min(a_mid_y, c_mid_y)
                lower_y = max(a_mid_y, c_mid_y)
                for bar in a_candidate_bars:
                    if not _overlaps_bar_x(c, bar, margin=8.0):
                        continue
                    bar_mid_y = (bar.y0 + bar.y1) / 2.0
                    if abs(c_mid_y - bar_mid_y) > 13.5:
                        continue
                    if (upper_y - 0.5) <= bar_mid_y <= (lower_y + 0.5) and abs(a_mid_y - c_mid_y) >= 1.5:
                        return True
                    if abs(sp_a.bbox.y0 - c.bbox.y0) > 2.2:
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

                if (
                    abs(sp.bbox.y0 - cluster_y0) <= self.line_y_tolerance
                    or abs(mid_y - cluster_mid_y) <= min(4.2, self.line_y_tolerance * 1.2)
                ):
                    cluster.append(sp)
                    placed = True
                    break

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
        from core.math_extractor import SUBSCRIPT_MAP, SUPERSCRIPT_MAP

        ordered = sorted(group, key=lambda s: s.bbox.x0)
        non_script_sizes = [
            s.font_size
            for s in ordered
            if s.text.strip() and s.font_size >= 8.5 and not s.is_superscript and not s.is_subscript
        ]
        ref_size = max(non_script_sizes) if non_script_sizes else 9.5

        parts: List[str] = []
        prev_x1: Optional[float] = None
        prev_text: str = ""
        prev_normal_sp: Optional[RichTextSpan] = None

        for sp in ordered:
            chunk = sp.text
            if not chunk:
                continue

            # Detect spatial superscript / subscript on inline math spans (e.g. 64x² + kxy + 81y²)
            is_spatial_super = False
            is_spatial_sub = False
            if (
                prev_normal_sp is not None
                and chunk.strip()
                and abs(sp.bbox.x0 - prev_normal_sp.bbox.x1) <= 6.0
            ):
                prev_mid_y = (prev_normal_sp.bbox.y0 + prev_normal_sp.bbox.y1) / 2.0
                curr_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
                dy = prev_mid_y - curr_mid_y
                is_smaller = (0 < sp.font_size <= ref_size * 0.82) or (
                    prev_normal_sp.font_size > 0 and 0 < sp.font_size <= prev_normal_sp.font_size * 0.86
                )
                if is_smaller and dy >= 1.2 and re.fullmatch(r"[0-9+\-nxyoO]+", chunk.strip()):
                    is_spatial_super = True
                    sp.is_superscript = True
                elif is_smaller and (-dy) >= 1.4 and re.fullmatch(r"[0-9+\-]+", chunk.strip()):
                    is_spatial_sub = True
                    sp.is_subscript = True

            if sp.is_superscript or is_spatial_super:
                st = chunk.strip()
                if st in ("o", "O", "0") and prev_normal_sp and prev_normal_sp.text.strip()[-1:].isdigit():
                    parts.append("°")
                    prev_text = "°"
                else:
                    tr = st.translate(SUPERSCRIPT_MAP)
                    parts.append(tr)
                    prev_text = tr
                prev_x1 = max(prev_x1, sp.bbox.x1) if prev_x1 is not None else sp.bbox.x1
                continue

            if sp.is_subscript or is_spatial_sub:
                tr = chunk.strip().translate(SUBSCRIPT_MAP)
                parts.append(tr)
                prev_text = tr
                prev_x1 = max(prev_x1, sp.bbox.x1) if prev_x1 is not None else sp.bbox.x1
                continue

            needs_space = False
            if prev_x1 is not None and (sp.bbox.x0 - prev_x1) > 2.0:
                needs_space = True
            elif prev_text and chunk:
                if prev_text.endswith(" ") or chunk.startswith(" "):
                    needs_space = True
                else:
                    p_last = prev_text.rstrip()[-1:] if prev_text.rstrip() else ""
                    c_first = chunk.lstrip()[:1] if chunk.lstrip() else ""
                    if self.needs_script_or_blank_boundary_space(p_last, c_first):
                        needs_space = True

            if needs_space and parts and not parts[-1].endswith(" ") and not chunk.startswith(" "):
                parts.append(" ")
            parts.append(chunk)
            prev_x1 = max(prev_x1, sp.bbox.x1) if prev_x1 is not None else sp.bbox.x1
            prev_text = chunk
            if chunk.strip():
                prev_normal_sp = sp

        joined = self.normalize_bilingual_and_blank_spacing("".join(parts))
        joined = re.sub(r" {2,}", " ", joined).strip()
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
        seen_hindi_block = False
        math_words = {
            "sin",
            "cos",
            "tan",
            "cot",
            "sec",
            "cosec",
            "csc",
            "log",
            "max",
            "min",
            "mod",
        }

        for raw_line in cleaned.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            # Check balanced parenthetical Hindi on single line first
            if not seen_hindi_block:
                line_balanced = self.extract_trailing_balanced_parenthesis_hindi(line)
                if line_balanced is not None:
                    en_lines.append(line_balanced[0])
                    hi_lines.append(line_balanced[1])
                    seen_hindi_block = True
                    continue

            hi_chars = len(DEVANAGARI_CHAR_RE.findall(line))
            has_hi = hi_chars > 0
            has_en = bool(LATIN_CHAR_RE.search(line))
            long_en_words = [
                w
                for w in re.findall(r"[A-Za-z]{4,}", line)
                if w.lower() not in math_words
            ]
            has_long_english_word = len(long_en_words) > 0
            starts_with_hi = bool(DEVANAGARI_CHAR_RE.match(line.lstrip()))

            if has_hi and (
                not has_en
                or (hi_chars >= 3 and not has_long_english_word)
                or (starts_with_hi and not has_long_english_word)
                or (
                    hi_chars >= 6
                    and len(en_lines) > 0
                    and " | " not in line
                    and " || " not in line
                )
            ):
                hi_lines.append(line)
                seen_hindi_block = True
            elif seen_hindi_block and not has_hi:
                norm_line = re.sub(r"\s+", " ", line).strip()
                norm_en_set = {re.sub(r"\s+", " ", el).strip() for el in en_lines}
                hi_expects_body = bool(hi_lines and hi_lines[-1].rstrip().endswith(":"))
                if (
                    norm_line in norm_en_set
                    or hi_expects_body
                    or not has_long_english_word
                ):
                    hi_lines.append(line)
                else:
                    en_lines.append(line)
            elif has_en and not has_hi:
                en_lines.append(line)
            else:
                # Mixed line (e.g., "In ΔABC / ΔABC में" or inline Separator)
                en_part, hi_part = self._split_inline_bilingual_line(line)
                if en_part:
                    en_lines.append(en_part)
                if hi_part:
                    hi_lines.append(hi_part)
                    seen_hindi_block = True

        def _join_lines(parts: List[str]) -> str:
            if not parts:
                return ""
            if len(parts) == 1:
                return parts[0]
            struct_re = re.compile(
                r"^(?:Statements?|Conclusions?|Assumptions?|Original\s+Address|"
                r"कथन|निष्कर्ष|मान्यताएँ|मूल\s+पता|"
                r"[PQRS]\.|[IVX]{1,4}\.|[1-9]\.|[1-9]\))\s*(?::|$|\S)",
                re.IGNORECASE,
            )
            out_buf = [parts[0]]
            for p_ln in parts[1:]:
                prev_ln = out_buf[-1].rstrip()
                if (
                    struct_re.match(p_ln)
                    or prev_ln.endswith(":")
                    or struct_re.match(prev_ln)
                ):
                    out_buf.append("\n" + p_ln)
                else:
                    out_buf.append(" " + p_ln)
            return "".join(out_buf).strip()

        en_text = _join_lines(en_lines)
        hi_text = _join_lines(hi_lines) if hi_lines else None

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
        # Ignore " / " when it sits inside parentheses (e.g. "(cosec² θ + sec² θ) / (cosec² θ − sec² θ)")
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
        if match:
            if match.start() <= 1 or DEVANAGARI_CHAR_RE.match(line.lstrip()):
                return "", line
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
