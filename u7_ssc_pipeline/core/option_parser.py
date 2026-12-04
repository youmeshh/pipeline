"""
Multi-Line Option Parser & Official Answer Highlight Detector (`core/option_parser.py`)
Addresses the known 01 Oct 2026 Tier-1 Shift 1 regression issues:
- "Multi-line option boundaries"
- Bug #4: `Correct Ans: A..D` at right column (`x~512`) not extracted & leaking into Option D (`ans=None`)
- Bug #3: Slight vertical jitter on option rows (`|y0 - y0| <= 3.5pt`) causing `(B)` / `Correct Ans` to sort above `(A)`.

Supports:
- Standard lettered markers: (A), (B), (C), (D) or A., B., C., D. (Even when Pure-KaTeX options have empty text after `(A)`)
- Standard numbered markers: (1), (2), (3), (4) or 1., 2., 3., 4.
- Official SSC Digialm answer-sheet markers: "Ans 1.", "2.", "3.", "4." with green tick/highlight
- Prepp right-column answer key markers: `Correct Ans: A` / `Correct Answer : B`
- Multi-line options (statement combinations, long English sentences, two-line bilingual options)
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from core.math_extractor import MathExtractor
from core.text_extractor import ReconstructedLine, TextExtractor
from models.extracted_question import (
    AnswerEvidence,
    AnswerSourceType,
    BoundingBox,
    ExtractedOption,
    RichTextSpan,
)

OPTION_INDEX_TO_ID: Dict[str, str] = {
    "1": "A",
    "2": "B",
    "3": "C",
    "4": "D",
    "5": "E",
    "6": "F",
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
    "E": "E",
    "F": "F",
}

ALL_ORDERED_OPTION_IDS: Tuple[str, ...] = ("A", "B", "C", "D", "E", "F")

# Matches `Correct Ans: A` or `Correct Answer : (B)` anywhere in a line or question block
CORRECT_ANS_RE = re.compile(
    r"\bCorrect\s+Ans(?:wer)?\s*[:\-]?\s*\(?\s*([A-Fa-f1-6])\s*\)?(?:\s|$)",
    re.IGNORECASE,
)

# Matches option start markers at the beginning of a line:
# e.g., "(A) ...", "(A)", "A) ...", "A. ...", "(1) ...", "1. ...", "Ans 1. ...", "[✓] 2. ..."
SINGLE_OPTION_LINE_RE = re.compile(
    r"^\s*(?:Ans(?:wer)?\s*:?\s*)?(?:(?P<tick>[✓✔☑]|\[correct\]|\*)\s*)?"
    r"(?:\(\s*(?P<m1>[A-Fa-f1-6])\s*\)|(?P<m2>[A-Fa-f1-6])\s*[\.\)])\s*(?P<body>.*)$"
)

# Matches multiple options placed horizontally on the same line:
# e.g., "(A) 12   (B) 15   (C) 18   (D) 24" or pure-KaTeX "(A)   (B)   (C)   (D)"
INLINE_MULTI_OPTIONS_RE = re.compile(
    r"(?:(?<=^)|(?<=\s))(?:\(\s*([A-Fa-f1-6])\s*\)|([A-Fa-f1-6])[\.\)])(?=\s|$)"
)


class OptionParser:
    """
    Accurately separates question stem lines from option lines (supporting variable
    option counts A..F / 1..6 as present in the source PDF), preserving multi-line
    option continuations, stripping and binding `Correct Ans: A..F`, slicing multi-tier
    2D fraction/radical option columns by exact marker `x0` intervals (`ADR-002`/`ADR-003`),
    and preserving bilingual text.
    """

    def __init__(
        self,
        text_extractor: Optional[TextExtractor] = None,
        math_extractor: Optional[MathExtractor] = None,
    ) -> None:
        self.text_extractor = text_extractor or TextExtractor()
        self.math_extractor = math_extractor or MathExtractor()

    @staticmethod
    def _is_pre_option_stacked_math_line(
        line: ReconstructedLine,
        col_intervals: List[Tuple[str, float, float]],
    ) -> bool:
        """
        Return True if `line` (sitting immediately above an inline option row) is a
        stacked math numerator/whole-number line belonging to the options (e.g. Q64
        `3  4  2  1` / `14  16  13  18`, Q67 `2  2`, Q75 `d²`) rather than question stem prose.
        """
        txt = line.text.strip()
        if not txt:
            return False
        # Never treat a question stem sentence ending with '?', '।', ':' or containing Devanagari prose as an option numerator
        if "?" in txt or "।" in txt or ":" in txt:
            return False
        if re.search(r"[\u0900-\u097F]", txt):
            return False
        # Reject lines with English prose words (4+ letters)
        words = re.findall(r"[A-Za-z]{3,}", txt)
        allowed_math_tokens = {"sin", "cos", "tan", "cot", "sec", "csc", "cosec", "log", "days", "day", "km", "cm", "hrs"}
        if any(w.lower() not in allowed_math_tokens for w in words):
            return False

        if not col_intervals:
            return False
        min_col_x = min(c[1] for c in col_intervals)
        max_col_x = max(c[2] for c in col_intervals)

        if line.spans:
            matching_cols = set()
            has_katex_or_digit = False
            for sp in line.spans:
                st = sp.text.strip()
                if not st:
                    continue
                s_mid_x = (sp.bbox.x0 + sp.bbox.x1) / 2.0
                if s_mid_x < (min_col_x - 6.0) or s_mid_x > (max_col_x + 6.0):
                    return False
                for oid, c_left, c_right in col_intervals:
                    if c_left <= s_mid_x < c_right:
                        matching_cols.add(oid)
                        break
                if (
                    any(kw in sp.font_name.lower() for kw in ("katex", "cmmi", "cmsy", "cmex", "math"))
                    or sp.is_superscript
                    or sp.is_subscript
                    or any(ch.isdigit() for ch in st)
                ):
                    has_katex_or_digit = True
            return has_katex_or_digit and len(matching_cols) >= 1

        return bool(
            line.bbox.x0 >= (min_col_x - 6.0)
            and line.bbox.x1 <= (max_col_x + 6.0)
            and re.match(r"^[\d\s\.\+\-\−\×\÷\(\)\[\]²³⁴√a-zA-Z\u200b]+$", txt)
        )

    def _slice_line_spans_by_columns(
        self,
        line: ReconstructedLine,
        col_intervals: List[Tuple[str, float, float]],
    ) -> List[Tuple[str, ReconstructedLine]]:
        """
        Slice a numerator or denominator tier line (`line`) horizontally across
        `col_intervals` `[(opt_id, col_left, col_right), ...]`.
        """
        if not col_intervals:
            return []

        sliced: List[Tuple[str, ReconstructedLine]] = []
        if line.spans:
            for opt_id, col_left, col_right in col_intervals:
                c_spans = [
                    sp
                    for sp in line.spans
                    if sp.text.strip()
                    and col_left <= ((sp.bbox.x0 + sp.bbox.x1) / 2.0) < col_right
                ]
                if not c_spans:
                    continue
                rebuilt = self.text_extractor._build_line_from_group(c_spans)
                sliced.append((opt_id, rebuilt))
            return sliced

        # Fallback when synthetic line has no individual spans
        l_mid_x = (line.bbox.x0 + line.bbox.x1) / 2.0
        for opt_id, col_left, col_right in col_intervals:
            if col_left <= l_mid_x < col_right:
                sliced.append((opt_id, line))
                break
        return sliced

    def split_question_and_options(
        self,
        lines: List[ReconstructedLine],
        question_number: int,
        force_english_only: bool = False,
        page_fraction_bars: Optional[List[BoundingBox]] = None,
        page_radical_boxes: Optional[List[BoundingBox]] = None,
    ) -> Tuple[List[ReconstructedLine], List[ExtractedOption], Optional[AnswerEvidence]]:
        """
        Given all lines in a question territory block, separate the question stem lines
        from the option blocks (preserving actual source option count, e.g. 2..6 options),
        handling multi-line option text, pre-option stacked numerators (`Q64, Q67, Q75`),
        exact marker-`x0` column interval slicing, 2D vector fraction/radical provenance
        (`ADR-002`), and `Correct Ans: A..F` markers across the entire question block.
        """
        # 1. Cluster horizontal lines by row (`|y0 - y0| <= 3.5pt`) and sort left-to-right by `bbox.x0`
        ordered_lines = self.text_extractor.cluster_and_order_lines_by_row(
            lines, y_tolerance=3.5
        )

        # 2. Scan and strip `Correct Ans: A..F` from every line in the question block
        # so it never leaks into Option D or stem text, regardless of minor y jitter.
        ticked_options: List[str] = []
        correct_ans_page = ordered_lines[0].page_number if ordered_lines else 1
        correct_ans_y1: Optional[float] = None
        cleaned_input_lines: List[ReconstructedLine] = []

        for line in ordered_lines:
            raw_txt = line.text
            had_ans_on_line = False
            for m_ans in CORRECT_ANS_RE.finditer(raw_txt):
                had_ans_on_line = True
                raw_ans_token = m_ans.group(1).upper()
                mapped_ans = OPTION_INDEX_TO_ID.get(raw_ans_token)
                if mapped_ans and mapped_ans not in ticked_options:
                    ticked_options.append(mapped_ans)
                    correct_ans_page = line.page_number

            if had_ans_on_line:
                correct_ans_y1 = (
                    max(correct_ans_y1, line.bbox.y1)
                    if correct_ans_y1 is not None
                    else line.bbox.y1
                )

            stripped_txt = CORRECT_ANS_RE.sub(" ", raw_txt).strip()
            # Filter out spans that belong solely to "Correct Ans: X"
            filtered_spans = [
                sp
                for sp in line.spans
                if not CORRECT_ANS_RE.search(sp.text)
                and not re.match(r"^\s*Correct\s*Ans", sp.text, re.IGNORECASE)
            ]
            if stripped_txt:
                cleaned_input_lines.append(
                    ReconstructedLine(
                        page_number=line.page_number,
                        text=stripped_txt,
                        bbox=line.bbox,
                        spans=filtered_spans if filtered_spans else line.spans,
                    )
                )

        # Detect whether this question block uses lettered options (A..F).
        # When lettered options (e.g. (A), (B), (C), (D)) are present, numbered lines
        # like "1. Statement one", "2. Statement two" are question stem statements, NOT options.
        lettered_hits = set()
        for ln in cleaned_input_lines:
            t = ln.text.strip()
            for m_in in INLINE_MULTI_OPTIONS_RE.finditer(t):
                tok = (m_in.group(1) or m_in.group(2) or "").upper()
                if tok in ("A", "B", "C", "D", "E", "F"):
                    lettered_hits.add(tok)
            m_s = SINGLE_OPTION_LINE_RE.match(t)
            if m_s:
                tok = (m_s.group("m1") or m_s.group("m2") or "").upper()
                if tok in ("A", "B", "C", "D", "E", "F"):
                    lettered_hits.add(tok)
        has_lettered_options = len(lettered_hits) >= 2

        stem_lines: List[ReconstructedLine] = []
        raw_option_groups: Dict[str, List[ReconstructedLine]] = {}
        opt_col_bounds: Dict[str, Tuple[float, float]] = {}
        current_opt_id: Optional[str] = None
        active_inline_columns: List[Tuple[str, float, float]] = []
        active_inline_page: Optional[int] = None
        active_inline_row_y0: Optional[float] = None
        active_inline_row_y1: Optional[float] = None

        for line in cleaned_input_lines:
            txt = line.text.strip()
            if not txt:
                continue

            # Check if a single line contains 2 or more inline options (e.g., "(A) 10  (B) 20  (C) 30  (D) 40")
            inline_splits, row_col_intervals = self._try_split_inline_options_line_with_columns(
                line, allow_numeric_markers=not has_lettered_options
            )
            if len(inline_splits) >= 2:
                for oid, c_left, c_right in row_col_intervals:
                    opt_col_bounds[oid] = (c_left, c_right)

                # Step 6A: Capture stacked pre-option numerators/wholes (e.g. Q64, Q67, Q75)
                # sitting at the end of `stem_lines` within 15.5pt above this inline option row.
                if not raw_option_groups and stem_lines:
                    pre_opt_math_lines: List[ReconstructedLine] = []
                    while len(stem_lines) >= 2:
                        tail_cand = stem_lines[-1]
                        if (
                            tail_cand.page_number == line.page_number
                            and 0.0 <= (line.bbox.y0 - tail_cand.bbox.y0) <= 15.5
                            and self._is_pre_option_stacked_math_line(
                                tail_cand, row_col_intervals
                            )
                        ):
                            pre_opt_math_lines.append(stem_lines.pop())
                        else:
                            break
                    for pre_ln in reversed(pre_opt_math_lines):
                        for s_oid, s_ln in self._slice_line_spans_by_columns(
                            pre_ln, row_col_intervals
                        ):
                            raw_option_groups.setdefault(s_oid, []).append(s_ln)

                for opt_id, opt_line, is_ticked in inline_splits:
                    raw_option_groups.setdefault(opt_id, []).append(opt_line)
                    if is_ticked and opt_id not in ticked_options:
                        ticked_options.append(opt_id)
                    current_opt_id = opt_id

                active_inline_columns = row_col_intervals
                active_inline_page = line.page_number
                active_inline_row_y0 = line.bbox.y0
                active_inline_row_y1 = line.bbox.y1
                continue

            m = SINGLE_OPTION_LINE_RE.match(txt)
            if m:
                marker_raw = (m.group("m1") or m.group("m2") or "").upper()
                if has_lettered_options and marker_raw.isdigit():
                    marker_raw = ""
                mapped_id = OPTION_INDEX_TO_ID.get(marker_raw)
                is_parenthesized = bool(m.group("m1"))
                if mapped_id and (
                    self._is_valid_option_transition(mapped_id, list(raw_option_groups.keys()))
                    or (is_parenthesized and mapped_id in ("A", "B", "C", "D") and not stem_lines)
                    or (is_parenthesized and mapped_id in ("A", "B", "C", "D") and raw_option_groups)
                ):
                    # If this single option marker (e.g. (A) or (B) on a jittered row) sits on the
                    # same vertical band (`|y0 - prev_opt_y0| <= 4.0pt`) as an already collected option,
                    # update `opt_col_bounds` and `active_inline_columns` so stacked numerators/denominators
                    # slice cleanly across columns!
                    current_opt_id = mapped_id
                    body_text = m.group("body").strip()
                    has_tick = bool(m.group("tick")) or ("✓" in body_text) or ("✔" in body_text)
                    body_text = body_text.replace("✓", "").replace("✔", "").strip()

                    if has_tick and mapped_id not in ticked_options:
                        ticked_options.append(mapped_id)

                    cleaned_line = ReconstructedLine(
                        page_number=line.page_number,
                        text=body_text,
                        bbox=line.bbox,
                        spans=line.spans,
                    )

                    # Check if a stacked numerator for this single option was just placed at the tail
                    # of the previous option or stem on the same horizontal column
                    if mapped_id == "A" and not raw_option_groups and len(stem_lines) >= 2:
                        single_col = [(mapped_id, max(0.0, line.bbox.x0 - 4.0), max(line.bbox.x1 + 60.0, line.bbox.x0 + 120.0))]
                        pre_single: List[ReconstructedLine] = []
                        while len(stem_lines) >= 2:
                            tc = stem_lines[-1]
                            if (
                                tc.page_number == line.page_number
                                and 0.0 <= (line.bbox.y0 - tc.bbox.y0) <= 15.0
                                and self._is_pre_option_stacked_math_line(tc, single_col)
                            ):
                                pre_single.append(stem_lines.pop())
                            else:
                                break
                        for pl in reversed(pre_single):
                            raw_option_groups.setdefault(mapped_id, []).append(pl)

                    raw_option_groups.setdefault(mapped_id, []).append(cleaned_line)
                    active_inline_columns = []
                    continue

            # If we are inside an inline multi-column option row band, slice post-marker
            # denominator / continuation lines (within 14pt below the inline option row)
            # strictly across the active column intervals `[col_x0[i] - 4.0, col_x0[i+1] - 2.0)`.
            if (
                active_inline_columns
                and active_inline_page == line.page_number
                and active_inline_row_y0 is not None
                and active_inline_row_y1 is not None
            ):
                if (
                    0.0 <= (line.bbox.y0 - active_inline_row_y0) <= 22.0
                    or -6.0 <= (line.bbox.y0 - active_inline_row_y1) <= 14.5
                ):
                    sliced_cols = self._slice_line_spans_by_columns(
                        line, active_inline_columns
                    )
                    if sliced_cols:
                        for s_oid, s_ln in sliced_cols:
                            raw_option_groups.setdefault(s_oid, []).append(s_ln)
                        active_inline_row_y1 = max(active_inline_row_y1, line.bbox.y1)
                        continue
                elif (
                    correct_ans_y1 is not None
                    and line.page_number == correct_ans_page
                    and line.bbox.y0 > (correct_ans_y1 + 8.0)
                ):
                    # Passed Correct Ans row and denominator band; stop option continuation absorption
                    current_opt_id = None
                    active_inline_columns = []
                    continue

            # If we are already inside an option, check that we haven't passed Correct Ans + denominator band
            if current_opt_id is not None:
                if (
                    correct_ans_y1 is not None
                    and line.page_number == correct_ans_page
                    and line.bbox.y0 > (correct_ans_y1 + 8.0)
                    and len(raw_option_groups) >= 4
                ):
                    continue
                raw_option_groups[current_opt_id].append(line)
            else:
                stem_lines.append(line)

        # If options were collected as individual horizontal row items (e.g. separate lines on the same row),
        # derive column intervals from their left `x0` positions if `opt_col_bounds` wasn't populated yet.
        if len(raw_option_groups) >= 2 and not opt_col_bounds:
            first_lines = {
                oid: grp[0]
                for oid, grp in raw_option_groups.items()
                if grp
            }
            sorted_oids = sorted(first_lines.keys(), key=lambda k: (round(first_lines[k].bbox.y0 / 6.0), first_lines[k].bbox.x0))
            # Group by horizontal row (`|y0 - y0| <= 6.0pt`)
            row_groups: List[List[str]] = []
            for oid in sorted_oids:
                ln0 = first_lines[oid]
                if row_groups and abs(ln0.bbox.y0 - first_lines[row_groups[-1][0]].bbox.y0) <= 6.0:
                    row_groups[-1].append(oid)
                else:
                    row_groups.append([oid])
            for rg in row_groups:
                if len(rg) >= 2:
                    rg_sorted = sorted(rg, key=lambda k: first_lines[k].bbox.x0)
                    for idx, oid in enumerate(rg_sorted):
                        cx0 = first_lines[oid].bbox.x0
                        c_left = max(0.0, cx0 - 4.0)
                        c_right = (
                            (first_lines[rg_sorted[idx + 1]].bbox.x0 - 2.0)
                            if (idx + 1) < len(rg_sorted)
                            else min(508.0, max(first_lines[oid].bbox.x1 + 35.0, cx0 + 120.0))
                        )
                        opt_col_bounds[oid] = (c_left, c_right)

            # Re-attribute any misplaced spans that crossed column boundaries on multi-column rows
            if opt_col_bounds:
                all_col_intervals = [
                    (oid, bounds[0], bounds[1])
                    for oid, bounds in sorted(opt_col_bounds.items(), key=lambda kv: kv[1][0])
                ]
                # Re-slice any extra lines in raw_option_groups[oid][1:] across all_col_intervals
                reattributed_extras: Dict[str, List[ReconstructedLine]] = {
                    oid: [] for oid in raw_option_groups
                }
                for oid, grp in list(raw_option_groups.items()):
                    if len(grp) <= 1:
                        continue
                    head_line = grp[0]
                    extra_lines = grp[1:]
                    raw_option_groups[oid] = [head_line]
                    for ex_ln in extra_lines:
                        sliced_pairs = self._slice_line_spans_by_columns(
                            ex_ln, all_col_intervals
                        )
                        if sliced_pairs:
                            for target_oid, s_ln in sliced_pairs:
                                reattributed_extras.setdefault(target_oid, []).append(s_ln)
                        else:
                            reattributed_extras.setdefault(oid, []).append(ex_ln)
                for target_oid, ex_list in reattributed_extras.items():
                    if ex_list:
                        raw_option_groups.setdefault(target_oid, []).extend(ex_list)

                # Check if any trailing stem line within 15pt above the first option row was a pre-option numerator
                min_opt_y0 = min(first_lines[oid].bbox.y0 for oid in first_lines)
                opt_pg = next(iter(first_lines.values())).page_number
                pre_lines_recovered: List[ReconstructedLine] = []
                while len(stem_lines) >= 2:
                    tc = stem_lines[-1]
                    if (
                        tc.page_number == opt_pg
                        and 0.0 <= (min_opt_y0 - tc.bbox.y0) <= 15.5
                        and self._is_pre_option_stacked_math_line(tc, all_col_intervals)
                    ):
                        pre_lines_recovered.append(stem_lines.pop())
                    else:
                        break
                for pl in reversed(pre_lines_recovered):
                    for s_oid, s_ln in self._slice_line_spans_by_columns(pl, all_col_intervals):
                        raw_option_groups.setdefault(s_oid, []).insert(0, s_ln)

        fb_list = page_fraction_bars or []
        rad_list = page_radical_boxes or []

        extracted_options: List[ExtractedOption] = []
        for opt_id in ALL_ORDERED_OPTION_IDS:
            opt_lines = raw_option_groups.get(opt_id, [])
            if not opt_lines:
                continue

            # Sort option lines top-to-bottom so multi-tier trace is deterministic
            opt_lines_sorted = sorted(opt_lines, key=lambda l: (l.page_number, l.bbox.y0, l.bbox.x0))
            combined_raw = "\n".join(ln.text for ln in opt_lines_sorted if ln.text).strip()
            opt_spans = [sp for ln in opt_lines_sorted for sp in ln.spans]
            had_opt_katex = any(
                any(kw in sp.font_name.lower() for kw in ("katex", "cmmi", "cmsy", "cmex", "math"))
                for sp in opt_spans
            )
            had_zero_width = "\u200b" in combined_raw or any("\u200b" in sp.text for sp in opt_spans)

            is_multiline = len(opt_lines_sorted) > 1
            en_raw, hi_raw = self.text_extractor.split_bilingual_text(
                combined_raw, force_english_only=force_english_only
            )

            math_en = self.math_extractor.normalize_math_to_unicode(
                en_raw, had_detached_katex=had_opt_katex
            )
            math_hi = (
                self.math_extractor.normalize_math_to_unicode(
                    hi_raw, had_detached_katex=had_opt_katex
                )
                if hi_raw is not None
                else None
            )

            first_pg = opt_lines_sorted[0].page_number
            pg_lines = [ln for ln in opt_lines_sorted if ln.page_number == first_pg]
            raw_x0 = min(ln.bbox.x0 for ln in pg_lines)
            raw_y0 = min(ln.bbox.y0 for ln in pg_lines)
            raw_x1 = max(ln.bbox.x1 for ln in pg_lines)
            raw_y1 = max(ln.bbox.y1 for ln in pg_lines)

            col_bounds = opt_col_bounds.get(opt_id)
            if col_bounds is not None:
                c_left, c_right = col_bounds
                raw_x0 = max(c_left, raw_x0)
                raw_x1 = min(c_right, max(raw_x1, raw_x0 + 18.0))
            else:
                c_left = max(0.0, raw_x0 - 4.0)
                c_right = min(508.0, max(raw_x1 + 30.0, raw_x0 + 115.0))

            # Step 6C: Check intersecting 're' fraction bars and 'c' radical boxes in this option's column
            opt_bars = [
                b
                for b in fb_list
                if b.page_number == first_pg
                and (c_left - 2.0) <= ((b.x0 + b.x1) / 2.0) <= (c_right + 2.0)
                and not (b.x1 < (raw_x0 - 6.0) or b.x0 > (c_right + 2.0))
                and (raw_y0 - 11.0) <= ((b.y0 + b.y1) / 2.0) <= (raw_y1 + 11.0)
            ]
            opt_rads = [
                r
                for r in rad_list
                if r.page_number == first_pg
                and (c_left - 2.0) <= r.x0 <= (c_right + 2.0)
                and not (r.x1 < (raw_x0 - 6.0) or r.x0 > (c_right + 2.0))
                and (raw_y0 - 11.0) <= ((r.y0 + r.y1) / 2.0) <= (raw_y1 + 11.0)
            ]

            # Also detect stacked 2D fraction when multiple vertical KaTeX/zero-width tiers exist in the option column
            distinct_y_tiers = len({round(ln.bbox.y0 / 4.0) for ln in pg_lines if ln.text.strip()})
            has_multi_tier_fraction = bool(
                len(opt_bars) > 0
                or (distinct_y_tiers >= 2 and (had_opt_katex or had_zero_width) and col_bounds is not None)
            )
            has_unrendered_vec = bool(
                len(opt_bars) > 0 or len(opt_rads) > 0 or has_multi_tier_fraction
            )

            if opt_bars or opt_rads:
                all_boxes = [BoundingBox(first_pg, raw_x0, raw_y0, raw_x1, raw_y1)] + opt_bars + opt_rads
                raw_x0 = max(c_left, min(b.x0 for b in all_boxes))
                raw_y0 = min(b.y0 for b in all_boxes)
                raw_x1 = min(c_right, max(b.x1 for b in all_boxes))
                raw_y1 = max(b.y1 for b in all_boxes)

            opt_bbox = BoundingBox(
                page_number=first_pg,
                x0=raw_x0,
                y0=raw_y0,
                x1=max(raw_x0 + 10.0, raw_x1),
                y1=max(raw_y0 + 8.0, raw_y1),
            )

            # Lossless 2D Math Option Policy (ADR-002):
            # When an option contains stacked 2D fractions or unrendered vector radicals,
            # clear `text_en` / `text_hi` to "" so flattened garbage ('1123 days', '5 days', 'r : d d2')
            # is never rendered alongside/instead of the 300-DPI PNG crop (`image_url`),
            # while keeping `raw_text_en` populated for traceability.
            if has_unrendered_vec:
                final_en = ""
                final_hi = None if force_english_only else ""
            else:
                final_en = self.math_extractor.strip_zero_width_artifacts(
                    math_en.normalized_text
                )
                final_hi = (
                    self.math_extractor.strip_zero_width_artifacts(
                        math_hi.normalized_text
                    )
                    if math_hi is not None and not force_english_only
                    else None
                )

            extracted_options.append(
                ExtractedOption(
                    option_id=opt_id,
                    raw_text_en=en_raw,
                    text_en=final_en,
                    raw_text_hi=hi_raw,
                    text_hi=final_hi,
                    is_correct=(opt_id in ticked_options),
                    bbox=opt_bbox,
                    has_math=math_en.has_math or had_opt_katex or has_unrendered_vec,
                    is_multiline=is_multiline,
                    has_unrendered_vector_math=has_unrendered_vec,
                    has_stacked_fraction=has_multi_tier_fraction,
                    is_visual_verified=False,
                )
            )

        evidence: Optional[AnswerEvidence] = None
        if ticked_options:
            evidence = AnswerEvidence(
                question_number=question_number,
                selected_option_ids=ticked_options,
                source_type=AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
                source_reference=f"Page {correct_ans_page} official answer key marker ({','.join(ticked_options)})",
                confidence=1.0,
                has_conflict=False,
                conflict_notes=None,
            )

        return stem_lines, extracted_options, evidence

    def _resolve_inline_marker_x0_positions(
        self,
        line: ReconstructedLine,
        matches: List[re.Match[str]],
        extracted_markers: List[str],
    ) -> List[float]:
        """
        Measure exact `col_x0[i]` from the actual span containing each matched `(A)..(F)`
        marker token rather than assuming equal `width / len(matches)` column widths (`ADR-003`).
        """
        txt = line.text.strip()
        if not line.spans:
            width_per_opt = max(40.0, line.bbox.width / max(1, len(matches)))
            return [line.bbox.x0 + idx * width_per_opt for idx in range(len(matches))]

        ordered_spans = sorted(line.spans, key=lambda s: s.bbox.x0)
        used_span_indices = set()
        col_x0_list: List[float] = []

        for idx, (m, opt_id) in enumerate(zip(matches, extracted_markers)):
            token_str = m.group(0).strip()
            raw_tok = (m.group(1) or m.group(2) or opt_id).upper()
            found_x0: Optional[float] = None

            for sp_idx, sp in enumerate(ordered_spans):
                if sp_idx in used_span_indices:
                    continue
                sp_t = sp.text
                if not sp_t.strip():
                    continue
                # Look for exact marker token `(A)`, `A.`, etc. in this span
                pos = sp_t.find(token_str)
                if pos == -1:
                    m_sp = re.search(
                        rf"(?:\(\s*{re.escape(raw_tok)}\s*\)|(?<!\w){re.escape(raw_tok)}[\.\)])",
                        sp_t,
                        re.IGNORECASE,
                    )
                    if m_sp:
                        pos = m_sp.start()
                if pos != -1:
                    if pos <= 1:
                        found_x0 = sp.bbox.x0
                    else:
                        found_x0 = sp.bbox.x0 + (pos / max(1, len(sp_t))) * sp.bbox.width
                    # Only mark span as consumed if it doesn't contain the next option marker too
                    rem_after = sp_t[pos + len(token_str) :]
                    if not INLINE_MULTI_OPTIONS_RE.search(rem_after):
                        used_span_indices.add(sp_idx)
                    break

            if found_x0 is None:
                prop = m.start() / max(1, len(txt))
                found_x0 = line.bbox.x0 + prop * line.bbox.width
            if col_x0_list and found_x0 <= col_x0_list[-1]:
                found_x0 = col_x0_list[-1] + 25.0
            col_x0_list.append(found_x0)

        return col_x0_list

    def _try_split_inline_options_line_with_columns(
        self, line: ReconstructedLine, allow_numeric_markers: bool = True
    ) -> Tuple[List[Tuple[str, ReconstructedLine, bool]], List[Tuple[str, float, float]]]:
        """
        Detect and split a single horizontal line containing multiple options (e.g. `(A)... (B)...`),
        returning both the split option lines and exact marker-`x0` column intervals
        `[(opt_id, col_left, col_right), ...]`.
        """
        txt = line.text.strip()
        matches = list(INLINE_MULTI_OPTIONS_RE.finditer(txt))
        if len(matches) < 2:
            return [], []

        extracted_markers: List[str] = []
        for m in matches:
            raw_marker = (m.group(1) or m.group(2) or "").upper()
            if not allow_numeric_markers and raw_marker.isdigit():
                return [], []
            opt_id = OPTION_INDEX_TO_ID.get(raw_marker)
            if not opt_id:
                return [], []
            extracted_markers.append(opt_id)

        indices = [ALL_ORDERED_OPTION_IDS.index(oid) for oid in extracted_markers]
        if any(indices[i + 1] <= indices[i] for i in range(len(indices) - 1)):
            return [], []

        col_x0_list = self._resolve_inline_marker_x0_positions(
            line, matches, extracted_markers
        )
        results: List[Tuple[str, ReconstructedLine, bool]] = []
        col_intervals: List[Tuple[str, float, float]] = []

        for idx, m in enumerate(matches):
            opt_id = extracted_markers[idx]
            start_pos = m.end()
            end_pos = matches[idx + 1].start() if (idx + 1) < len(matches) else len(txt)
            segment_txt = txt[start_pos:end_pos].strip()
            is_ticked = ("✓" in segment_txt) or ("✔" in segment_txt)
            segment_txt = segment_txt.replace("✓", "").replace("✔", "").strip()

            c_x0 = col_x0_list[idx]
            col_left = max(0.0, c_x0 - 4.0)
            if (idx + 1) < len(col_x0_list):
                col_right = col_x0_list[idx + 1] - 2.0
            else:
                col_right = min(508.0, max(line.bbox.x1 + 25.0, c_x0 + 120.0))
            col_intervals.append((opt_id, col_left, col_right))

            sub_spans: List[RichTextSpan] = []
            for sp in line.spans:
                sp_mid_x = (sp.bbox.x0 + sp.bbox.x1) / 2.0
                if col_left <= sp_mid_x < col_right:
                    # Strip leading option marker (e.g. "(A)") from the marker span
                    cleaned_sp_t = re.sub(
                        rf"^\s*(?:\(\s*{re.escape(opt_id)}\s*\)|{re.escape(opt_id)}[\.\)])\s*",
                        "",
                        sp.text,
                        flags=re.IGNORECASE,
                    )
                    if cleaned_sp_t.strip():
                        sub_spans.append(
                            RichTextSpan(
                                text=cleaned_sp_t,
                                bbox=sp.bbox,
                                font_name=sp.font_name,
                                font_size=sp.font_size,
                                is_bold=sp.is_bold,
                                is_italic=sp.is_italic,
                                is_underlined=sp.is_underlined,
                                is_strikethrough=sp.is_strikethrough,
                                is_superscript=sp.is_superscript,
                                is_subscript=sp.is_subscript,
                            )
                        )

            sub_x0 = c_x0
            sub_x1 = (
                max(c_x0 + 18.0, max(s.bbox.x1 for s in sub_spans))
                if sub_spans
                else min(col_right, c_x0 + 45.0)
            )
            sub_bbox = BoundingBox(
                page_number=line.page_number,
                x0=sub_x0,
                y0=line.bbox.y0,
                x1=min(col_right, sub_x1),
                y1=line.bbox.y1,
            )
            results.append(
                (
                    opt_id,
                    ReconstructedLine(
                        page_number=line.page_number,
                        text=segment_txt,
                        bbox=sub_bbox,
                        spans=sub_spans,
                    ),
                    is_ticked,
                )
            )
        return results, col_intervals

    def _try_split_inline_options_line(
        self, line: ReconstructedLine, allow_numeric_markers: bool = True
    ) -> List[Tuple[str, ReconstructedLine, bool]]:
        """Backward-compatible wrapper returning `[(opt_id, ReconstructedLine, is_ticked), ...]`."""
        splits, _ = self._try_split_inline_options_line_with_columns(
            line, allow_numeric_markers=allow_numeric_markers
        )
        return splits

    @staticmethod
    def _is_valid_option_transition(next_id: str, existing_ids: List[str]) -> bool:
        expected_order = list(ALL_ORDERED_OPTION_IDS)
        if not existing_ids:
            return next_id == "A"
        last_id = existing_ids[-1]
        if last_id not in expected_order or next_id not in expected_order:
            return False
        return expected_order.index(next_id) == expected_order.index(last_id) + 1

