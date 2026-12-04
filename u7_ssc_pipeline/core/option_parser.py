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
        page_fraction_bars: Optional[List[BoundingBox]] = None,
    ) -> bool:
        """
        Return True if `line` (sitting immediately above an inline option row) is a
        stacked math numerator/whole-number line belonging to the options (e.g. Q64
        `3  4  2  1` / `14  16  13  18`, Q67 `2  2`, Q75 `d²`) rather than a question stem
        denominator (`Q59` `0.05 x ...`, `Q69` `cosec2θ...`, `Q70` `2`) or stem prose.
        """
        txt = line.text.strip()
        if not txt:
            return False
        # Never treat a question stem sentence ending with '?', '।', ':' or containing Devanagari prose as an option numerator
        if "?" in txt or "।" in txt or ":" in txt:
            return False
        if re.search(r"[\u0900-\u097F]", txt):
            return False
        # Reject lines with English prose words (3+ letters not in allowed math tokens)
        words = re.findall(r"[A-Za-z]{3,}", txt)
        allowed_math_tokens = {"sin", "cos", "tan", "cot", "sec", "csc", "cosec", "log", "days", "day", "km", "cm", "hrs"}
        if any(w.lower() not in allowed_math_tokens for w in words):
            return False

        if not col_intervals:
            return False
        min_col_x = min(c[1] for c in col_intervals)
        max_col_x = max(c[2] for c in col_intervals)

        # Direction Guard (Fix 3): Inspect page_fraction_bars on this page
        bars_on_page = [
            b
            for b in (page_fraction_bars or [])
            if b.page_number == line.page_number
        ]
        has_bar_below_at_option_height = False
        if bars_on_page:
            for bar in bars_on_page:
                horiz_intersects = not (
                    bar.x1 < (line.bbox.x0 - 6.0)
                    or bar.x0 > (line.bbox.x1 + 6.0)
                )
                if not horiz_intersects and line.spans:
                    horiz_intersects = any(
                        not (bar.x1 < (sp.bbox.x0 - 4.0) or bar.x0 > (sp.bbox.x1 + 4.0))
                        for sp in line.spans
                        if sp.text.strip()
                    )
                if not horiz_intersects:
                    continue
                bar_mid_y = (bar.y0 + bar.y1) / 2.0
                # If ANY fraction bar sits ABOVE `line` (within 15pt), `line` is a stem denominator!
                if (line.bbox.y0 - 15.0) <= bar_mid_y <= (line.bbox.y0 + 3.0):
                    return False
                # Check if a paired fraction bar sits BELOW `line` at option height
                if (line.bbox.y0 - 1.0) <= bar.y0 <= (line.bbox.y1 + 14.0):
                    has_bar_below_at_option_height = True

        matching_cols = set()
        has_katex_or_digit = False
        if line.spans:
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
            if not (has_katex_or_digit and len(matching_cols) >= 1):
                return False
        else:
            if not (
                line.bbox.x0 >= (min_col_x - 6.0)
                and line.bbox.x1 <= (max_col_x + 6.0)
                and re.match(r"^[\d\s\.\+\-\−\×\÷\(\)\[\]²³⁴√a-zA-Z\u200b]+$", txt)
            ):
                return False
            l_mid_x = (line.bbox.x0 + line.bbox.x1) / 2.0
            for oid, c_left, c_right in col_intervals:
                if c_left <= l_mid_x < c_right:
                    matching_cols.add(oid)

        # When page_fraction_bars are present on the page, require either a paired fraction bar
        # below `line` at option height OR `line` spanning >= 2 option columns (with zero bars above it).
        if bars_on_page:
            return has_bar_below_at_option_height or len(matching_cols) >= 2
        return True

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

    def _stitch_split_correct_ans_lines(
        self, ordered_lines: List[ReconstructedLine]
    ) -> Tuple[List[ReconstructedLine], List[str], Optional[int], Optional[float]]:
        """
        Fix 1.2: Defensive stitcher when `Correct Ans:` without trailing `A..F` sits on one
        ReconstructedLine and its single answer letter `A..F` at `x >= 490` was split onto
        an adjacent line within `<= 6.5pt` vertically (`Q67`, `Q69`).
        """
        bare_ans_re = re.compile(r"\bCorrect\s*Ans(?:wer)?\s*[:\-]?\s*$", re.IGNORECASE)
        trailing_ans_letter_re = re.compile(r"(?:^|\s)([A-Fa-f1-6])\s*$")
        stitched_ticks: List[str] = []
        ans_page: Optional[int] = None
        ans_y1: Optional[float] = None

        working = list(ordered_lines)
        for i, ln in enumerate(working):
            # If this line already has a full `Correct Ans: X`, skip stitching
            if CORRECT_ANS_RE.search(ln.text):
                continue
            if not re.search(r"\bCorrect\s*Ans(?:wer)?\b", ln.text, re.IGNORECASE):
                continue

            # Look for an adjacent line on the same page within <= 6.5pt vertically
            # that has a trailing single letter A..F at x >= 490
            for j, other in enumerate(working):
                if i == j or other.page_number != ln.page_number:
                    continue
                if (
                    abs(other.bbox.y0 - ln.bbox.y0) > 6.5
                    and abs(((other.bbox.y0 + other.bbox.y1) / 2.0) - ((ln.bbox.y0 + ln.bbox.y1) / 2.0)) > 6.5
                ):
                    continue

                found_tok: Optional[str] = None
                new_other_spans = list(other.spans)
                new_other_text = other.text

                if other.spans:
                    rightmost_spans = sorted(other.spans, key=lambda s: s.bbox.x0)
                    last_sp = rightmost_spans[-1]
                    if last_sp.bbox.x0 >= 490.0:
                        m_sp = re.match(r"^\s*([A-Fa-f1-6])\s*$", last_sp.text)
                        if m_sp:
                            found_tok = m_sp.group(1).upper()
                            new_other_spans = [s for s in other.spans if s is not last_sp]
                            new_other_text = re.sub(r"\s*[A-Fa-f1-6]\s*$", "", other.text).strip()
                if found_tok is None and other.bbox.x1 >= 490.0:
                    m_txt = trailing_ans_letter_re.search(other.text)
                    if m_txt and (other.bbox.x0 >= 490.0 or len(other.text.strip()) == 1 or m_txt.start() > 0):
                        found_tok = m_txt.group(1).upper()
                        new_other_text = other.text[: m_txt.start()].strip()
                        if other.spans:
                            new_other_spans = [
                                s
                                for s in other.spans
                                if not (s.bbox.x0 >= 490.0 and re.match(r"^\s*[A-Fa-f1-6]\s*$", s.text))
                            ]

                if found_tok:
                    mapped = OPTION_INDEX_TO_ID.get(found_tok)
                    if mapped and mapped not in stitched_ticks:
                        stitched_ticks.append(mapped)
                        ans_page = ln.page_number
                        ans_y1 = max(ln.bbox.y1, other.bbox.y1) if ans_y1 is None else max(ans_y1, ln.bbox.y1, other.bbox.y1)
                    # Strip bare `Correct Ans:` from ln and update `other` without the trailing letter
                    cleaned_ln_txt = bare_ans_re.sub(" ", ln.text).strip()
                    cleaned_ln_spans = [
                        s for s in ln.spans if not re.search(r"Correct\s*Ans", s.text, re.IGNORECASE)
                    ]
                    working[i] = ReconstructedLine(
                        page_number=ln.page_number,
                        text=cleaned_ln_txt,
                        bbox=ln.bbox,
                        spans=cleaned_ln_spans,
                    )
                    working[j] = ReconstructedLine(
                        page_number=other.page_number,
                        text=new_other_text,
                        bbox=other.bbox,
                        spans=new_other_spans,
                    )
                    break

        return working, stitched_ticks, ans_page, ans_y1

    @staticmethod
    def _filter_inline_marker_matches(
        raw_matches: List[re.Match[str]],
        allow_numeric_markers: bool,
        prefer_parenthesized: bool = False,
    ) -> Tuple[List[re.Match[str]], List[str]]:
        """
        Filter inline option marker matches, suppressing numeric noise `(केवल 2)`,
        algebraic expression parens `(x - 2) (x - 3) (x - 5)`, and bare dot-letters
        (`E.`, `F.`, `G.`) inside parenthesized `(A)-(D)` blood-relation lines.
        """
        has_paren = prefer_parenthesized or any(bool(m.group(1)) for m in raw_matches)
        matches: List[re.Match[str]] = []
        markers: List[str] = []
        for m in raw_matches:
            if has_paren and not m.group(1):
                continue
            tok_text = m.group(0).strip()
            # Never treat closing math paren digits like '2)' in '(x - 2)' as option marker `2)`
            if not m.group(1) and tok_text.endswith(")"):
                prefix = m.string[: m.start()]
                if prefix.count("(") > prefix.count(")"):
                    continue
            raw_marker = (m.group(1) or m.group(2) or "").upper()
            if not allow_numeric_markers and raw_marker.isdigit():
                continue
            opt_id = OPTION_INDEX_TO_ID.get(raw_marker)
            if not opt_id:
                continue
            matches.append(m)
            markers.append(opt_id)

        # Require consistent delimiter style among inline candidates on a single line:
        # e.g. never mix dot-markers (`1.`, `a.`) with bare right-parens (`2)`, `3)`).
        if len(matches) >= 2 and not has_paren:
            styles = [
                ("dot" if m.group(0).strip().endswith(".") else "rparen")
                for m in matches
            ]
            if len(set(styles)) > 1:
                dot_pairs = [(m, oid) for m, oid, st in zip(matches, markers, styles) if st == "dot"]
                rp_pairs = [(m, oid) for m, oid, st in zip(matches, markers, styles) if st == "rparen"]
                chosen = dot_pairs if len(dot_pairs) >= len(rp_pairs) else rp_pairs
                matches = [p[0] for p in chosen]
                markers = [p[1] for p in chosen]

        return matches, markers

    def _precompute_row_band_column_bounds(
        self,
        lines: List[ReconstructedLine],
        allow_numeric_markers: bool,
        prefer_parenthesized: bool = False,
    ) -> List[Tuple[int, float, float, List[Tuple[str, float, float]]]]:
        """
        Fix 2.2: Pre-scan all option markers `(A)..(F)` across `lines` and group markers on the
        same page whose `y0` values sit within `<= 10.0pt` of each other into unified row bands.
        Ensures that when `(C)` sits `3.5–10pt` lower than `(A),(B),(D)` (e.g. `Q75` where `(C)` is
        at `y=394.40` vs `(A),(B),(D)` at `y=387.34`), `(C)`'s `x0` (`265.84`) is included BEFORE
        computing `row_col_intervals`, so `(B)` ends strictly at `263.84` and never steals `(C)`'s math.
        Returns a list of `(page_number, band_y0_min, band_y0_max, col_intervals)`.
        """
        # Collect (page_number, y0, opt_id, marker_x0, line_x1)
        discovered: List[Tuple[int, float, str, float, float]] = []
        for ln in lines:
            txt = ln.text.strip()
            if not txt:
                continue
            raw_matches = list(INLINE_MULTI_OPTIONS_RE.finditer(txt))
            filtered_matches, markers = self._filter_inline_marker_matches(
                raw_matches,
                allow_numeric_markers=allow_numeric_markers,
                prefer_parenthesized=prefer_parenthesized,
            )
            if len(filtered_matches) >= 2:
                idxs = [ALL_ORDERED_OPTION_IDS.index(oid) for oid in markers]
                if all(idxs[i + 1] > idxs[i] for i in range(len(idxs) - 1)):
                    x0s = self._resolve_inline_marker_x0_positions(
                        ln, filtered_matches, markers
                    )
                    for oid, mx0 in zip(markers, x0s):
                        discovered.append(
                            (ln.page_number, ln.bbox.y0, oid, mx0, ln.bbox.x1)
                        )
                continue

            m_s = SINGLE_OPTION_LINE_RE.match(txt)
            if m_s:
                if prefer_parenthesized and not m_s.group("m1"):
                    continue
                raw_m = (m_s.group("m1") or m_s.group("m2") or "").upper()
                if not allow_numeric_markers and raw_m.isdigit():
                    continue
                oid = OPTION_INDEX_TO_ID.get(raw_m)
                if oid:
                    # Find exact x0 of the single marker token
                    m_inline = [
                        m for m in INLINE_MULTI_OPTIONS_RE.finditer(txt)
                        if not (prefer_parenthesized and not m.group(1))
                    ]
                    if m_inline:
                        x0s = self._resolve_inline_marker_x0_positions(ln, [m_inline[0]], [oid])
                        mx0 = x0s[0]
                    else:
                        mx0 = ln.bbox.x0
                    discovered.append((ln.page_number, ln.bbox.y0, oid, mx0, ln.bbox.x1))

        if len(discovered) < 2:
            return []

        # Group by page and vertical band (y_diff <= 10.0pt from band min_y0)
        discovered.sort(key=lambda item: (item[0], item[1], item[3]))
        bands: List[List[Tuple[int, float, str, float, float]]] = []
        for item in discovered:
            pg, y0, oid, mx0, lx1 = item
            if (
                bands
                and bands[-1][0][0] == pg
                and abs(y0 - bands[-1][0][1]) <= 10.0
                and oid not in {b[2] for b in bands[-1]}
            ):
                bands[-1].append(item)
            else:
                bands.append([item])

        band_results: List[Tuple[int, float, float, List[Tuple[str, float, float]]]] = []
        for band in bands:
            if len(band) < 2:
                continue
            pg = band[0][0]
            min_y0 = min(b[1] for b in band)
            max_y0 = max(b[1] for b in band)
            max_lx1 = max(b[4] for b in band)
            # Sort strictly left-to-right by marker_x0
            band_sorted = sorted(band, key=lambda b: b[3])
            intervals: List[Tuple[str, float, float]] = []
            for idx, (_, _, oid, mx0, _) in enumerate(band_sorted):
                c_left = max(0.0, mx0 - 4.0)
                if (idx + 1) < len(band_sorted):
                    c_right = max(c_left + 14.0, band_sorted[idx + 1][3] - 2.0)
                else:
                    c_right = min(508.0, max(max_lx1 + 25.0, mx0 + 120.0))
                intervals.append((oid, c_left, c_right))
            band_results.append((pg, min_y0, max_y0, intervals))
        return band_results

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
        fb_list = page_fraction_bars or []
        rad_list = page_radical_boxes or []

        # 1. Cluster horizontal lines by row (`|y0 - y0| <= 3.5pt`) and sort left-to-right by `bbox.x0`
        ordered_lines = self.text_extractor.cluster_and_order_lines_by_row(
            lines, y_tolerance=3.5
        )

        # 1b. Fix 1.2: Defensive stitcher for split `Correct Ans:` and trailing answer letter `A..F` at x >= 490
        ordered_lines, stitched_ticks, stitched_page, stitched_y1 = (
            self._stitch_split_correct_ans_lines(ordered_lines)
        )

        # 2. Scan and strip `Correct Ans: A..F` from every line in the question block
        # so it never leaks into Option D or stem text, regardless of minor y jitter.
        ticked_options: List[str] = list(stitched_ticks)
        correct_ans_page = (
            stitched_page
            if stitched_page is not None
            else (ordered_lines[0].page_number if ordered_lines else 1)
        )
        correct_ans_y1: Optional[float] = stitched_y1
        cleaned_input_lines: List[ReconstructedLine] = []
        bare_ans_strip_re = re.compile(r"\bCorrect\s*Ans(?:wer)?\s*[:\-]?\s*$", re.IGNORECASE)
        tcs_ans_marker_re = re.compile(r"^\s*Ans\s*$", re.IGNORECASE)
        tcs_ans_inline_re = re.compile(r"^\s*Ans\s+(?=(?:\(\s*[A-Fa-f1-6]\s*\)|[A-Fa-f1-6][\.\)]|[✓✔]))", re.IGNORECASE)
        has_tcs_ans_delimiter = any(
            tcs_ans_marker_re.match(ln.text.strip()) or tcs_ans_inline_re.match(ln.text.strip())
            for ln in ordered_lines
        )

        for line in ordered_lines:
            raw_txt = line.text
            if tcs_ans_marker_re.match(raw_txt.strip()):
                # Preserve TCS delimiter marker temporarily so stem vs options boundary is known
                cleaned_input_lines.append(
                    ReconstructedLine(
                        page_number=line.page_number,
                        text="__TCS_ANS_DELIMITER__",
                        bbox=line.bbox,
                        spans=[],
                    )
                )
                continue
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
            stripped_txt = bare_ans_strip_re.sub(" ", stripped_txt).strip()
            if tcs_ans_inline_re.match(stripped_txt):
                cleaned_input_lines.append(
                    ReconstructedLine(
                        page_number=line.page_number,
                        text="__TCS_ANS_DELIMITER__",
                        bbox=line.bbox,
                        spans=[],
                    )
                )
                stripped_txt = tcs_ans_inline_re.sub("", stripped_txt).strip()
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

        # Detect whether this question block uses lettered options (A..F) and/or parenthesized style `(A)-(D)`.
        # Notice: in Official TCS papers with `Ans` delimiter, only inspect lines AFTER `__TCS_ANS_DELIMITER__`
        # so numbered stem statements (`1. Warriors ... 6. Wardenship`) before `Ans` are never mistaken for options!
        ans_delim_positions = [
            i for i, ln in enumerate(cleaned_input_lines) if ln.text == "__TCS_ANS_DELIMITER__"
        ]
        first_ans_delim_idx = ans_delim_positions[0] if ans_delim_positions else -1
        option_scan_lines = (
            cleaned_input_lines[first_ans_delim_idx + 1 :]
            if first_ans_delim_idx >= 0
            else cleaned_input_lines
        )

        lettered_hits = set()
        dot_letter_hits = set()
        paren_letter_hits = set()
        for ln in option_scan_lines:
            t = ln.text.strip()
            m_s = SINGLE_OPTION_LINE_RE.match(t)
            if m_s:
                tok = (m_s.group("m1") or m_s.group("m2") or "").upper()
                if tok in ("1", "2", "3", "4", "5", "6") and not m_s.group("m1"):
                    # Do NOT scan `(C), (B), (A)` inside the body of an explicit `1. ...` option,
                    # without suppressing genuine `(A)-(D)` options elsewhere in the block!
                    continue
                if tok in ("A", "B", "C", "D", "E", "F"):
                    lettered_hits.add(tok)
                    if m_s.group("m1"):
                        paren_letter_hits.add(tok)
                    else:
                        dot_letter_hits.add(tok)
                        if any(t.lower().startswith(f"{ch}.") for ch in "abcdef"):
                            # Explicit `a. ...` line: do not inspect inline `(a)`/`(b)` tokens in its body!
                            continue
            for m_in in INLINE_MULTI_OPTIONS_RE.finditer(t):
                tok = (m_in.group(1) or m_in.group(2) or "").upper()
                if tok in ("A", "B", "C", "D", "E", "F"):
                    lettered_hits.add(tok)
                    if m_in.group(1):
                        paren_letter_hits.add(tok)
        has_lettered_options = len(lettered_hits) >= 2
        # Never let `(a)-(c)` inside a match-the-following stem override explicit `a. .. d.` lines
        has_dot_letter_options = len(dot_letter_hits) >= 4 and "D" in dot_letter_hits
        has_parenthesized_options = (
            len(paren_letter_hits) >= 2
            and not has_dot_letter_options
            and len(dot_letter_hits) < 3
        )

        # Fix 2.2: Pre-compute unified 10pt row-band column intervals across all option markers
        row_bands = self._precompute_row_band_column_bounds(
            option_scan_lines,
            allow_numeric_markers=not has_lettered_options,
            prefer_parenthesized=has_parenthesized_options,
        )

        def _lookup_band_intervals(
            pg: int, y0: float
        ) -> Optional[List[Tuple[str, float, float]]]:
            for b_pg, b_y0_min, b_y0_max, b_intervals in row_bands:
                if b_pg == pg and (b_y0_min - 2.0) <= y0 <= (b_y0_max + 2.0):
                    return b_intervals
            return None

        stem_lines: List[ReconstructedLine] = []
        raw_option_groups: Dict[str, List[ReconstructedLine]] = {}
        opt_col_bounds: Dict[str, Tuple[float, float]] = {}
        current_opt_id: Optional[str] = None
        active_inline_columns: List[Tuple[str, float, float]] = []
        active_inline_page: Optional[int] = None
        active_inline_row_y0: Optional[float] = None
        active_inline_row_y1: Optional[float] = None

        passed_tcs_ans_delimiter = not has_tcs_ans_delimiter
        for line in cleaned_input_lines:
            txt = line.text.strip()
            if not txt:
                continue
            if txt == "__TCS_ANS_DELIMITER__":
                passed_tcs_ans_delimiter = True
                continue
            if has_tcs_ans_delimiter and not passed_tcs_ans_delimiter:
                stem_lines.append(line)
                continue

            band_override = _lookup_band_intervals(line.page_number, line.bbox.y0)

            # Check if a single line contains 2 or more inline options (e.g., "(A) 10  (B) 20  (C) 30  (D) 40")
            inline_splits, row_col_intervals = self._try_split_inline_options_line_with_columns(
                line,
                allow_numeric_markers=not has_lettered_options,
                override_col_intervals=band_override,
                prefer_parenthesized=has_parenthesized_options,
            )
            if len(inline_splits) >= 2:
                if band_override:
                    row_col_intervals = band_override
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
                                tail_cand,
                                row_col_intervals,
                                page_fraction_bars=fb_list,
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

                # Also if line had spans belonging to a jittered marker column (e.g. Q75 (C) spans on the (A)(B)(D) line),
                # route those spans to that column
                present_oids = {oid for oid, _, _ in inline_splits}
                for opt_id, opt_line, is_ticked in inline_splits:
                    raw_option_groups.setdefault(opt_id, []).append(opt_line)
                    if is_ticked and opt_id not in ticked_options:
                        ticked_options.append(opt_id)
                    current_opt_id = opt_id

                if band_override and line.spans:
                    for b_oid, b_left, b_right in band_override:
                        if b_oid in present_oids:
                            continue
                        extra_col_spans = [
                            sp
                            for sp in line.spans
                            if sp.text.strip()
                            and b_left <= ((sp.bbox.x0 + sp.bbox.x1) / 2.0) < b_right
                        ]
                        if extra_col_spans:
                            raw_option_groups.setdefault(b_oid, []).append(
                                self.text_extractor._build_line_from_group(extra_col_spans)
                            )

                active_inline_columns = row_col_intervals
                active_inline_page = line.page_number
                active_inline_row_y0 = (
                    min(active_inline_row_y0, line.bbox.y0)
                    if active_inline_row_y0 is not None
                    else line.bbox.y0
                )
                active_inline_row_y1 = (
                    max(active_inline_row_y1, line.bbox.y1)
                    if active_inline_row_y1 is not None
                    else line.bbox.y1
                )
                continue

            m = SINGLE_OPTION_LINE_RE.match(txt)
            if (
                m
                and not (has_parenthesized_options and not m.group("m1"))
                and not (has_dot_letter_options and bool(m.group("m1")))
            ):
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
                    current_opt_id = mapped_id
                    body_text = m.group("body").strip()
                    has_green_span = any(
                        sp.color_rgb is not None
                        and (sp.color_rgb[1] - max(sp.color_rgb[0], sp.color_rgb[2])) >= 40
                        for sp in line.spans
                        if sp.text.strip()
                    )
                    has_tick = (
                        bool(m.group("tick"))
                        or ("✓" in body_text)
                        or ("✔" in body_text)
                        or has_green_span
                    )
                    body_text = body_text.replace("✓", "").replace("✔", "").strip()

                    if has_tick and mapped_id not in ticked_options:
                        ticked_options.append(mapped_id)
                        correct_ans_page = line.page_number

                    if band_override:
                        for b_oid, b_left, b_right in band_override:
                            opt_col_bounds[b_oid] = (b_left, b_right)

                    # Filter spans to this option's column if part of a multi-column band (e.g. Q75 (C) at y=394.40)
                    own_bounds = opt_col_bounds.get(mapped_id)
                    if own_bounds and line.spans:
                        c_left, c_right = own_bounds
                        own_spans = [
                            sp
                            for sp in line.spans
                            if sp.text.strip()
                            and c_left <= ((sp.bbox.x0 + sp.bbox.x1) / 2.0) < c_right
                        ]
                        own_spans = self._strip_leading_option_marker_spans(own_spans, mapped_id)
                        # Route any spans on this line that fall in OTHER columns of the band to their owning options
                        if band_override:
                            for b_oid, b_left, b_right in band_override:
                                if b_oid == mapped_id:
                                    continue
                                other_sp = [
                                    sp
                                    for sp in line.spans
                                    if sp.text.strip()
                                    and b_left <= ((sp.bbox.x0 + sp.bbox.x1) / 2.0) < b_right
                                ]
                                if other_sp:
                                    raw_option_groups.setdefault(b_oid, []).append(
                                        self.text_extractor._build_line_from_group(other_sp)
                                    )
                        cleaned_line = ReconstructedLine(
                            page_number=line.page_number,
                            text=body_text,
                            bbox=BoundingBox(
                                line.page_number,
                                max(c_left, line.bbox.x0),
                                line.bbox.y0,
                                min(c_right, max(line.bbox.x0 + 18.0, line.bbox.x1)),
                                line.bbox.y1,
                            ),
                            spans=own_spans,
                        )
                    else:
                        cleaned_line = ReconstructedLine(
                            page_number=line.page_number,
                            text=body_text,
                            bbox=line.bbox,
                            spans=self._strip_leading_option_marker_spans(line.spans, mapped_id),
                        )

                    # Check if a stacked numerator for this single option was just placed at the tail of stem_lines
                    if mapped_id == "A" and not raw_option_groups and len(stem_lines) >= 2:
                        single_col = (
                            band_override
                            if band_override
                            else [(mapped_id, max(0.0, line.bbox.x0 - 4.0), max(line.bbox.x1 + 60.0, line.bbox.x0 + 120.0))]
                        )
                        pre_single: List[ReconstructedLine] = []
                        while len(stem_lines) >= 2:
                            tc = stem_lines[-1]
                            if (
                                tc.page_number == line.page_number
                                and 0.0 <= (line.bbox.y0 - tc.bbox.y0) <= 15.0
                                and self._is_pre_option_stacked_math_line(
                                    tc, single_col, page_fraction_bars=fb_list
                                )
                            ):
                                pre_single.append(stem_lines.pop())
                            else:
                                break
                        for pl in reversed(pre_single):
                            for s_oid, s_ln in self._slice_line_spans_by_columns(pl, single_col):
                                raw_option_groups.setdefault(s_oid, []).append(s_ln)

                    raw_option_groups.setdefault(mapped_id, []).append(cleaned_line)
                    # Keep active_inline_columns alive if this single option belongs to a multi-column band (e.g. Q75 (C))
                    if band_override:
                        active_inline_columns = band_override
                        active_inline_page = line.page_number
                        active_inline_row_y0 = (
                            min(active_inline_row_y0, line.bbox.y0)
                            if active_inline_row_y0 is not None
                            else line.bbox.y0
                        )
                        active_inline_row_y1 = (
                            max(active_inline_row_y1, line.bbox.y1)
                            if active_inline_row_y1 is not None
                            else line.bbox.y1
                        )
                    else:
                        active_inline_columns = []
                    continue

            # If we are inside an inline multi-column option row band, slice post-marker
            # denominator / continuation lines strictly across active_inline_columns.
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
                    current_opt_id = None
                    active_inline_columns = []
                    continue

            # If we are already inside an option, check that we haven't passed Correct Ans + denominator band
            if current_opt_id is not None:
                prev_opt_lines = raw_option_groups.get(current_opt_id) or []
                is_direct_wrapped_continuation = bool(
                    not active_inline_columns
                    and prev_opt_lines
                    and prev_opt_lines[-1].page_number == line.page_number
                    and -2.0 <= (line.bbox.y0 - prev_opt_lines[-1].bbox.y1) <= 18.0
                    and (
                        prev_opt_lines[0].bbox.y0 >= (correct_ans_y1 - 6.0)
                        if correct_ans_y1 is not None
                        else False
                    )
                )
                if (
                    correct_ans_y1 is not None
                    and line.page_number == correct_ans_page
                    and line.bbox.y0 > (correct_ans_y1 + 8.0)
                    and len(raw_option_groups) >= 4
                    and not is_direct_wrapped_continuation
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
            sorted_oids = sorted(first_lines.keys(), key=lambda k: (round(first_lines[k].bbox.y0 / 10.0), first_lines[k].bbox.x0))
            # Group by horizontal row (`|y0 - y0| <= 10.0pt`)
            row_groups: List[List[str]] = []
            for oid in sorted_oids:
                ln0 = first_lines[oid]
                if row_groups and abs(ln0.bbox.y0 - first_lines[row_groups[-1][0]].bbox.y0) <= 10.0:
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
        if opt_col_bounds and len(raw_option_groups) >= 2:
            all_col_intervals = [
                (oid, bounds[0], bounds[1])
                for oid, bounds in sorted(opt_col_bounds.items(), key=lambda kv: kv[1][0])
            ]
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

            # Check if any trailing stem line within 15.5pt above the first option row was a pre-option numerator
            first_lines_non_empty = {
                oid: grp[0] for oid, grp in raw_option_groups.items() if grp
            }
            if first_lines_non_empty:
                min_opt_y0 = min(first_lines_non_empty[oid].bbox.y0 for oid in first_lines_non_empty)
                opt_pg = next(iter(first_lines_non_empty.values())).page_number
                pre_lines_recovered: List[ReconstructedLine] = []
                while len(stem_lines) >= 2:
                    tc = stem_lines[-1]
                    if (
                        tc.page_number == opt_pg
                        and 0.0 <= (min_opt_y0 - tc.bbox.y0) <= 15.5
                        and self._is_pre_option_stacked_math_line(
                            tc, all_col_intervals, page_fraction_bars=fb_list
                        )
                    ):
                        pre_lines_recovered.append(stem_lines.pop())
                    else:
                        break
                for pl in reversed(pre_lines_recovered):
                    for s_oid, s_ln in self._slice_line_spans_by_columns(pl, all_col_intervals):
                        raw_option_groups.setdefault(s_oid, []).insert(0, s_ln)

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

            # Step 6C (Fix 5.1): Check intersecting 're' fraction bars and 'c' radical boxes in this option's column
            # Use tight +-4.5pt vertical window around [raw_y0, raw_y1] so neighbor rows/stem underlines never match
            opt_bars = [
                b
                for b in fb_list
                if b.page_number == first_pg
                and (c_left - 2.0) <= ((b.x0 + b.x1) / 2.0) <= (c_right + 2.0)
                and not (b.x1 < (raw_x0 - 6.0) or b.x0 > (c_right + 2.0))
                and (raw_y0 - 4.5) <= ((b.y0 + b.y1) / 2.0) <= (raw_y1 + 4.5)
            ]
            opt_rads = [
                r
                for r in rad_list
                if r.page_number == first_pg
                and (c_left - 2.0) <= r.x0 <= (c_right + 2.0)
                and not (r.x1 < (raw_x0 - 6.0) or r.x0 > (c_right + 2.0))
                and (raw_y0 - 4.5) <= ((r.y0 + r.y1) / 2.0) <= (raw_y1 + 4.5)
            ]

            # Also detect stacked 2D fraction when multiple vertical uncollapsed zero-width tiers exist in the option column
            distinct_y_tiers = len({round(ln.bbox.y0 / 4.0) for ln in pg_lines if ln.text.strip()})
            has_multi_tier_fraction = bool(
                len(opt_bars) > 0
                or (distinct_y_tiers >= 2 and had_zero_width and col_bounds is not None)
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

    @staticmethod
    def _strip_leading_option_marker_spans(
        spans: List[RichTextSpan], opt_id: str
    ) -> List[RichTextSpan]:
        """
        Strip leading option marker spans from `spans`, supporting both combined spans
        (`'(B) 12 days'`) and split Prepp Type3 marker spans (`['(', 'B', ')', '12 days']`).
        """
        if not spans:
            return []
        ordered = sorted(spans, key=lambda s: s.bbox.x0)
        num_alias = {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5", "F": "6"}
        aliases = [opt_id]
        if opt_id.upper() in num_alias:
            aliases.append(num_alias[opt_id.upper()])
        # Check if leading 2 or 3 spans form `(` + `opt_id` + `)` or `opt_id` + `.` / `)`
        non_empty_indices = [i for i, s in enumerate(ordered) if s.text.strip()]
        if len(non_empty_indices) >= 3:
            i0, i1, i2 = non_empty_indices[0], non_empty_indices[1], non_empty_indices[2]
            t0, t1, t2 = ordered[i0].text.strip(), ordered[i1].text.strip(), ordered[i2].text.strip()
            if t0 == "(" and t1.upper() in [a.upper() for a in aliases] and t2 == ")":
                return [s for idx, s in enumerate(ordered) if idx > i2]
        if len(non_empty_indices) >= 2:
            i0, i1 = non_empty_indices[0], non_empty_indices[1]
            t0, t1 = ordered[i0].text.strip(), ordered[i1].text.strip()
            upper_aliases = [a.upper() for a in aliases]
            if (
                (t0 == "(" and any(re.match(rf"^{re.escape(a)}\s*\)$", t1, re.IGNORECASE) for a in aliases))
                or (any(re.match(rf"^\(\s*{re.escape(a)}$", t0, re.IGNORECASE) for a in aliases) and t1 == ")")
                or (t0.upper() in upper_aliases and t1 in (".", ")"))
            ):
                return [s for idx, s in enumerate(ordered) if idx > i1]

        alias_alt = "|".join(re.escape(a) for a in aliases)
        result: List[RichTextSpan] = []
        stripped_first = False
        for sp in ordered:
            if not stripped_first and sp.text.strip():
                cleaned_sp_t = re.sub(
                    rf"^\s*(?:\(\s*(?:{alias_alt})\s*\)|(?:{alias_alt})[\.\)])\s*",
                    "",
                    sp.text,
                    flags=re.IGNORECASE,
                )
                if cleaned_sp_t != sp.text:
                    stripped_first = True
                    if cleaned_sp_t.strip():
                        result.append(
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
                                color_rgb=sp.color_rgb,
                            )
                        )
                    continue
            result.append(sp)
        return result

    def _resolve_inline_marker_x0_positions(
        self,
        line: ReconstructedLine,
        matches: List[re.Match[str]],
        extracted_markers: List[str],
    ) -> List[float]:
        """
        Fix 2.1: Measure exact `col_x0[i]` from `line.spans` by reconstructing the exact
        character-to-span map using `_build_line_from_group` spacing rules.
        Handles Prepp Type3 split option markers `['(', 'B', ')']` cleanly so each match
        resolves directly to the exact `sp.bbox.x0` of `'('` with zero proportional error.
        """
        txt = line.text.strip()
        if not line.spans:
            width_per_opt = max(40.0, line.bbox.width / max(1, len(matches)))
            return [line.bbox.x0 + idx * width_per_opt for idx in range(len(matches))]

        ordered_spans = sorted(line.spans, key=lambda s: s.bbox.x0)
        dev_re = re.compile(r"[\u0900-\u097F]")
        lat_re = re.compile(r"[A-Za-z]")

        # Build character-level provenance list: (char, Optional[RichTextSpan], char_offset_in_span)
        raw_char_map: List[Tuple[str, Optional[RichTextSpan], int]] = []
        prev_x1: Optional[float] = None
        prev_text: str = ""

        for sp in ordered_spans:
            chunk = sp.text
            if not chunk:
                continue
            needs_space = False
            if prev_x1 is not None and (sp.bbox.x0 - prev_x1) > 2.0:
                needs_space = True
            elif prev_text and chunk:
                p_last = prev_text.rstrip()[-1:] if prev_text.rstrip() else ""
                c_first = chunk.lstrip()[:1] if chunk.lstrip() else ""
                if p_last and c_first:
                    if (
                        (dev_re.match(p_last) and lat_re.match(c_first))
                        or (lat_re.match(p_last) and dev_re.match(c_first))
                        or self.text_extractor.needs_script_or_blank_boundary_space(p_last, c_first)
                    ):
                        if not prev_text.endswith(" ") and not chunk.startswith(" "):
                            needs_space = True

            if (
                needs_space
                and raw_char_map
                and raw_char_map[-1][0] != " "
                and not chunk.startswith(" ")
            ):
                raw_char_map.append((" ", None, 0))

            for k, ch in enumerate(chunk):
                raw_char_map.append((ch, sp, k))
            prev_x1 = max(prev_x1, sp.bbox.x1) if prev_x1 is not None else sp.bbox.x1
            prev_text = chunk

        # Collapse multiple spaces and strip leading/trailing spaces identically to _build_line_from_group
        collapsed_map: List[Tuple[str, Optional[RichTextSpan], int]] = []
        for entry in raw_char_map:
            if entry[0] == " " and collapsed_map and collapsed_map[-1][0] == " ":
                continue
            collapsed_map.append(entry)
        while collapsed_map and collapsed_map[0][0].isspace():
            collapsed_map.pop(0)
        while collapsed_map and collapsed_map[-1][0].isspace():
            collapsed_map.pop()

        rebuilt_str = "".join(c[0] for c in collapsed_map)

        col_x0_list: List[float] = []
        search_cursor = 0

        for m, opt_id in zip(matches, extracted_markers):
            token_str = m.group(0).strip()
            # Determine exact start index of token_str in rebuilt_str
            m_start = m.start()
            while m_start < len(txt) and txt[m_start].isspace():
                m_start += 1

            target_idx: int = -1
            if (
                0 <= m_start < len(rebuilt_str)
                and rebuilt_str[m_start : m_start + len(token_str)].lower() == token_str.lower()
            ):
                target_idx = m_start
            else:
                pos = rebuilt_str.lower().find(token_str.lower(), search_cursor)
                if pos != -1:
                    target_idx = pos

            found_x0: Optional[float] = None
            if 0 <= target_idx < len(collapsed_map):
                # Advance to first non-space character in the matched marker (e.g. '(' in '(B)')
                while (
                    target_idx < len(collapsed_map)
                    and collapsed_map[target_idx][0].isspace()
                ):
                    target_idx += 1
                if target_idx < len(collapsed_map):
                    _, hit_sp, char_k = collapsed_map[target_idx]
                    if hit_sp is not None:
                        if char_k <= 1 or len(hit_sp.text.strip()) <= 2:
                            found_x0 = hit_sp.bbox.x0
                        else:
                            found_x0 = (
                                hit_sp.bbox.x0
                                + (char_k / max(1, len(hit_sp.text))) * hit_sp.bbox.width
                            )
                    search_cursor = target_idx + len(token_str)

            if found_x0 is None:
                prop = m.start() / max(1, len(txt))
                found_x0 = line.bbox.x0 + prop * line.bbox.width
            if col_x0_list and found_x0 <= col_x0_list[-1]:
                found_x0 = col_x0_list[-1] + 25.0
            col_x0_list.append(found_x0)

        return col_x0_list

    def _try_split_inline_options_line_with_columns(
        self,
        line: ReconstructedLine,
        allow_numeric_markers: bool = True,
        override_col_intervals: Optional[List[Tuple[str, float, float]]] = None,
        prefer_parenthesized: bool = False,
    ) -> Tuple[List[Tuple[str, ReconstructedLine, bool]], List[Tuple[str, float, float]]]:
        """
        Detect and split a single horizontal line containing multiple options (e.g. `(A)... (B)...`),
        returning both the split option lines and exact marker-`x0` column intervals
        `[(opt_id, col_left, col_right), ...]`.
        When `override_col_intervals` is provided from the 10pt row-band pre-scanner (e.g. `Q75` where `(C)`
        sits `7pt` lower on the next line), uses the unified 4-column bounds so `(B)` ends strictly at `(C)`'s `x0`.
        """
        txt = line.text.strip()
        raw_matches = list(INLINE_MULTI_OPTIONS_RE.finditer(txt))
        if len(raw_matches) < 2:
            return [], []

        matches, extracted_markers = self._filter_inline_marker_matches(
            raw_matches,
            allow_numeric_markers=allow_numeric_markers,
            prefer_parenthesized=prefer_parenthesized,
        )

        if len(matches) < 2:
            return [], []

        indices = [ALL_ORDERED_OPTION_IDS.index(oid) for oid in extracted_markers]
        if any(indices[i + 1] <= indices[i] for i in range(len(indices) - 1)):
            return [], []

        col_x0_list = self._resolve_inline_marker_x0_positions(
            line, matches, extracted_markers
        )
        override_map: Dict[str, Tuple[float, float]] = (
            {oid: (cl, cr) for oid, cl, cr in override_col_intervals}
            if override_col_intervals
            else {}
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
            if opt_id in override_map:
                col_left, col_right = override_map[opt_id]
            else:
                col_left = max(0.0, c_x0 - 4.0)
                if (idx + 1) < len(col_x0_list):
                    col_right = col_x0_list[idx + 1] - 2.0
                else:
                    col_right = min(508.0, max(line.bbox.x1 + 25.0, c_x0 + 120.0))
            col_intervals.append((opt_id, col_left, col_right))

            col_raw_spans = [
                sp
                for sp in line.spans
                if sp.text.strip()
                and col_left <= ((sp.bbox.x0 + sp.bbox.x1) / 2.0) < col_right
            ]
            sub_spans = self._strip_leading_option_marker_spans(col_raw_spans, opt_id)
            if sub_spans and override_map:
                rebuilt_seg = self.text_extractor._build_line_from_group(sub_spans).text
                rebuilt_seg = rebuilt_seg.replace("✓", "").replace("✔", "").strip()
                if rebuilt_seg:
                    segment_txt = rebuilt_seg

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
        if override_col_intervals:
            col_intervals = list(override_col_intervals)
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

