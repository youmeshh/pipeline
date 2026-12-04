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
    option continuations, stripping and binding `Correct Ans: A..F`, and preserving
    bilingual text.
    """

    def __init__(
        self,
        text_extractor: Optional[TextExtractor] = None,
        math_extractor: Optional[MathExtractor] = None,
    ) -> None:
        self.text_extractor = text_extractor or TextExtractor()
        self.math_extractor = math_extractor or MathExtractor()

    def split_question_and_options(
        self,
        lines: List[ReconstructedLine],
        question_number: int,
        force_english_only: bool = False,
    ) -> Tuple[List[ReconstructedLine], List[ExtractedOption], Optional[AnswerEvidence]]:
        """
        Given all lines in a question territory block, separate the question stem lines
        from the option blocks (preserving actual source option count, e.g. 2..6 options),
        handling multi-line option text and detecting inline answer-key ticks as well as
        Prepp `Correct Ans: A..F` markers across the entire question block.
        """
        # 1. Cluster horizontal lines by row (`|y0 - y0| <= 3.5pt`) and sort left-to-right by `bbox.x0`
        ordered_lines = self.text_extractor.cluster_and_order_lines_by_row(
            lines, y_tolerance=3.5
        )

        # 2. Scan and strip `Correct Ans: A..F` from every line in the question block
        # so it never leaks into Option D or stem text, regardless of minor y jitter.
        ticked_options: List[str] = []
        correct_ans_page = ordered_lines[0].page_number if ordered_lines else 1
        cleaned_input_lines: List[ReconstructedLine] = []

        for line in ordered_lines:
            raw_txt = line.text
            for m_ans in CORRECT_ANS_RE.finditer(raw_txt):
                raw_ans_token = m_ans.group(1).upper()
                mapped_ans = OPTION_INDEX_TO_ID.get(raw_ans_token)
                if mapped_ans and mapped_ans not in ticked_options:
                    ticked_options.append(mapped_ans)
                    correct_ans_page = line.page_number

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
        current_opt_id: Optional[str] = None

        for line in cleaned_input_lines:
            txt = line.text.strip()
            if not txt:
                continue

            # Check if a single line contains 2 or more inline options (e.g., "(A) 10  (B) 20  (C) 30  (D) 40")
            inline_splits = self._try_split_inline_options_line(
                line, allow_numeric_markers=not has_lettered_options
            )
            if len(inline_splits) >= 2:
                for opt_id, opt_line, is_ticked in inline_splits:
                    raw_option_groups.setdefault(opt_id, []).append(opt_line)
                    if is_ticked and opt_id not in ticked_options:
                        ticked_options.append(opt_id)
                    current_opt_id = opt_id
                continue

            m = SINGLE_OPTION_LINE_RE.match(txt)
            if m:
                marker_raw = (m.group("m1") or m.group("m2") or "").upper()
                if has_lettered_options and marker_raw.isdigit():
                    marker_raw = ""
                mapped_id = OPTION_INDEX_TO_ID.get(marker_raw)
                # Note: For parenthesized `(A)..(F)`, allow transition even if a slight row jitter
                # placed `(B)` before `(A)` on the same row; for bare `1.`/`2.`, require strict order
                is_parenthesized = bool(m.group("m1"))
                if mapped_id and (
                    self._is_valid_option_transition(mapped_id, list(raw_option_groups.keys()))
                    or (is_parenthesized and mapped_id in ("A", "B", "C", "D") and not stem_lines)
                    or (is_parenthesized and mapped_id in ("A", "B", "C", "D") and raw_option_groups)
                ):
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
                    raw_option_groups.setdefault(mapped_id, []).append(cleaned_line)
                    continue

            # If we are already inside an option, this line is a multi-line continuation of `current_opt_id`
            if current_opt_id is not None:
                raw_option_groups[current_opt_id].append(line)
            else:
                stem_lines.append(line)

        extracted_options: List[ExtractedOption] = []
        for opt_id in ALL_ORDERED_OPTION_IDS:
            opt_lines = raw_option_groups.get(opt_id, [])
            if not opt_lines:
                continue

            combined_raw = "\n".join(ln.text for ln in opt_lines if ln.text).strip()
            # Also check if option spans contain KaTeX math that wasn't in combined_raw
            opt_spans = [sp for ln in opt_lines for sp in ln.spans]
            had_opt_katex = any(
                any(kw in sp.font_name.lower() for kw in ("katex", "cmmi", "cmsy", "cmex", "math"))
                for sp in opt_spans
            )

            is_multiline = len(opt_lines) > 1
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

            first_pg = opt_lines[0].page_number
            pg_lines = [ln for ln in opt_lines if ln.page_number == first_pg]
            opt_bbox = BoundingBox(
                page_number=first_pg,
                x0=min(ln.bbox.x0 for ln in pg_lines),
                y0=min(ln.bbox.y0 for ln in pg_lines),
                x1=max(ln.bbox.x1 for ln in pg_lines),
                y1=max(ln.bbox.y1 for ln in pg_lines),
            )

            extracted_options.append(
                ExtractedOption(
                    option_id=opt_id,
                    raw_text_en=en_raw,
                    text_en=math_en.normalized_text,
                    raw_text_hi=hi_raw,
                    text_hi=math_hi.normalized_text if math_hi else None,
                    is_correct=(opt_id in ticked_options),
                    bbox=opt_bbox,
                    has_math=math_en.has_math or had_opt_katex,
                    is_multiline=is_multiline,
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

    def _try_split_inline_options_line(
        self, line: ReconstructedLine, allow_numeric_markers: bool = True
    ) -> List[Tuple[str, ReconstructedLine, bool]]:
        """Detect and split a single horizontal line containing multiple options (e.g. (A)... (B)...)."""
        txt = line.text.strip()
        matches = list(INLINE_MULTI_OPTIONS_RE.finditer(txt))
        if len(matches) < 2:
            return []

        # Verify markers are valid option sequences (e.g. A, B or C, D or A, B, C, D)
        extracted_markers: List[str] = []
        for m in matches:
            raw_marker = (m.group(1) or m.group(2) or "").upper()
            if not allow_numeric_markers and raw_marker.isdigit():
                return []
            opt_id = OPTION_INDEX_TO_ID.get(raw_marker)
            if not opt_id:
                return []
            extracted_markers.append(opt_id)

        # Must start at A or C (for 2x2 grid rows) or be strictly increasing in ALL_ORDERED_OPTION_IDS
        indices = [ALL_ORDERED_OPTION_IDS.index(oid) for oid in extracted_markers]
        if any(indices[i + 1] <= indices[i] for i in range(len(indices) - 1)):
            return []

        results: List[Tuple[str, ReconstructedLine, bool]] = []
        width_per_opt = max(40.0, line.bbox.width / max(1, len(matches)))

        for idx, m in enumerate(matches):
            opt_id = extracted_markers[idx]
            start_pos = m.end()
            end_pos = matches[idx + 1].start() if (idx + 1) < len(matches) else len(txt)
            segment_txt = txt[start_pos:end_pos].strip()
            is_ticked = ("✓" in segment_txt) or ("✔" in segment_txt)
            segment_txt = segment_txt.replace("✓", "").replace("✔", "").strip()

            sub_x0 = line.bbox.x0 + idx * width_per_opt
            sub_x1 = line.bbox.x0 + (idx + 1) * width_per_opt
            sub_spans = [
                sp
                for sp in line.spans
                if sp.bbox.x1 >= sub_x0 - 4.0 and sp.bbox.x0 <= sub_x1 + 4.0
            ]
            sub_bbox = BoundingBox(
                page_number=line.page_number,
                x0=sub_x0,
                y0=line.bbox.y0,
                x1=sub_x1,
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
        return results

    @staticmethod
    def _is_valid_option_transition(next_id: str, existing_ids: List[str]) -> bool:
        expected_order = list(ALL_ORDERED_OPTION_IDS)
        if not existing_ids:
            return next_id == "A"
        last_id = existing_ids[-1]
        if last_id not in expected_order or next_id not in expected_order:
            return False
        return expected_order.index(next_id) == expected_order.index(last_id) + 1
