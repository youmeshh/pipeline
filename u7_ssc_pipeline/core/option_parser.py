"""
Multi-Line Option Parser & Official Answer Highlight Detector (`core/option_parser.py`)
Addresses the known 01 Oct 2026 Tier-1 Shift 1 regression issue:
"Multi-line option boundaries".

Supports:
- Standard lettered markers: (A), (B), (C), (D) or A., B., C., D.
- Standard numbered markers: (1), (2), (3), (4) or 1., 2., 3., 4.
- Official SSC Digialm answer-sheet markers: "Ans 1.", "2.", "3.", "4." with green tick/highlight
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
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
}

# Matches option start markers at the beginning of a line:
# e.g., "(A) ...", "A) ...", "A. ...", "(1) ...", "1. ...", "Ans 1. ...", "[✓] 2. ..."
SINGLE_OPTION_LINE_RE = re.compile(
    r"^\s*(?:Ans(?:wer)?\s*:?\s*)?(?:(?P<tick>[✓✔☑]|\[correct\]|\*)\s*)?"
    r"(?:\(\s*(?P<m1>[A-Da-d1-4])\s*\)|(?P<m2>[A-Da-d1-4])\s*[\.\)])\s*(?P<body>.*)$"
)

# Matches multiple options placed horizontally on the same line:
# e.g., "(A) 12   (B) 15   (C) 18   (D) 24"
INLINE_MULTI_OPTIONS_RE = re.compile(
    r"(?:(?<=^)|(?<=\s))(?:\(\s*([A-Da-d1-4])\s*\)|([A-Da-d1-4])[\.\)])\s+"
)


class OptionParser:
    """
    Accurately separates question stem lines from option lines (A, B, C, D),
    preserving multi-line option continuations and bilingual text.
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
        from the 4 option blocks (A, B, C, D), handling multi-line option text and
        detecting inline answer-key ticks when present in official SSC response sheets.
        """
        stem_lines: List[ReconstructedLine] = []
        raw_option_groups: Dict[str, List[ReconstructedLine]] = {}
        ticked_options: List[str] = []
        current_opt_id: Optional[str] = None

        for line in lines:
            txt = line.text.strip()
            if not txt:
                continue

            # Check if a single line contains 2 or more inline options (e.g., "(A) 10  (B) 20  (C) 30  (D) 40")
            inline_splits = self._try_split_inline_options_line(line)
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
                mapped_id = OPTION_INDEX_TO_ID.get(marker_raw)
                # Prevent false positive if stem has numbered statements (1., 2.) before option A/1 starts,
                # UNLESS it follows sequential order A->B->C->D.
                if mapped_id and self._is_valid_option_transition(
                    mapped_id, list(raw_option_groups.keys())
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
        for opt_id in ("A", "B", "C", "D"):
            opt_lines = raw_option_groups.get(opt_id, [])
            if not opt_lines:
                continue

            combined_raw = "\n".join(ln.text for ln in opt_lines if ln.text).strip()
            is_multiline = len(opt_lines) > 1
            en_raw, hi_raw = self.text_extractor.split_bilingual_text(
                combined_raw, force_english_only=force_english_only
            )

            math_en = self.math_extractor.normalize_math_to_unicode(en_raw)
            math_hi = (
                self.math_extractor.normalize_math_to_unicode(hi_raw)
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
                    has_math=math_en.has_math,
                    is_multiline=is_multiline,
                )
            )

        evidence: Optional[AnswerEvidence] = None
        if ticked_options:
            evidence = AnswerEvidence(
                question_number=question_number,
                selected_option_ids=ticked_options,
                source_type=AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
                source_reference=f"Page {lines[0].page_number if lines else 1} official response sheet marker",
                confidence=1.0,
                has_conflict=(len(ticked_options) > 1),
                conflict_notes=(
                    "Multiple options marked correct in PDF highlight"
                    if len(ticked_options) > 1
                    else None
                ),
            )

        return stem_lines, extracted_options, evidence

    def _try_split_inline_options_line(
        self, line: ReconstructedLine
    ) -> List[Tuple[str, ReconstructedLine, bool]]:
        """Detect and split a single horizontal line containing multiple options (e.g. (A)... (B)...)."""
        txt = line.text.strip()
        matches = list(INLINE_MULTI_OPTIONS_RE.finditer(txt))
        if len(matches) < 2:
            return []

        results: List[Tuple[str, ReconstructedLine, bool]] = []
        width_per_opt = line.bbox.width / max(1, len(matches))

        for idx, m in enumerate(matches):
            raw_marker = (m.group(1) or m.group(2) or "").upper()
            opt_id = OPTION_INDEX_TO_ID.get(raw_marker)
            if not opt_id:
                return []
            start_pos = m.end()
            end_pos = matches[idx + 1].start() if (idx + 1) < len(matches) else len(txt)
            segment_txt = txt[start_pos:end_pos].strip()
            is_ticked = ("✓" in segment_txt) or ("✔" in segment_txt)
            segment_txt = segment_txt.replace("✓", "").replace("✔", "").strip()

            sub_bbox = BoundingBox(
                page_number=line.page_number,
                x0=line.bbox.x0 + idx * width_per_opt,
                y0=line.bbox.y0,
                x1=line.bbox.x0 + (idx + 1) * width_per_opt,
                y1=line.bbox.y1,
            )
            results.append(
                (
                    opt_id,
                    ReconstructedLine(
                        page_number=line.page_number,
                        text=segment_txt,
                        bbox=sub_bbox,
                    ),
                    is_ticked,
                )
            )
        return results

    @staticmethod
    def _is_valid_option_transition(next_id: str, existing_ids: List[str]) -> bool:
        expected_order = ["A", "B", "C", "D"]
        if not existing_ids:
            return next_id == "A"
        last_id = existing_ids[-1]
        if last_id not in expected_order or next_id not in expected_order:
            return False
        return expected_order.index(next_id) == expected_order.index(last_id) + 1
