"""
PDF Layout & Section Boundary Analyzer (`core/layout_analyzer.py`)
Identifies section headers, shared passage blocks, question territories,
and multi-column reading order without assuming fixed 25-question sections.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from core.text_extractor import ReconstructedLine
from models.extracted_question import BoundingBox, LanguageMode

SECTION_HEADER_PATTERNS = [
    (
        re.compile(
            r"(general\s+intelligence\s*(?:and|&)\s*reasoning|सामान्य\s+बुद्धिमत्ता)",
            re.IGNORECASE,
        ),
        "SEC_1_REASONING",
        "General Intelligence and Reasoning",
        LanguageMode.BILINGUAL_EN_HI,
    ),
    (
        re.compile(
            r"(general\s+awareness|सामान्य\s+जागरूकता)",
            re.IGNORECASE,
        ),
        "SEC_2_GA",
        "General Awareness",
        LanguageMode.BILINGUAL_EN_HI,
    ),
    (
        re.compile(
            r"(quantitative\s+aptitude|मात्रात्मक\s+अभिरुचि)",
            re.IGNORECASE,
        ),
        "SEC_3_QUANT",
        "Quantitative Aptitude",
        LanguageMode.BILINGUAL_EN_HI,
    ),
    (
        re.compile(
            r"(english\s+comprehension|english\s+language\s*(?:and|&)\s*comprehension)",
            re.IGNORECASE,
        ),
        "SEC_4_ENGLISH",
        "English Comprehension",
        LanguageMode.ENGLISH_ONLY,
    ),
]

QUESTION_START_RE = re.compile(
    r"^\s*(?:Q\.?\s*(\d{1,3})|Question\s+No\.?\s*:?\s*(\d{1,3})|(\d{1,3})\s*[\.\)])\s*(.*)$",
    re.IGNORECASE,
)

PASSAGE_START_RE = re.compile(
    r"^\s*(?:Comprehension\s*:?|Directions?\s*(?:\(\s*Q\.?\s*\d+\s*[-–to]+\s*\d+\s*\))?\s*:?|Read\s+the\s+given\s+passage\s+and\s+answer|निम्नलिखित\s+गद्यांश\s+को\s+पढ़कर)",
    re.IGNORECASE,
)


@dataclass
class PageRegionBlock:
    """Logical region segmented on a page (Section Header, Passage, or Question Block)."""

    region_type: str  # "SECTION_HEADER", "PASSAGE", "QUESTION_BLOCK"
    page_number: int
    bbox: BoundingBox
    lines: List[ReconstructedLine] = field(default_factory=list)
    section_id: str = "SEC_1_REASONING"
    section_name: str = "General Intelligence and Reasoning"
    language_mode: LanguageMode = LanguageMode.BILINGUAL_EN_HI
    question_number: Optional[int] = None
    original_number_label: Optional[str] = None

    @property
    def raw_text(self) -> str:
        return "\n".join(ln.text for ln in self.lines).strip()


class LayoutAnalyzer:
    """
    Segments ordered page lines into logical blocks (Section Headers, Shared Passages,
    and Question Territories) while handling single-column and two-column exam sheets.
    """

    def detect_section_from_text(
        self, text: str
    ) -> Optional[Tuple[str, str, LanguageMode]]:
        """Check if a line announces a new SSC CGL section header."""
        cleaned = text.strip()
        if len(cleaned) > 140:
            return None
        for regex, sec_id, sec_name, lang_mode in SECTION_HEADER_PATTERNS:
            if regex.search(cleaned):
                if any(
                    marker in cleaned.lower()
                    for marker in ("section", "part", "module", "subject", ":")
                ) or len(cleaned) < 60:
                    return sec_id, sec_name, lang_mode
        return None

    def infer_section_by_question_number(
        self, question_number: int, active_section: Tuple[str, str, LanguageMode]
    ) -> Tuple[str, str, LanguageMode]:
        """
        Fallback section inference for standard 100-question SSC CGL Tier-1 papers
        when explicit section header banners are stripped or rasterized, while still
        respecting explicitly detected section headers when present.
        """
        sec_id, sec_name, lang_mode = active_section
        # Standard SSC CGL 4x25 boundaries if no explicit header overrode them
        if 1 <= question_number <= 25 and sec_id == "SEC_1_REASONING":
            return ("SEC_1_REASONING", "General Intelligence and Reasoning", LanguageMode.BILINGUAL_EN_HI)
        if 26 <= question_number <= 50 and sec_id in ("SEC_1_REASONING", "SEC_2_GA"):
            return ("SEC_2_GA", "General Awareness", LanguageMode.BILINGUAL_EN_HI)
        if 51 <= question_number <= 75 and sec_id in ("SEC_1_REASONING", "SEC_2_GA", "SEC_3_QUANT"):
            return ("SEC_3_QUANT", "Quantitative Aptitude", LanguageMode.BILINGUAL_EN_HI)
        if 76 <= question_number <= 100:
            return ("SEC_4_ENGLISH", "English Comprehension", LanguageMode.ENGLISH_ONLY)
        return active_section

    def segment_lines_into_blocks(
        self,
        lines: List[ReconstructedLine],
        initial_section: Tuple[str, str, LanguageMode] = (
            "SEC_1_REASONING",
            "General Intelligence and Reasoning",
            LanguageMode.BILINGUAL_EN_HI,
        ),
    ) -> List[PageRegionBlock]:
        """
        Partition ordered lines into `PageRegionBlock` objects representing section headers,
        reading comprehension passages, and self-contained question+option territories.
        """
        blocks: List[PageRegionBlock] = []
        active_sec = initial_section
        current_block: Optional[PageRegionBlock] = None
        sequential_q_counter = 0

        for line in lines:
            txt = line.text.strip()
            if not txt:
                continue

            # 1. Check for Section Header
            sec_match = self.detect_section_from_text(txt)
            if sec_match is not None:
                if current_block is not None:
                    blocks.append(self._finalize_block_bbox(current_block))
                    current_block = None
                active_sec = sec_match
                blocks.append(
                    PageRegionBlock(
                        region_type="SECTION_HEADER",
                        page_number=line.page_number,
                        bbox=line.bbox,
                        lines=[line],
                        section_id=active_sec[0],
                        section_name=active_sec[1],
                        language_mode=active_sec[2],
                    )
                )
                continue

            # 2. Check for Passage Start
            if PASSAGE_START_RE.match(txt):
                if current_block is not None:
                    blocks.append(self._finalize_block_bbox(current_block))
                current_block = PageRegionBlock(
                    region_type="PASSAGE",
                    page_number=line.page_number,
                    bbox=line.bbox,
                    lines=[line],
                    section_id=active_sec[0],
                    section_name=active_sec[1],
                    language_mode=active_sec[2],
                )
                continue

            # 3. Check for Question Start
            q_match = QUESTION_START_RE.match(txt)
            if q_match:
                raw_num_str = q_match.group(1) or q_match.group(2) or q_match.group(3)
                parsed_num = int(raw_num_str)
                # Note: SSC official response sheets sometimes restart numbering per section (Q.1..Q.25)
                # or use continuous 1..100 numbering. Track both original label and sequential number.
                sequential_q_counter += 1
                effective_q_num = (
                    parsed_num
                    if parsed_num >= sequential_q_counter
                    else sequential_q_counter
                )
                active_sec = self.infer_section_by_question_number(
                    effective_q_num, active_sec
                )

                if current_block is not None:
                    blocks.append(self._finalize_block_bbox(current_block))

                current_block = PageRegionBlock(
                    region_type="QUESTION_BLOCK",
                    page_number=line.page_number,
                    bbox=line.bbox,
                    lines=[line],
                    section_id=active_sec[0],
                    section_name=active_sec[1],
                    language_mode=active_sec[2],
                    question_number=effective_q_num,
                    original_number_label=f"Q.{raw_num_str}",
                )
                continue

            # 4. Continuation line for active block
            if current_block is not None:
                current_block.lines.append(line)

        if current_block is not None:
            blocks.append(self._finalize_block_bbox(current_block))

        return blocks

    @staticmethod
    def _finalize_block_bbox(block: PageRegionBlock) -> PageRegionBlock:
        if not block.lines:
            return block
        first_page = block.lines[0].page_number
        same_page_lines = [ln for ln in block.lines if ln.page_number == first_page]
        block.bbox = BoundingBox(
            page_number=first_page,
            x0=min(ln.bbox.x0 for ln in same_page_lines),
            y0=min(ln.bbox.y0 for ln in same_page_lines),
            x1=max(ln.bbox.x1 for ln in same_page_lines),
            y1=max(ln.bbox.y1 for ln in same_page_lines),
        )
        return block
