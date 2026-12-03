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
    r"^\s*(?:Q\.?\s*(\d{1,5})|Question\s+(?:No|ID)\.?\s*:?\s*(\d{1,5})|(\d{1,5})\s*[\.\)])\s*(.*)$",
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
    question_number: Optional[int] = None  # Normalized sequential CBT number (1..N)
    original_question_number: Optional[int] = None  # Printed source number (e.g., 201, 2105)
    original_number_label: Optional[str] = None  # Printed source label (e.g., "Q.201")
    reading_order_index: int = 0

    @property
    def raw_text(self) -> str:
        return "\n".join(ln.text for ln in self.lines).strip()


class LayoutAnalyzer:
    """
    Segments ordered page lines into logical blocks (Section Headers, Shared Passages,
    and Question Territories) while handling single-column and two-column exam sheets.
    Preserves original source numbering (e.g. Q201-Q300, Q2101-Q2200, or per-section Q1-Q25)
    separately from normalized CBT sequential ordering (1..N), and NEVER hardcodes
    25-question section boundaries unless explicitly configured.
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
        Maintains both `original_question_number` (from source label) and `question_number`
        (normalized 1..N CBT sequence).
        """
        blocks: List[PageRegionBlock] = []
        active_sec = initial_section
        current_block: Optional[PageRegionBlock] = None
        normalized_cbt_counter = 0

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

            # 3. Check for Question Start (Supports Q.1..Q.100, Q.201..Q.300, Q.2101..Q.2200)
            q_match = QUESTION_START_RE.match(txt)
            if q_match:
                raw_num_str = q_match.group(1) or q_match.group(2) or q_match.group(3)
                parsed_orig_num = int(raw_num_str)
                normalized_cbt_counter += 1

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
                    question_number=normalized_cbt_counter,
                    original_question_number=parsed_orig_num,
                    original_number_label=f"Q.{raw_num_str}",
                    reading_order_index=normalized_cbt_counter,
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
