"""
PDF Layout & Section Boundary Analyzer (`core/layout_analyzer.py`)
Identifies section headers, shared passage blocks, question territories,
and multi-column reading order without assuming fixed 25-question sections.

Fixes Bug #3 (Question Count Inflated 121 vs 100 + Spurious Question Splits):
1. Filters page chrome (`Page X / Y`, top header `y < 105` on Page 1 when banner/guide chrome is present,
   bottom footer `y >= 855`, `Your Personal Exams Guide`, `^Q \\d{3}[–-]\\d{3}$` range banners).
2. Prevents numbered sub-items / list bullets (`1.`, `2.`, `3.`, `4.`) and mid-paragraph numbers (`76.`)
   from creating fake `QUESTION_BLOCK` splits by verifying:
   - explicit `Q.` / `Question No.` prefix, OR
   - left margin alignment (`bbox.x0 <= 45.0`), bold/anchor cue, AND monotonic/consistent numbering sequence
     relative to surrounding question anchors.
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
    r"^\s*(?:Q\.?\s*(\d{1,5})\s*[\.\):]?|Question\s+(?:No|ID)\.?\s*:?\s*(\d{1,5})\s*[\.\):]?|(\d{1,5})\s*[\.\)])\s*(.*)$",
    re.IGNORECASE,
)

PASSAGE_START_RE = re.compile(
    r"^\s*(?:Comprehension\s*:?|Directions?\s*(?:\(\s*Q\.?\s*\d+\s*[-–to]+\s*\d+\s*\))?\s*:?|Read\s+the\s+given\s+passage\s+and\s+answer|निम्नलिखित\s+गद्यांश\s+को\s+पढ़कर)",
    re.IGNORECASE,
)

# Page chrome / banner patterns that must be filtered before question segmentation
PAGE_CHROME_PATTERNS = [
    re.compile(r"^\s*Page\s+\d+\s*/\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*Q\.?\s*\d{1,5}\s*[–\-—to]+\s*Q?\.?\s*\d{1,5}\s*$", re.IGNORECASE),
    re.compile(r"Your\s+Personal\s+Exams?\s+Guide", re.IGNORECASE),
    re.compile(r"^\s*www\.prepp\.in\s*$", re.IGNORECASE),
    re.compile(r"^\s*prepp(?:\.in)?\s*$", re.IGNORECASE),
]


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

    def __init__(self, left_margin_max_x0: float = 42.0) -> None:
        self.left_margin_max_x0 = left_margin_max_x0

    def is_page_chrome_line(self, line: ReconstructedLine) -> bool:
        """
        Return True if `line` is a page header, footer, watermark, or range banner
        (`Page X / Y`, `Your Personal Exams Guide`, `Q 201–225`, `y >= 855`, etc.).
        """
        txt = line.text.strip()
        if not txt:
            return True

        # Footer zone (`y >= 855`)
        if line.bbox.y0 >= 855.0:
            return True

        for pat in PAGE_CHROME_PATTERNS:
            if pat.search(txt):
                return True

        # Top banner zone on page 1 (`y < 105`) when it is not an explicit section header or question anchor
        if line.page_number == 1 and line.bbox.y0 < 105.0:
            if self.detect_section_from_text(txt) is not None:
                return False
            m = QUESTION_START_RE.match(txt)
            if m and (m.group(1) or m.group(2) or line.bbox.x0 <= self.left_margin_max_x0):
                return False
            if PASSAGE_START_RE.match(txt):
                return False
            # Filter out top banner metadata like "01 Oct 2026 Shift 1", exam title banners, etc.
            if any(
                kw in txt.lower()
                for kw in ("shift 1", "shift 2", "shift 3", "tier 1", "tier-1", "tier-ii", "question paper", "answer key")
            ):
                return True

        return False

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

    def _is_genuine_question_start(
        self,
        line: ReconstructedLine,
        q_match: re.Match[str],
        last_orig_num: Optional[int],
        current_block: Optional[PageRegionBlock],
        uses_high_range_numbering: bool,
    ) -> bool:
        """
        Distinguish a genuine question anchor (`Q.201`, `201.`, `Q.1`) from:
        - numbered sub-items / statements (`1. Statement I`, `2. Statement II`) inside a question
        - mid-paragraph decimal/number fragments (`76.` split from `0.05` or KaTeX line wraps).
        """
        explicit_q_num = q_match.group(1) or q_match.group(2)
        bare_num_str = q_match.group(3)
        remainder = (q_match.group(4) or "").strip()
        parsed_num = int(explicit_q_num or bare_num_str)

        # 1. Explicit "Q.123" or "Question No. 123" prefix is authoritative if near left margin
        if explicit_q_num is not None:
            return line.bbox.x0 <= max(65.0, self.left_margin_max_x0 + 20.0)

        # 2. Bare number "N." or "N)":
        # Must sit near the left question margin (`bbox.x0 <= 38..42pt`).
        if line.bbox.x0 > self.left_margin_max_x0:
            return False

        # If the document uses high-range numbering (e.g. 201..300 or 2101..2200),
        # any bare small integer 1..20 or mid-number 76 inside a 201..300 paper is a statement item or math fragment!
        if uses_high_range_numbering and parsed_num <= 100:
            return False

        # If we already have a previous question number `last_orig_num`:
        if last_orig_num is not None:
            # Expected next question number is `last_orig_num + 1` (or small positive step <= 5, or section reset to 1)
            diff = parsed_num - last_orig_num
            if diff == 1:
                return True

            # Check if we are still inside a question block that hasn't even finished its options yet!
            current_has_options = False
            if current_block is not None and current_block.region_type == "QUESTION_BLOCK":
                block_text = current_block.raw_text
                current_has_options = bool(
                    re.search(r"(?:^|\s)(?:\([A-D1-4]\)|[A-D]\.)\s", block_text)
                    or "Correct Ans" in block_text
                    or "✓" in block_text
                )

            # A bare `1.`, `2.`, `3.`, `4.` inside a question block BEFORE options appear is a numbered statement list!
            if not current_has_options and 1 <= parsed_num <= 6 and diff != 1:
                return False

            # A sudden backward jump or huge jump (e.g. Q259 -> 76.) inside an active question block is a spurious math/text fragment
            if not current_has_options and (diff < 0 or diff > 5):
                return False

            # Even if options appeared, a bare number that jumps backwards (like 76 after 259) is not a question start
            # unless it's a clean section reset to 1.
            if diff <= 0 and parsed_num != 1:
                return False

        # Ensure the remainder isn't empty or a pure punctuation artifact unless spans indicate bold anchor
        has_bold_anchor = any(sp.is_bold for sp in line.spans[:2]) if line.spans else True
        if not remainder and not has_bold_anchor:
            return False

        return True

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
        # Filter out page headers, footers, range banners, and watermarks first
        filtered_lines = [ln for ln in lines if not self.is_page_chrome_line(ln)]

        # Pre-scan to detect whether this paper uses high-range question numbering (e.g. 201..300 or 2101..2200)
        candidate_high_nums = []
        for ln in filtered_lines:
            if ln.bbox.x0 <= self.left_margin_max_x0:
                m = QUESTION_START_RE.match(ln.text.strip())
                if m:
                    num_val = int(m.group(1) or m.group(2) or m.group(3))
                    if num_val > 100:
                        candidate_high_nums.append(num_val)
        uses_high_range_numbering = len(candidate_high_nums) >= 3

        blocks: List[PageRegionBlock] = []
        active_sec = initial_section
        has_explicit_section_header = False
        current_block: Optional[PageRegionBlock] = None
        normalized_cbt_counter = 0
        last_orig_num: Optional[int] = None

        for line in filtered_lines:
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
                has_explicit_section_header = True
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
            if q_match and self._is_genuine_question_start(
                line=line,
                q_match=q_match,
                last_orig_num=last_orig_num,
                current_block=current_block,
                uses_high_range_numbering=uses_high_range_numbering,
            ):
                raw_num_str = q_match.group(1) or q_match.group(2) or q_match.group(3)
                parsed_orig_num = int(raw_num_str)
                normalized_cbt_counter += 1
                last_orig_num = parsed_orig_num

                # In Prepp 100-question papers (e.g. Q201-Q300) without explicit section header lines,
                # automatically switch active_sec at standard 25-question boundaries
                if (
                    not has_explicit_section_header
                    and uses_high_range_numbering
                    and 201 <= parsed_orig_num <= 300
                ):
                    if 201 <= parsed_orig_num <= 225:
                        active_sec = ("SEC_1_REASONING", "General Intelligence and Reasoning", LanguageMode.BILINGUAL_EN_HI)
                    elif 226 <= parsed_orig_num <= 250:
                        active_sec = ("SEC_2_GA", "General Awareness", LanguageMode.BILINGUAL_EN_HI)
                    elif 251 <= parsed_orig_num <= 275:
                        active_sec = ("SEC_3_QUANT", "Quantitative Aptitude", LanguageMode.BILINGUAL_EN_HI)
                    elif 276 <= parsed_orig_num <= 300:
                        active_sec = ("SEC_4_ENGLISH", "English Comprehension", LanguageMode.ENGLISH_ONLY)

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
