"""
Reading Comprehension & Cloze Passage Parser (`core/passage_parser.py`)
Extracts shared passages, cloze test paragraphs with numbered blanks, and Data
Interpretation contexts, linking them to their child question numbers.
"""

from __future__ import annotations

import re
from typing import List, Optional

from core.layout_analyzer import PageRegionBlock
from core.rich_text_detector import RichTextDetector
from core.text_extractor import TextExtractor
from models.extracted_question import ExtractedPassage, LanguageMode

QUESTION_RANGE_RE = re.compile(
    r"(?:Q\.?\s*|Questions?\s*)?(?P<start>\d{1,3})\s*(?:to|[-–—])\s*(?:Q\.?\s*)?(?P<end>\d{1,3})",
    re.IGNORECASE,
)


class PassageParser:
    """
    Parses `PASSAGE` region blocks into structured `ExtractedPassage` objects and
    links them to subsequent questions (e.g., Cloze Test Q76–Q80 or Reading Comprehension Q96–Q100).
    """

    def __init__(
        self,
        text_extractor: Optional[TextExtractor] = None,
        rich_detector: Optional[RichTextDetector] = None,
    ) -> None:
        self.text_extractor = text_extractor or TextExtractor()
        self.rich_detector = rich_detector or RichTextDetector()

    def parse_passage_block(
        self, block: PageRegionBlock, passage_index: int = 1
    ) -> ExtractedPassage:
        """Convert a `PageRegionBlock` of type `PASSAGE` into an `ExtractedPassage`."""
        raw_text = block.raw_text
        force_en = block.language_mode == LanguageMode.ENGLISH_ONLY

        en_raw, hi_raw = self.text_extractor.split_bilingual_text(
            raw_text, force_english_only=force_en
        )
        en_formatted, _ = self.rich_detector.convert_html_formatting_to_flutter(en_raw)
        hi_formatted: Optional[str] = None
        if hi_raw is not None and not force_en:
            hi_formatted, _ = self.rich_detector.convert_html_formatting_to_flutter(hi_raw)

        linked_q_nums: List[int] = []
        m = QUESTION_RANGE_RE.search(raw_text[:250])
        if m:
            start_q = int(m.group("start"))
            end_q = int(m.group("end"))
            if 1 <= start_q <= end_q <= 200 and (end_q - start_q) <= 15:
                linked_q_nums = list(range(start_q, end_q + 1))

        return ExtractedPassage(
            passage_id=f"PASSAGE_{passage_index:02d}_P{block.page_number:02d}",
            raw_text_en=en_raw,
            text_en=en_formatted,
            raw_text_hi=hi_raw,
            text_hi=hi_formatted,
            page_number=block.page_number,
            bbox=block.bbox,
            linked_question_numbers=linked_q_nums,
        )
