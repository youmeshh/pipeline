"""
Question Block Parser (`core/question_parser.py`)
Coordinates stem extraction, option parsing, passage linking, math normalization,
visual diagram binding, and language governance for each segmented question block.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from config import PipelineConfig
from core.layout_analyzer import QUESTION_START_RE, PageRegionBlock
from core.math_extractor import MathExtractor
from core.option_parser import OptionParser
from core.passage_parser import PassageParser
from core.rich_text_detector import RichTextDetector
from core.sanitizer_formatter import SanitizerFormatter
from core.text_extractor import ReconstructedLine, TextExtractor
from models.extracted_question import (
    ExtractedPassage,
    ExtractedQuestion,
    ExtractionMethod,
    LanguageMode,
)

VISUAL_KEYWORDS_RE = re.compile(
    r"(given\s+figure|figure\s+series|mirror\s+image|paper\s+folding|embedded\s+figure|"
    r"venn\s+diagram|matrix|bar\s+graph|pie\s+chart|study\s+the\s+given\s+graph|"
    r"दी\s+गई\s+आकृति|दर्पण\s+प्रतिबिंब|आव्यूह)",
    re.IGNORECASE,
)


class QuestionParser:
    """
    Transforms segmented `PageRegionBlock` objects into rich `ExtractedQuestion`
    instances with complete source coordinates, bilingual separation, math normalization,
    and passage linkage.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.text_extractor = TextExtractor()
        self.math_extractor = MathExtractor()
        self.rich_detector = RichTextDetector()
        self.option_parser = OptionParser(self.text_extractor, self.math_extractor)
        self.passage_parser = PassageParser(self.text_extractor, self.rich_detector)
        self.sanitizer = SanitizerFormatter(self.config)

    def parse_blocks_into_questions(
        self,
        blocks: List[PageRegionBlock],
        source_filename: str,
        source_sha256: str,
        extraction_method: ExtractionMethod = ExtractionMethod.PYMUPDF_SPANS,
    ) -> List[ExtractedQuestion]:
        """
        Convert a list of segmented page blocks into `ExtractedQuestion` objects,
        automatically binding active `PASSAGE` blocks to their linked questions.
        """
        questions: List[ExtractedQuestion] = []
        active_passage: Optional[ExtractedPassage] = None
        passage_counter = 0

        for block in blocks:
            if block.region_type == "PASSAGE":
                passage_counter += 1
                active_passage = self.passage_parser.parse_passage_block(
                    block, passage_index=passage_counter
                )
                continue

            if block.region_type != "QUESTION_BLOCK":
                continue

            q_num = block.question_number or (len(questions) + 1)
            q_obj = self.parse_single_question_block(
                block=block,
                question_number=q_num,
                source_filename=source_filename,
                source_sha256=source_sha256,
                extraction_method=extraction_method,
                active_passage=active_passage,
            )
            questions.append(q_obj)

        return questions

    def parse_single_question_block(
        self,
        block: PageRegionBlock,
        question_number: int,
        source_filename: str,
        source_sha256: str,
        extraction_method: ExtractionMethod = ExtractionMethod.PYMUPDF_SPANS,
        active_passage: Optional[ExtractedPassage] = None,
    ) -> ExtractedQuestion:
        """Parse a single `QUESTION_BLOCK` into a validated `ExtractedQuestion`."""
        force_en = block.language_mode == LanguageMode.ENGLISH_ONLY or (
            self.config.quality.strict_hindi_null_for_english_section
            and 76 <= question_number <= 100
            and block.section_id == "SEC_4_ENGLISH"
        )

        # Strip leading "Q.1 " or "1. " from the first line of the stem
        cleaned_lines: List[ReconstructedLine] = []
        for idx, ln in enumerate(block.lines):
            if idx == 0:
                m = QUESTION_START_RE.match(ln.text)
                stripped_first = m.group(4).strip() if m else ln.text.strip()
                if stripped_first:
                    cleaned_lines.append(
                        ReconstructedLine(
                            page_number=ln.page_number,
                            text=stripped_first,
                            bbox=ln.bbox,
                            spans=ln.spans,
                        )
                    )
            else:
                cleaned_lines.append(ln)

        stem_lines, options, answer_evidence = (
            self.option_parser.split_question_and_options(
                cleaned_lines,
                question_number=question_number,
                force_english_only=force_en,
            )
        )

        # Reconstruct math and rich text markers from spans if available
        all_stem_spans = [sp for ln in stem_lines for sp in ln.spans]
        had_detached_katex = False
        rich_markers: List[str] = []

        if all_stem_spans:
            _, had_detached_katex = self.math_extractor.reconstruct_spans_with_math(
                all_stem_spans
            )
            _, rich_markers = self.rich_detector.apply_flutter_rich_markers_to_spans(
                all_stem_spans
            )

        raw_stem_combined = "\n".join(ln.text for ln in stem_lines if ln.text).strip()
        raw_en, raw_hi = self.text_extractor.split_bilingual_text(
            raw_stem_combined, force_english_only=force_en
        )

        math_en = self.math_extractor.normalize_math_to_unicode(
            raw_en, had_detached_katex=had_detached_katex
        )
        math_hi = (
            self.math_extractor.normalize_math_to_unicode(
                raw_hi, had_detached_katex=had_detached_katex
            )
            if raw_hi is not None and not force_en
            else None
        )

        # Determine if active passage applies to this question
        bound_passage: Optional[ExtractedPassage] = None
        if active_passage is not None:
            if (
                not active_passage.linked_question_numbers
                or question_number in active_passage.linked_question_numbers
            ):
                bound_passage = active_passage

        is_visual = bool(VISUAL_KEYWORDS_RE.search(raw_stem_combined))

        question = ExtractedQuestion(
            question_id=f"{source_sha256[:10]}_Q{question_number:03d}",
            question_number=question_number,
            original_question_number=block.original_question_number or question_number,
            original_number_label=block.original_number_label or f"Q.{question_number}",
            reading_order_index=block.reading_order_index or question_number,
            expected_option_count=len(options) if len(options) >= 2 else 4,
            section_id=block.section_id,
            section_name=block.section_name,
            language_mode=(
                LanguageMode.ENGLISH_ONLY
                if force_en
                else LanguageMode.BILINGUAL_EN_HI
            ),
            raw_text_en=raw_en,
            text_en=math_en.normalized_text,
            raw_text_hi=None if force_en else raw_hi,
            text_hi=None if force_en else (math_hi.normalized_text if math_hi else None),
            native_extracted_text=raw_en,
            raw_source_lines=list(block.lines),
            passage=bound_passage,
            options=options,
            is_visual=is_visual,
            has_math_expressions=math_en.has_math or any(o.has_math for o in options),
            raw_math_fragments=math_en.raw_math_fragments,
            normalized_math_fragments=math_en.normalized_math_fragments,
            has_detached_katex=had_detached_katex,
            rich_formatting_markers=rich_markers,
            answer_evidence=answer_evidence,
            source_filename=source_filename,
            source_sha256=source_sha256,
            source_page=block.page_number,
            question_bbox=block.bbox,
            extraction_method=extraction_method,
            extraction_warnings=list(math_en.warnings),
        )

        return self.sanitizer.enforce_question_governance(question)
