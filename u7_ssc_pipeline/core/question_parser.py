"""
Question Block Parser (`core/question_parser.py`)
Coordinates stem extraction, option parsing, passage linking, math normalization,
visual diagram binding, rich-text span formatting (`**bold**`, `__underline__`, `~~strike~~`),
and language governance for each segmented question block.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from config import PipelineConfig
from core.layout_analyzer import QUESTION_START_RE, PageRegionBlock
from core.math_extractor import MathExtractor
from core.option_parser import OptionParser
from core.passage_parser import PassageParser
from core.rich_text_detector import RichTextDetector
from core.sanitizer_formatter import SanitizerFormatter
from core.text_extractor import ReconstructedLine, TextExtractor
from models.extracted_question import (
    BoundingBox,
    ExtractedPassage,
    ExtractedQuestion,
    ExtractionMethod,
    LanguageMode,
    RichTextSpan,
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
    rich-text marker preservation, and passage linkage.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.text_extractor = TextExtractor()
        self.math_extractor = MathExtractor()
        self.rich_detector = RichTextDetector(
            flutter_format_style=self.config.schema_adapter.flutter_format_style
        )
        self.option_parser = OptionParser(self.text_extractor, self.math_extractor)
        self.passage_parser = PassageParser(self.text_extractor, self.rich_detector)
        self.sanitizer = SanitizerFormatter(self.config)

    def parse_blocks_into_questions(
        self,
        blocks: List[PageRegionBlock],
        source_filename: str,
        source_sha256: str,
        extraction_method: ExtractionMethod = ExtractionMethod.PYMUPDF_SPANS,
        page_fraction_bars: Optional[Dict[int, List[BoundingBox]]] = None,
        page_radical_boxes: Optional[Dict[int, List[BoundingBox]]] = None,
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
                page_fraction_bars=page_fraction_bars,
                page_radical_boxes=page_radical_boxes,
            )
            questions.append(q_obj)

        return questions

    def _strip_question_number_from_first_line_spans(
        self, spans: List[RichTextSpan]
    ) -> List[RichTextSpan]:
        """
        Remove the leading question number prefix (e.g. `Q.201 `, `201. `, `Q.1 `) from
        the first line's spans so bold question numbers don't inject `**201.**` into `text_en`.
        """
        if not spans:
            return []
        result: List[RichTextSpan] = []
        stripped_prefix = False
        for sp in spans:
            if not stripped_prefix:
                m = QUESTION_START_RE.match(sp.text)
                if m:
                    rem = (m.group(4) or "").strip()
                    stripped_prefix = True
                    if rem:
                        new_sp = RichTextSpan(
                            text=rem,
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
                        result.append(new_sp)
                    continue
            result.append(sp)
        return result

    def parse_single_question_block(
        self,
        block: PageRegionBlock,
        question_number: int,
        source_filename: str,
        source_sha256: str,
        extraction_method: ExtractionMethod = ExtractionMethod.PYMUPDF_SPANS,
        active_passage: Optional[ExtractedPassage] = None,
        page_fraction_bars: Optional[Dict[int, List[BoundingBox]]] = None,
        page_radical_boxes: Optional[Dict[int, List[BoundingBox]]] = None,
    ) -> ExtractedQuestion:
        """Parse a single `QUESTION_BLOCK` into a validated `ExtractedQuestion`."""
        force_en = block.language_mode == LanguageMode.ENGLISH_ONLY or (
            self.config.quality.strict_hindi_null_for_english_section
            and block.section_id == "SEC_4_ENGLISH"
        )

        # Strip leading "Q.1 " or "201. " from the first line of the stem and its spans
        cleaned_lines: List[ReconstructedLine] = []
        for idx, ln in enumerate(block.lines):
            if idx == 0:
                m = QUESTION_START_RE.match(ln.text)
                stripped_first = m.group(4).strip() if m else ln.text.strip()
                cleaned_spans = self._strip_question_number_from_first_line_spans(ln.spans)
                if stripped_first or cleaned_spans:
                    cleaned_lines.append(
                        ReconstructedLine(
                            page_number=ln.page_number,
                            text=stripped_first,
                            bbox=ln.bbox,
                            spans=cleaned_spans,
                        )
                    )
            else:
                cleaned_lines.append(ln)

        pg_bars: List[BoundingBox] = []
        pg_rads: List[BoundingBox] = []
        if page_fraction_bars:
            for p_id in {ln.page_number for ln in cleaned_lines} | {block.page_number}:
                pg_bars.extend(page_fraction_bars.get(p_id, []))
        if page_radical_boxes:
            for p_id in {ln.page_number for ln in cleaned_lines} | {block.page_number}:
                pg_rads.extend(page_radical_boxes.get(p_id, []))

        stem_lines, options, answer_evidence = (
            self.option_parser.split_question_and_options(
                cleaned_lines,
                question_number=question_number,
                force_english_only=force_en,
                page_fraction_bars=pg_bars,
                page_radical_boxes=pg_rads,
            )
        )

        # Reconstruct math and rich text markers from spans if available (Bug #7 fix:
        # preserve the formatted text with `**bold**` and `__underline__` markers in `stem_lines`!)
        all_stem_spans = [sp for ln in stem_lines for sp in ln.spans]
        had_detached_katex = False
        rich_markers: List[str] = []

        formatted_stem_lines: List[str] = []
        for ln in stem_lines:
            if ln.spans:
                _, ln_katex = self.math_extractor.reconstruct_spans_with_math(ln.spans)
                if ln_katex:
                    had_detached_katex = True
                fmt_line, ln_markers = self.rich_detector.apply_flutter_rich_markers_to_spans(
                    ln.spans
                )
                for mk in ln_markers:
                    if mk not in rich_markers:
                        rich_markers.append(mk)
                formatted_stem_lines.append(fmt_line if fmt_line else ln.text)
            elif ln.text:
                formatted_stem_lines.append(ln.text)

        raw_stem_plain = "\n".join(ln.text for ln in stem_lines if ln.text).strip()
        raw_stem_formatted = "\n".join(s for s in formatted_stem_lines if s).strip() or raw_stem_plain

        has_zero_width = (
            "\u200b" in raw_stem_plain
            or any("\u200b" in sp.text for sp in all_stem_spans)
            or any("\u200b" in (o.raw_text_en or "") for o in options)
        )

        # Count vector radicals and fraction bars intersecting the stem (excluding option bboxes)
        stem_rad_count = 0
        stem_bar_count = 0
        if stem_lines:
            stem_y0 = min(ln.bbox.y0 for ln in stem_lines) - 10.0
            stem_y1 = max(ln.bbox.y1 for ln in stem_lines) + 10.0
            opt_boxes = [o.bbox for o in options if o.bbox is not None]
            if opt_boxes:
                first_opt_y0 = min(ob.y0 for ob in opt_boxes)
                stem_y1 = min(stem_y1, first_opt_y0 - 2.0)

            def _overlaps_any_option(box: BoundingBox) -> bool:
                b_mid_x = (box.x0 + box.x1) / 2.0
                b_mid_y = (box.y0 + box.y1) / 2.0
                for ob in opt_boxes:
                    if (
                        ob.page_number == box.page_number
                        and (ob.x0 - 4.0) <= b_mid_x <= (ob.x1 + 4.0)
                        and (ob.y0 - 6.0) <= b_mid_y <= (ob.y1 + 6.0)
                    ):
                        return True
                return False

            for r_box in pg_rads:
                r_mid_y = (r_box.y0 + r_box.y1) / 2.0
                if stem_y0 <= r_mid_y <= stem_y1 and not _overlaps_any_option(r_box):
                    stem_rad_count += 1
            for b_box in pg_bars:
                b_mid_y = (b_box.y0 + b_box.y1) / 2.0
                if stem_y0 <= b_mid_y <= stem_y1 and not _overlaps_any_option(b_box):
                    stem_bar_count += 1

        has_stem_vector_math = bool(stem_rad_count > 0 or stem_bar_count > 0)
        if has_stem_vector_math:
            had_detached_katex = True

        raw_en_plain, raw_hi_plain = self.text_extractor.split_bilingual_text(
            raw_stem_plain, force_english_only=force_en
        )
        fmt_en, fmt_hi = self.text_extractor.split_bilingual_text(
            raw_stem_formatted, force_english_only=force_en
        )

        # Check for empty math holes (Bug #6: e.g. "loss of \n .", "value of \n is:")
        if self.math_extractor.has_empty_math_hole(raw_stem_plain):
            had_detached_katex = True

        math_en = self.math_extractor.normalize_math_to_unicode(
            fmt_en or raw_en_plain, had_detached_katex=had_detached_katex
        )
        math_hi = (
            self.math_extractor.normalize_math_to_unicode(
                fmt_hi or raw_hi_plain or "", had_detached_katex=had_detached_katex
            )
            if (fmt_hi or raw_hi_plain) is not None and not force_en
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

        is_visual = bool(VISUAL_KEYWORDS_RE.search(raw_stem_plain))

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
            raw_text_en=raw_en_plain,
            text_en=self.math_extractor.strip_zero_width_artifacts(math_en.normalized_text),
            raw_text_hi=None if force_en else raw_hi_plain,
            text_hi=(
                None
                if force_en
                else (
                    self.math_extractor.strip_zero_width_artifacts(math_hi.normalized_text)
                    if math_hi
                    else None
                )
            ),
            native_extracted_text=raw_en_plain,
            raw_source_lines=list(block.lines),
            passage=bound_passage,
            options=options,
            is_visual=is_visual,
            has_math_expressions=(
                math_en.has_math
                or has_stem_vector_math
                or any(o.has_math for o in options)
            ),
            raw_math_fragments=math_en.raw_math_fragments,
            normalized_math_fragments=math_en.normalized_math_fragments,
            has_detached_katex=had_detached_katex,
            has_unrendered_vector_math=has_stem_vector_math,
            vector_radical_count=stem_rad_count,
            vector_fraction_bar_count=stem_bar_count,
            has_zero_width_math_artifact=has_zero_width,
            is_visual_verified=False,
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
