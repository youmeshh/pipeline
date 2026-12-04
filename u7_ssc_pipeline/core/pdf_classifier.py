"""
Universal PDF Classifier (`core/pdf_classifier.py`)
Classifies individual pages and entire SSC CGL PDF files into:
- TEXT_BASED
- SCANNED
- IMAGE_ONLY
- HYBRID
Also detects KaTeX/math fonts, Devanagari script usage, and recommends the optimal
initial extraction method based on page characteristics and historical error records.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import PipelineConfig
from core.pdf_loader import PDFLoader
from models.source_document import (
    PageClassification,
    PDFCategory,
    SourceDocumentMetadata,
)

DEVANAGARI_REGEX = re.compile(r"[\u0900-\u097F]")
KATEX_FONT_KEYWORDS = ("katex", "cmmi", "cmsy", "cmex", "math", "symbol", "cambriamath")
NOTICE_KEYWORDS_RE = re.compile(
    r"(important\s+notice|corrigendum|candidature\s+cancellation|schedule\s+of\s+examination|"
    r"final\s+answer\s+key\s+notice|no\.\s*hq-|\bcommission\s+has\s+decided\b|"
    r"महत्वपूर्ण\s+सूचना|शुद्धिपत्र)",
    re.IGNORECASE,
)
EXAM_QUESTION_MARKER_RE = re.compile(
    r"(?:\bQ\.?\s*\d{1,4}\b|\bQuestion\s+(?:No|ID)\b|\bSection\s*:|\bAns\b\s*1\.|\(\s*[A-D1-4]\s*\))",
    re.IGNORECASE,
)
ANSWER_KEY_HEADER_RE = re.compile(
    r"(?:\banswer\s+key\b.*\bquestion\s*no\b|\bquestion\s*no\b\s+\boption\b|\bquestion\s*no\b.*\boption\b.*\bright\s*answer\b|"
    r"\bquestion\s*id\b\s+\bright\s*option\b)",
    re.IGNORECASE | re.DOTALL,
)
CORRUPTED_CMAP_LATIN_EXT_RE = re.compile(r"[\u0100-\u02AF]")


class PDFClassifier:
    """
    Deterministically classifies PDF pages and documents to route AI-First Hybrid
    extraction strategies (Section 3.4 Intelligent Hybrid Routing).
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        loader: Optional[PDFLoader] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.loader = loader or PDFLoader(self.config)

    def classify_page_metrics(
        self,
        page_number: int,
        width: float,
        height: float,
        char_count: int,
        word_count: int,
        image_count: int,
        vector_drawing_count: int,
        image_area_total: float,
        detected_fonts: List[str],
        sample_text: str = "",
        is_corrupted: bool = False,
    ) -> PageClassification:
        """
        Pure deterministic classification of a single page from its geometric and text metrics.
        Supports all Section 3.4 categories:
        - TEXT_BASED
        - SCANNED
        - IMAGE_ONLY
        - HYBRID
        - CORRUPTED_OR_INCOMPLETE
        - NOTICE_OR_NON_EXAM
        """
        notes: List[str] = []

        if is_corrupted or width <= 10.0 or height <= 10.0 or (
            char_count == 0 and image_count == 0 and vector_drawing_count == 0
        ):
            notes.append("Corrupted, blank, or zero-stream PDF page detected.")
            return PageClassification(
                page_number=page_number,
                category=PDFCategory.CORRUPTED_OR_INCOMPLETE,
                width=max(0.0, width),
                height=max(0.0, height),
                char_count=char_count,
                word_count=word_count,
                image_count=image_count,
                vector_drawing_count=vector_drawing_count,
                image_coverage_ratio=0.0,
                has_katex_or_math_fonts=False,
                has_devanagari_unicode=False,
                detected_fonts=sorted(set(detected_fonts)),
                recommended_method="abort_corrupted_page",
                notes=notes,
            )

        page_area = max(1.0, width * height)
        coverage_ratio = min(1.0, max(0.0, image_area_total / page_area))

        has_katex = any(
            any(kw in font.lower() for kw in KATEX_FONT_KEYWORDS)
            for font in detected_fonts
        )
        has_devanagari = bool(DEVANAGARI_REGEX.search(sample_text))
        has_notice_keywords = bool(NOTICE_KEYWORDS_RE.search(sample_text))
        has_question_markers = bool(EXAM_QUESTION_MARKER_RE.search(sample_text))
        has_answer_key_header = bool(ANSWER_KEY_HEADER_RE.search(sample_text)) and not (
            re.search(r"\(\s*[A-D]\s*\)", sample_text)
            or re.search(r"(?:^|\s)Ans\s+[1-4]\.", sample_text)
            or re.search(r"(?:^|\s)1\.\s+\S+.*(?:^|\s)2\.\s+\S+", sample_text)
        )
        corrupted_cmap_hits = len(CORRUPTED_CMAP_LATIN_EXT_RE.findall(sample_text))
        has_corrupted_cmap = bool(
            corrupted_cmap_hits >= 8
            or (has_devanagari and corrupted_cmap_hits >= 3)
        )

        # Check for official SSC notice / standalone answer-key table / non-examination pages
        if char_count >= 40 and has_answer_key_header:
            category = PDFCategory.ANSWER_KEY_ONLY
            recommended_method = "skip_standalone_answer_key"
            notes.append("Standalone Answer Key table PDF detected (no question stems).")
        elif char_count >= 40 and has_notice_keywords and not has_question_markers:
            category = PDFCategory.NOTICE_OR_NON_EXAM
            recommended_method = "skip_non_exam_notice"
            notes.append("Administrative notice or non-examination circular detected.")
        elif char_count < 25 and image_count >= 1 and coverage_ratio >= 0.65:
            category = PDFCategory.SCANNED
            recommended_method = "ai_first_gemini_vision_plus_ocr"
            notes.append("High-coverage scanned page; routing to Gemini Vision + Local OCR.")
        elif char_count < 25 and (image_count >= 1 or vector_drawing_count > 100):
            category = PDFCategory.IMAGE_ONLY
            recommended_method = "ai_first_gemini_vision_plus_ocr"
            notes.append("Image-only page; routing to Gemini Vision + Local OCR.")
        elif char_count >= 25 and (
            has_corrupted_cmap
            or (image_count >= 2 and coverage_ratio >= 0.20)
            or has_katex
            or vector_drawing_count >= 150
        ):
            category = PDFCategory.HYBRID
            if has_corrupted_cmap:
                recommended_method = "ai_first_corrupted_cmap_ocr_or_vision"
                notes.append(
                    f"Corrupted subset font ToUnicode CMap detected ({corrupted_cmap_hits} bogus Latin-Ext glyphs); routing to OCR/Gemini Vision."
                )
            else:
                recommended_method = (
                    "ai_first_hybrid_math_vision"
                    if has_katex
                    else "ai_first_hybrid_consensus"
                )
            if has_katex:
                notes.append("Detached KaTeX/math fonts detected; routing to Native + Crop + Gemini Vision.")
            if vector_drawing_count >= 150:
                notes.append(
                    f"High vector path density ({vector_drawing_count} drawings); routing to Vector Clustering + Gemini Vision."
                )
        elif char_count >= 25:
            category = PDFCategory.TEXT_BASED
            recommended_method = "pymupdf_spans"
        else:
            category = PDFCategory.CORRUPTED_OR_INCOMPLETE
            recommended_method = "needs_manual_inspection"
            notes.append("Insufficient text and visual streams; marked incomplete.")

        return PageClassification(
            page_number=page_number,
            category=category,
            width=width,
            height=height,
            char_count=char_count,
            word_count=word_count,
            image_count=image_count,
            vector_drawing_count=vector_drawing_count,
            image_coverage_ratio=round(coverage_ratio, 4),
            has_katex_or_math_fonts=has_katex,
            has_devanagari_unicode=has_devanagari,
            has_corrupted_cmap=has_corrupted_cmap,
            detected_fonts=sorted(set(detected_fonts)),
            recommended_method=recommended_method,
            notes=notes,
        )

    def aggregate_document_category(
        self, page_classifications: List[PageClassification]
    ) -> PDFCategory:
        """Aggregate page-level classifications into an overall document category."""
        if not page_classifications:
            return PDFCategory.CORRUPTED_OR_INCOMPLETE

        categories = {p.category for p in page_classifications}
        if categories == {PDFCategory.CORRUPTED_OR_INCOMPLETE}:
            return PDFCategory.CORRUPTED_OR_INCOMPLETE
        if categories == {PDFCategory.NOTICE_OR_NON_EXAM}:
            return PDFCategory.NOTICE_OR_NON_EXAM
        if categories == {PDFCategory.ANSWER_KEY_ONLY} or (
            PDFCategory.ANSWER_KEY_ONLY in categories
            and page_classifications[0].category == PDFCategory.ANSWER_KEY_ONLY
            and categories.issubset({PDFCategory.ANSWER_KEY_ONLY, PDFCategory.TEXT_BASED})
        ):
            return PDFCategory.ANSWER_KEY_ONLY

        exam_categories = categories - {
            PDFCategory.NOTICE_OR_NON_EXAM,
            PDFCategory.ANSWER_KEY_ONLY,
            PDFCategory.UNKNOWN,
        }
        if exam_categories == {PDFCategory.TEXT_BASED}:
            return PDFCategory.TEXT_BASED
        if exam_categories == {PDFCategory.SCANNED}:
            return PDFCategory.SCANNED
        if exam_categories == {PDFCategory.IMAGE_ONLY}:
            return PDFCategory.IMAGE_ONLY
        if (
            PDFCategory.HYBRID in exam_categories
            or len(exam_categories) > 1
        ):
            return PDFCategory.HYBRID

        return page_classifications[0].category

    def classify_pdf_file(
        self,
        file_path: Path | str,
        exam_date: Optional[str] = None,
        tier: Optional[str] = None,
        shift: Optional[str] = None,
    ) -> SourceDocumentMetadata:
        """
        Inspect an actual PDF file on disk page-by-page, compute its SHA-256 hash,
        and classify every page without loading all pages into RAM simultaneously.
        """
        path = Path(file_path)
        sha256_hash, size_bytes = self.loader.inspect_file_header(path)
        page_classifications: List[PageClassification] = []

        for page_num, page in self.loader.iter_pages_pymupdf(path):
            rect = page.rect
            width = float(rect.width)
            height = float(rect.height)
            text_dict: Dict[str, Any] = page.get_text("dict")
            spans = self.loader.parse_spans_from_text_dict(page_num, text_dict)

            full_text = " ".join(s.text for s in spans)
            char_count = len(full_text.strip())
            word_count = len(full_text.split())
            fonts = [s.font_name for s in spans if s.font_name]

            image_area = 0.0
            image_count = 0
            for block in text_dict.get("blocks", []):
                if block.get("type") == 1:
                    image_count += 1
                    bbox = block.get("bbox", (0, 0, 0, 0))
                    bw = max(0.0, float(bbox[2]) - float(bbox[0]))
                    bh = max(0.0, float(bbox[3]) - float(bbox[1]))
                    image_area += bw * bh

            drawings = page.get_drawings()
            page_cls = self.classify_page_metrics(
                page_number=page_num,
                width=width,
                height=height,
                char_count=char_count,
                word_count=word_count,
                image_count=image_count,
                vector_drawing_count=len(drawings),
                image_area_total=image_area,
                detected_fonts=fonts,
                sample_text=full_text,
            )
            page_classifications.append(page_cls)

        overall = self.aggregate_document_category(page_classifications)
        return SourceDocumentMetadata(
            filename=path.name,
            file_path=str(path),
            sha256_hash=sha256_hash,
            file_size_bytes=size_bytes,
            total_pages=len(page_classifications),
            overall_category=overall,
            exam_date=exam_date,
            tier=tier,
            shift=shift,
            page_classifications=page_classifications,
        )
