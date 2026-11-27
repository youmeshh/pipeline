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


class PDFClassifier:
    """Deterministically classifies PDF pages and documents to route extraction strategies."""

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
    ) -> PageClassification:
        """
        Pure deterministic classification of a single page from its geometric and text metrics.
        Easily unit-testable without requiring external files.
        """
        page_area = max(1.0, width * height)
        coverage_ratio = min(1.0, max(0.0, image_area_total / page_area))
        notes: List[str] = []

        has_katex = any(
            any(kw in font.lower() for kw in KATEX_FONT_KEYWORDS)
            for font in detected_fonts
        )
        has_devanagari = bool(DEVANAGARI_REGEX.search(sample_text))

        # Classification thresholds
        if char_count < 25 and image_count >= 1 and coverage_ratio >= 0.65:
            category = PDFCategory.SCANNED
            recommended_method = "ocr_auto"
            notes.append("High-coverage raster image with negligible selectable text.")
        elif char_count < 25 and (image_count >= 1 or vector_drawing_count > 100):
            category = PDFCategory.IMAGE_ONLY
            recommended_method = "ocr_auto"
            notes.append("No selectable text stream; visual/image-only page.")
        elif char_count >= 25 and (
            (image_count >= 2 and coverage_ratio >= 0.20)
            or has_katex
            or vector_drawing_count >= 150
        ):
            category = PDFCategory.HYBRID
            recommended_method = (
                "vector_math_reconstructor" if has_katex else "hybrid_text_and_ocr"
            )
            if has_katex:
                notes.append("Detached KaTeX/math fonts detected on page.")
            if vector_drawing_count >= 150:
                notes.append(
                    f"High vector path density ({vector_drawing_count} drawings); possible matrix or vector math."
                )
        elif char_count >= 25:
            category = PDFCategory.TEXT_BASED
            recommended_method = "pymupdf_spans"
        else:
            category = PDFCategory.UNKNOWN
            recommended_method = "hybrid_text_and_ocr"
            notes.append("Low text and low image coverage; requires hybrid inspection.")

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
            detected_fonts=sorted(set(detected_fonts)),
            recommended_method=recommended_method,
            notes=notes,
        )

    def aggregate_document_category(
        self, page_classifications: List[PageClassification]
    ) -> PDFCategory:
        """Aggregate page-level classifications into an overall document category."""
        if not page_classifications:
            return PDFCategory.UNKNOWN

        categories = {p.category for p in page_classifications}
        if categories == {PDFCategory.TEXT_BASED}:
            return PDFCategory.TEXT_BASED
        if categories == {PDFCategory.SCANNED}:
            return PDFCategory.SCANNED
        if categories == {PDFCategory.IMAGE_ONLY}:
            return PDFCategory.IMAGE_ONLY
        if (
            PDFCategory.HYBRID in categories
            or len(categories - {PDFCategory.UNKNOWN}) > 1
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
