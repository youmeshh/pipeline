"""
Unit Tests for Universal PDF Classifier, Math Extractor, Rich Text Detector,
and Option Parser (`tests/unit/test_core_extractors.py`).

NOTE ON FIXTURES:
Synthetic data structures in this file are used EXCLUSIVELY for isolated software unit
testing of parser/classifier mechanics and are never included in production question
output or represented as real examination questions.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.diagram_extractor import DiagramExtractor
from core.math_extractor import MathExtractor
from core.option_parser import OptionParser
from core.pdf_classifier import PDFClassifier
from core.rich_text_detector import RichTextDetector
from core.sanitizer_formatter import SanitizerFormatter
from core.text_extractor import ReconstructedLine, TextExtractor
from models.extracted_question import BoundingBox, RichTextSpan
from models.source_document import PDFCategory


class TestCoreExtractors(unittest.TestCase):
    def setUp(self) -> None:
        self.classifier = PDFClassifier()
        self.math_extractor = MathExtractor()
        self.rich_detector = RichTextDetector()
        self.text_extractor = TextExtractor()
        self.option_parser = OptionParser(self.text_extractor, self.math_extractor)
        self.diagram_extractor = DiagramExtractor()
        self.sanitizer = SanitizerFormatter()

    def test_pdf_classifier_categories(self) -> None:
        # 1. Text-based page
        text_cls = self.classifier.classify_page_metrics(
            page_number=1,
            width=595.0,
            height=842.0,
            char_count=1800,
            word_count=310,
            image_count=0,
            vector_drawing_count=12,
            image_area_total=0.0,
            detected_fonts=["Arial", "Mangal"],
            sample_text="Select the related word / संबंधित शब्द का चयन करें",
        )
        self.assertEqual(text_cls.category, PDFCategory.TEXT_BASED)
        self.assertTrue(text_cls.has_devanagari_unicode)
        self.assertFalse(text_cls.has_katex_or_math_fonts)

        # 2. Scanned page
        scanned_cls = self.classifier.classify_page_metrics(
            page_number=2,
            width=595.0,
            height=842.0,
            char_count=0,
            word_count=0,
            image_count=1,
            vector_drawing_count=0,
            image_area_total=595.0 * 842.0 * 0.95,
            detected_fonts=[],
            sample_text="",
        )
        self.assertEqual(scanned_cls.category, PDFCategory.SCANNED)

        # 3. Hybrid page with KaTeX fonts
        hybrid_cls = self.classifier.classify_page_metrics(
            page_number=3,
            width=595.0,
            height=842.0,
            char_count=950,
            word_count=160,
            image_count=1,
            vector_drawing_count=45,
            image_area_total=15000.0,
            detected_fonts=["TimesNewRoman", "KaTeX_Main-Regular"],
            sample_text="Find x",
        )
        self.assertEqual(hybrid_cls.category, PDFCategory.HYBRID)
        self.assertTrue(hybrid_cls.has_katex_or_math_fonts)
        self.assertEqual(hybrid_cls.recommended_method, "vector_math_reconstructor")

    def test_math_extractor_unicode_and_zero_latex(self) -> None:
        raw_expr = r"If $\frac{x^2 + 1}{x^2} = 7 \times \sqrt{3}$ and $\angle ABC = 60^\circ$, find $\sin\theta + \pi \div 2$."
        res = self.math_extractor.normalize_math_to_unicode(raw_expr)
        self.assertTrue(res.has_math)
        self.assertNotIn(r"\frac", res.normalized_text)
        self.assertNotIn(r"\sqrt", res.normalized_text)
        self.assertNotIn(r"\times", res.normalized_text)
        self.assertNotIn("$", res.normalized_text)
        self.assertIn("(x² + 1)/x² = 7 × √3", res.normalized_text)
        self.assertIn("∠ABC = 60°", res.normalized_text)
        self.assertIn("sinθ + π ÷ 2", res.normalized_text)

    def test_detached_katex_superscript_span_reconstruction(self) -> None:
        # Simulate detached KaTeX spans where exponent '2' is a smaller span raised vertically
        spans = [
            RichTextSpan(
                text="x",
                bbox=BoundingBox(1, 100.0, 200.0, 106.0, 212.0),
                font_name="KaTeX_Math-Italic",
                font_size=12.0,
            ),
            RichTextSpan(
                text="2",
                bbox=BoundingBox(1, 106.5, 195.0, 111.0, 203.0),
                font_name="KaTeX_Main-Regular",
                font_size=8.0,
            ),
            RichTextSpan(
                text="+ y",
                bbox=BoundingBox(1, 115.0, 200.0, 132.0, 212.0),
                font_name="KaTeX_Main-Regular",
                font_size=12.0,
            ),
            RichTextSpan(
                text="3",
                bbox=BoundingBox(1, 132.5, 195.0, 137.0, 203.0),
                font_name="KaTeX_Main-Regular",
                font_size=8.0,
            ),
        ]
        reconstructed, had_katex = self.math_extractor.reconstruct_spans_with_math(spans)
        self.assertTrue(had_katex)
        self.assertEqual(reconstructed, "x² + y³")

    def test_vector_underline_and_flutter_rich_text(self) -> None:
        spans = [
            RichTextSpan(
                text="Select the synonym of",
                bbox=BoundingBox(1, 50.0, 100.0, 160.0, 112.0),
            ),
            RichTextSpan(
                text="RESILIENT",
                bbox=BoundingBox(1, 165.0, 100.0, 230.0, 112.0),
                is_bold=True,
            ),
        ]
        # Vector horizontal line right under "RESILIENT" at y=113.0
        h_lines = [BoundingBox(1, 164.0, 113.0, 231.0, 113.5)]
        updated = self.rich_detector.detect_vector_underlines_on_spans(spans, h_lines)
        self.assertTrue(updated[1].is_underlined)

        formatted, markers = self.rich_detector.apply_flutter_rich_markers_to_spans(updated)
        self.assertIn("underline", markers)
        self.assertIn("bold", markers)
        self.assertNotIn("<u>", formatted)
        self.assertIn("[bold:[underline:RESILIENT]]", formatted)


if __name__ == "__main__":
    unittest.main()
