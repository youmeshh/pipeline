"""
Unit Tests for Universal PDF Classifier, Math Extractor, Rich Text Detector,
Layout Analyzer, and Option Parser (`tests/unit/test_core_extractors.py`).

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
from core.layout_analyzer import LayoutAnalyzer
from core.math_extractor import MathExtractor
from core.option_parser import OptionParser
from core.pdf_classifier import PDFClassifier
from core.question_parser import QuestionParser
from core.rich_text_detector import RichTextDetector
from core.sanitizer_formatter import SanitizerFormatter
from core.text_extractor import ReconstructedLine, TextExtractor
from models.extracted_question import BoundingBox, LanguageMode, RichTextSpan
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
        self.layout_analyzer = LayoutAnalyzer()
        self.question_parser = QuestionParser()

    def test_pdf_classifier_categories_including_corrupted_and_notice(self) -> None:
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
            sample_text="Q.1 Select the related word / संबंधित शब्द का चयन करें (A) One (B) Two",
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
        self.assertEqual(
            scanned_cls.recommended_method, "ai_first_gemini_vision_plus_ocr"
        )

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
            sample_text="Q.15 Find x (A) 1 (B) 2",
        )
        self.assertEqual(hybrid_cls.category, PDFCategory.HYBRID)
        self.assertTrue(hybrid_cls.has_katex_or_math_fonts)
        self.assertEqual(
            hybrid_cls.recommended_method, "ai_first_hybrid_math_vision"
        )

        # 4. Corrupted or blank page
        corrupted_cls = self.classifier.classify_page_metrics(
            page_number=4,
            width=595.0,
            height=842.0,
            char_count=0,
            word_count=0,
            image_count=0,
            vector_drawing_count=0,
            image_area_total=0.0,
            detected_fonts=[],
            sample_text="",
        )
        self.assertEqual(corrupted_cls.category, PDFCategory.CORRUPTED_OR_INCOMPLETE)

        # 5. Notice or non-exam circular page
        notice_cls = self.classifier.classify_page_metrics(
            page_number=5,
            width=595.0,
            height=842.0,
            char_count=650,
            word_count=110,
            image_count=0,
            vector_drawing_count=2,
            image_area_total=0.0,
            detected_fonts=["Arial"],
            sample_text="IMPORTANT NOTICE: Staff Selection Commission F.No. 3/1/2026-P&P-I Under Secretary to the Govt. of India.",
        )
        self.assertEqual(notice_cls.category, PDFCategory.NOTICE_OR_NON_EXAM)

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

    def test_vector_underline_and_flutter_rich_text_styles(self) -> None:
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
        h_lines = [BoundingBox(1, 164.0, 113.0, 231.0, 113.5)]
        updated = self.rich_detector.detect_vector_underlines_on_spans(spans, h_lines)
        self.assertTrue(updated[1].is_underlined)

        formatted, markers = self.rich_detector.apply_flutter_rich_markers_to_spans(updated)
        self.assertIn("underline", markers)
        self.assertIn("bold", markers)
        self.assertNotIn("<u>", formatted)
        # Default style is now SYMBOL_DELIMITED (**bold**, __underline__, ~~strike~~)
        self.assertIn("**__RESILIENT__**", formatted)

        # Also test HTML conversion in SYMBOL_DELIMITED Flutter style
        sym_detector = RichTextDetector(flutter_format_style="SYMBOL_DELIMITED")
        sym_text, sym_markers = sym_detector.convert_html_formatting_to_flutter(
            "Identify the <u>underlined</u>, <b>bold</b>, and <s>struck</s> word."
        )
        self.assertIn("__underlined__", sym_text)
        self.assertIn("**bold**", sym_text)
        self.assertIn("~~struck~~", sym_text)
        self.assertNotIn("<u>", sym_text)
        self.assertEqual(set(sym_markers), {"underline", "bold", "strike"})

        # Also test balanced-parenthesis trailing Hindi extractor (Bug #5)
        en_1, hi_1 = self.text_extractor.split_bilingual_text("Rs. 1080 (1080 रुपये)")
        self.assertEqual(en_1, "Rs. 1080")
        self.assertEqual(hi_1, "1080 रुपये")

        en_2, hi_2 = self.text_extractor.split_bilingual_text("20 (gram) (20 (ग्राम))")
        self.assertEqual(en_2, "20 (gram)")
        self.assertEqual(hi_2, "20 (ग्राम)")

    def test_non_1_indexed_original_question_numbers_and_5_options(self) -> None:
        """
        Verify that questions numbered Q.2101..Q.2102 and questions with 5 options (A..E)
        preserve both original_question_number (2101, 2102) and normalized question_number (1, 2).
        """
        lines = [
            ReconstructedLine(1, "Q.2101 Find the missing prime number: 2, 3, 5, 7, ?", BoundingBox(1, 40, 50, 480, 65)),
            ReconstructedLine(1, "(A) 9", BoundingBox(1, 40, 75, 150, 90)),
            ReconstructedLine(1, "(B) ✓ 11", BoundingBox(1, 40, 95, 150, 110)),
            ReconstructedLine(1, "(C) 13", BoundingBox(1, 40, 115, 150, 130)),
            ReconstructedLine(1, "(D) 15", BoundingBox(1, 40, 135, 150, 150)),
            ReconstructedLine(1, "(E) 17", BoundingBox(1, 40, 155, 150, 170)),
            ReconstructedLine(1, "Q.2102 Find 10 × 10.", BoundingBox(1, 40, 190, 480, 205)),
            ReconstructedLine(1, "(A) ✓ 100", BoundingBox(1, 40, 215, 150, 230)),
            ReconstructedLine(1, "(B) 200", BoundingBox(1, 40, 235, 150, 250)),
            ReconstructedLine(1, "(C) 300", BoundingBox(1, 40, 255, 150, 270)),
            ReconstructedLine(1, "(D) 400", BoundingBox(1, 40, 275, 150, 290)),
        ]
        blocks = self.layout_analyzer.segment_lines_into_blocks(
            lines,
            initial_section=("SEC_3_QUANT", "Quantitative Aptitude", LanguageMode.BILINGUAL_EN_HI),
        )
        questions = self.question_parser.parse_blocks_into_questions(
            blocks=blocks,
            source_filename="Compilation_2025.pdf",
            source_sha256="d" * 64,
        )
        self.assertEqual(len(questions), 2)
        self.assertEqual(questions[0].question_number, 1)
        self.assertEqual(questions[0].original_question_number, 2101)
        self.assertEqual(questions[0].original_number_label, "Q.2101")
        self.assertEqual(len(questions[0].options), 5)
        self.assertEqual([o.option_id for o in questions[0].options], ["A", "B", "C", "D", "E"])

        self.assertEqual(questions[1].question_number, 2)
        self.assertEqual(questions[1].original_question_number, 2102)
        self.assertEqual(len(questions[1].options), 4)


if __name__ == "__main__":
    unittest.main()
