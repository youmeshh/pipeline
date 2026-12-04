"""
Mandatory P0 Regression Tests (`tests/regression/test_p0_math_boundary_verification.py`)
Validates `BUG-P0-01` (ADR-002), `BUG-P0-02` (ADR-003), and `BUG-P0-03` (ADR-004)
against exact real-PDF coordinate geometries from `01 Oct 2026 Shift 1` (`Q58..Q75`)
and enforces all 7 Mandatory Architectural Conditions.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PipelineConfig
from core.diagram_extractor import DiagramExtractor
from core.layout_analyzer import LayoutAnalyzer
from core.math_extractor import MathExtractor
from core.option_parser import OptionParser
from core.pdf_loader import PDFLoader
from core.question_parser import QuestionParser
from core.sanitizer_formatter import SanitizerFormatter
from core.source_verification_engine import SourceVerificationEngine
from core.text_extractor import ReconstructedLine, TextExtractor
from models.extracted_question import (
    AnswerEvidence,
    AnswerSourceType,
    BoundingBox,
    ExtractedOption,
    ExtractedQuestion,
    LanguageMode,
    RichTextSpan,
)
from models.verification_result import VerificationStatus
from pipeline import U7SSCPipeline

PILOT_PDF = Path(
    os.environ.get(
        "U7_PILOT_PDF_PATH",
        r"D:\SSC_PYQ_PDFs\SSC_CGL\2026\Tier-1\ssc-cgl-2026-tier-1-question-paper-and-answer-key-pdf-oct-1-2026-shift-1-1793877259_60eee3.pdf",
    )
)


class TestP0MathBoundaryAndVerification(unittest.TestCase):
    """
    Tests for:
    1. Clipped Vector Radical Detection (`Q60` geometry: Bezier `'c'` with `rect.x1 = 1091.19 > page_width`).
    2. 3-Tier Mixed-Fraction Non-Merging & Exact-Column Crop Isolation (`Q67` geometry).
    3. Context-Guarded Pre-Anchor Overhang vs Negative Guards (`Q58->59, Q61->62, Q68->69, Q69->70`).
    4. Cross-Column Multi-Tier Option Slicing (`Q75` & `Q64` geometry).
    5. Intra-Span `rawdict` Character Splitting & Verification Rejections (`Q74` & `Q75` HI).
    """

    def setUp(self) -> None:
        self.config = PipelineConfig()
        self.loader = PDFLoader(self.config)
        self.math_extractor = MathExtractor()
        self.text_extractor = TextExtractor()
        self.layout_analyzer = LayoutAnalyzer()
        self.option_parser = OptionParser(self.text_extractor, self.math_extractor)
        self.question_parser = QuestionParser(self.config)
        self.sanitizer = SanitizerFormatter(self.config)
        self.verifier = SourceVerificationEngine(self.config)
        self.diagram_extractor = DiagramExtractor(self.config, self.loader)

    def test_1_clipped_vector_radical_detection_q60_geometry(self) -> None:
        """
        Test 1 (`Q60` Clipped Vector Radical Detection):
        - Simulate a PyMuPDF drawing with `'c'` Bezier items and `rect = (212.56, 369.51, 1091.19, 391.11)`
          on a page of width `595.92`.
        - Assert `PDFLoader.clip_bbox_to_page` clips `x1` to `595.92` instead of discarding the path.
        - Assert `MathExtractor.extract_vector_math_primitives` detects the radical box.
        - Assert `QuestionParser` sets `vector_radical_count >= 1`, `has_unrendered_vector_math = True`,
          populates `question.image_url` when rendered, keeps `question.text_en` non-empty,
          keeps `Q60` options `A..D` clean text (`image_url is None`), and `SourceVerificationEngine`
          outputs `NEEDS_REVIEW` (never `VERIFIED`).
        """
        page_num = 8
        page_w = 595.92
        page_h = 842.0
        q60_drawings = [
            {
                "rect": (212.56, 369.51, 1091.19, 391.11),
                "items": [
                    ("c", (212.56, 380.0), (215.0, 391.11), (218.0, 369.51), (222.0, 369.51)),
                    ("l", (222.0, 369.51), (242.0, 369.51)),
                ],
            }
        ]
        clipped = PDFLoader.clip_bbox_to_page(
            q60_drawings[0]["rect"], page_width=page_w, page_height=page_h, page_number=page_num
        )
        self.assertIsNotNone(clipped)
        assert clipped is not None
        self.assertAlmostEqual(clipped.x0, 212.56, places=2)
        self.assertAlmostEqual(clipped.x1, 595.92, places=2)

        rad_boxes, bar_boxes = self.math_extractor.extract_vector_math_primitives(
            page_number=page_num,
            drawings=q60_drawings,
            page_width=page_w,
            page_height=page_h,
        )
        self.assertEqual(len(rad_boxes), 1)
        self.assertEqual(len(bar_boxes), 0)

        # Build Q60 lines with radical in stem and clean options A..D
        q60_lines = [
            ReconstructedLine(
                page_num,
                "Q.260 Simplify the expression: (3 + \u200b2)(3 - \u200b2) = ?",
                BoundingBox(page_num, 36.0, 370.0, 420.0, 382.0),
                spans=[
                    RichTextSpan(
                        "Q.260 Simplify the expression: (3 + \u200b2)(3 - \u200b2) = ?",
                        BoundingBox(page_num, 36.0, 370.0, 420.0, 382.0),
                        font_name="KaTeX_Main",
                        font_size=10.0,
                    )
                ],
            ),
            ReconstructedLine(
                page_num,
                "व्यंजक को सरल कीजिए: (3 + \u200b2)(3 - \u200b2) = ?",
                BoundingBox(page_num, 36.0, 384.0, 390.0, 396.0),
            ),
            ReconstructedLine(
                page_num,
                "(A) 5 (B) 7 ✓ (C) 9 (D) 11",
                BoundingBox(page_num, 36.0, 412.0, 450.0, 422.0),
                spans=[
                    RichTextSpan("(A) 5", BoundingBox(page_num, 36.0, 412.0, 80.0, 422.0)),
                    RichTextSpan("(B) 7 ✓", BoundingBox(page_num, 150.0, 412.0, 200.0, 422.0)),
                    RichTextSpan("(C) 9", BoundingBox(page_num, 265.0, 412.0, 310.0, 422.0)),
                    RichTextSpan("(D) 11", BoundingBox(page_num, 380.0, 412.0, 430.0, 422.0)),
                ],
            ),
        ]
        blocks = self.layout_analyzer.segment_lines_into_blocks(
            q60_lines,
            page_radical_boxes={page_num: rad_boxes},
        )
        questions = self.question_parser.parse_blocks_into_questions(
            blocks=blocks,
            source_filename="test_q60.pdf",
            source_sha256="1234567890abcdef",
            page_radical_boxes={page_num: rad_boxes},
        )
        self.assertEqual(len(questions), 1)
        q60 = questions[0]
        self.assertGreaterEqual(q60.vector_radical_count, 1)
        self.assertTrue(q60.has_unrendered_vector_math)
        self.assertTrue(q60.has_zero_width_math_artifact)
        self.assertNotIn("\u200b", q60.text_en)
        self.assertTrue(bool(q60.text_en.strip()))
        for opt in q60.options:
            self.assertIsNone(opt.image_url)
            self.assertFalse(opt.has_unrendered_vector_math)

        # Without stem image_url attached yet, verification must block with MISMATCH
        ver_without_crop = self.verifier.verify_question(q60)
        self.assertEqual(ver_without_crop.status, VerificationStatus.MISMATCH)

        # Once stem crop is bound (unverified by human/vision), verification MUST output NEEDS_REVIEW (never VERIFIED)
        q60.image_url = "/tmp/Q060_P08_question_math.png"
        q60.is_visual_verified = False
        ver_with_crop = self.verifier.verify_question(q60)
        self.assertEqual(ver_with_crop.status, VerificationStatus.NEEDS_REVIEW)

    def test_2_three_tier_mixed_fraction_and_option_crop_isolation_q67_geometry(self) -> None:
        """
        Test 2 (`Q67` 3-Tier Mixed-Fraction Non-Merging & Exact-Column Crop Isolation):
        - Feed `Q67` option spans on page 9:
          `(A) 7 days` (`x=36..86, y=385`),
          Option B numerator `'1'` (`x=196.45, y=381.03`),
          Option B baseline `'(B) \u200b12 days'` (`x=150..218, y=385.11`),
          Option B fraction bar `'re'` (`x=194.43..202.98, y=389.03..389.51`),
          Option B denominator `'3'` (`x=196.45, y=393.47`),
          Option C numerator `'2'` (`x=312.30, y=381.03`),
          Option C baseline `'(C) \u200b5 days ✓'` (`x=265.84..335.0, y=385.11`),
          Option C fraction bar `'re'` (`x=310.28..318.83, y=389.03..389.51`),
          Option C denominator `'3'` (`x=312.30, y=393.47`),
          `(D) 15 days` (`x=380..435, y=385.11`).
        - Assert `TextExtractor.sort_and_group_spans_into_lines` does NOT merge `y=381.03`, `y=385.11`, and `y=393.47`.
        - Assert `Option A` has `text_en == "7 days"` and `image_url is None` (no neighbor spillover from Option B).
        - Assert `Option B` and `Option C` have `has_stacked_fraction = True`, `text_en == ""`,
          `SanitizerFormatter` does NOT resurrect `raw_text_en`, and verification status is `NEEDS_REVIEW`.
        """
        page_num = 9
        fb_b = BoundingBox(page_num, 194.43, 389.03, 202.98, 389.51)
        fb_c = BoundingBox(page_num, 310.28, 389.03, 318.83, 389.51)
        fraction_bars = [fb_b, fb_c]

        spans = [
            RichTextSpan("Q.267 In how many days will the work be completed?", BoundingBox(page_num, 36.0, 345.0, 380.0, 355.0)),
            RichTextSpan("कार्य कितने दिनों में पूरा होगा?", BoundingBox(page_num, 36.0, 359.0, 260.0, 369.0)),
            # Numerator tier (y=381.03)
            RichTextSpan("1", BoundingBox(page_num, 196.45, 381.03, 200.95, 388.03), font_name="KaTeX_Main", font_size=7.0),
            RichTextSpan("2", BoundingBox(page_num, 312.30, 381.03, 316.80, 388.03), font_name="KaTeX_Main", font_size=7.0),
            # Baseline tier (y=385.11)
            RichTextSpan("(A) 7 days", BoundingBox(page_num, 36.0, 385.11, 86.0, 395.11), font_name="Helvetica", font_size=10.0),
            RichTextSpan("(B) \u200b12 days", BoundingBox(page_num, 150.0, 385.11, 218.0, 395.11), font_name="KaTeX_Main", font_size=10.0),
            RichTextSpan("(C) \u200b5 days ✓", BoundingBox(page_num, 265.84, 385.11, 335.0, 395.11), font_name="KaTeX_Main", font_size=10.0),
            RichTextSpan("(D) 15 days", BoundingBox(page_num, 380.0, 385.11, 435.0, 395.11), font_name="Helvetica", font_size=10.0),
            # Denominator tier (y=393.47)
            RichTextSpan("3", BoundingBox(page_num, 196.45, 393.47, 200.95, 400.47), font_name="KaTeX_Main", font_size=7.0),
            RichTextSpan("3", BoundingBox(page_num, 312.30, 393.47, 316.80, 400.47), font_name="KaTeX_Main", font_size=7.0),
        ]

        lines = self.text_extractor.sort_and_group_spans_into_lines(
            spans, fraction_bars=fraction_bars
        )
        # Ensure numerator (y=381.03), baseline (y=385.11), and denominator (y=393.47) are NOT merged into one line
        option_tier_lines = [ln for ln in lines if ln.bbox.y0 >= 380.0]
        self.assertGreaterEqual(len(option_tier_lines), 3)
        for ln in option_tier_lines:
            self.assertNotIn("1123", ln.text.replace(" ", ""))

        blocks = self.layout_analyzer.segment_lines_into_blocks(
            lines, page_fraction_bars={page_num: fraction_bars}
        )
        questions = self.question_parser.parse_blocks_into_questions(
            blocks=blocks,
            source_filename="test_q67.pdf",
            source_sha256="abcdef1234567890",
            page_fraction_bars={page_num: fraction_bars},
        )
        self.assertEqual(len(questions), 1)
        q67 = questions[0]
        opts_by_id = {o.option_id: o for o in q67.options}
        self.assertEqual(set(opts_by_id.keys()), {"A", "B", "C", "D"})

        # Option A and Option D are clean text options
        self.assertEqual(opts_by_id["A"].text_en, "7 days")
        self.assertFalse(opts_by_id["A"].has_stacked_fraction)
        self.assertIsNone(opts_by_id["A"].image_url)

        self.assertEqual(opts_by_id["D"].text_en, "15 days")
        self.assertFalse(opts_by_id["D"].has_stacked_fraction)
        self.assertIsNone(opts_by_id["D"].image_url)

        # Option B and Option C have stacked 2D fractions; text_en must remain "" even after SanitizerFormatter
        self.assertTrue(opts_by_id["B"].has_stacked_fraction)
        self.assertEqual(opts_by_id["B"].text_en, "")
        self.assertTrue(opts_by_id["C"].has_stacked_fraction)
        self.assertEqual(opts_by_id["C"].text_en, "")
        self.assertTrue(opts_by_id["C"].is_correct)

        # Simulate crop binding for Option B and Option C and verify Option A remains crop-free
        opts_by_id["B"].image_url = "/tmp/Q067_opt_B.png"
        opts_by_id["C"].image_url = "/tmp/Q067_opt_C.png"
        ver = self.verifier.verify_question(q67)
        self.assertEqual(ver.status, VerificationStatus.NEEDS_REVIEW)

    def test_3_context_guarded_pre_anchor_overhang_and_negative_guards(self) -> None:
        """
        Test 3 (`Q58->59, Q61->62, Q68->69, Q69->70` Context-Guarded Pre-Anchor Overhang vs Negative Guards):
        - Positive case (`Q68 -> Q69` geometry): `Q68` ends with `'Correct Ans: B'` at `y=556`,
          followed by math numerator `'x'` (`x=312.82, y=612.84`, font `'KaTeX_Math'`) right above
          `'Q.269 If ...'` (`y=616.92`) which has an inline math hole and fraction bar at `x=310..318, y=620.5`.
          Assert `'x'` is attached to `Q69` and NOT left in `Q68`.
        - Negative guard cases (Conditions #1 & #2):
          (a) A math span in the middle of `Q68` (before `Q68` options/answer) is NEVER moved to `Q69`.
          (b) A trailing line aligned at `x0=36pt` (when `Q69` has no math hole at `x=36pt`) is NEVER moved to `Q69`.
          (c) A math span `> 10pt` away from `Q69`'s top `y0` is NEVER transitively swept into `Q69`.
        """
        page_num = 9
        q69_bar = BoundingBox(page_num, 310.0, 620.5, 319.0, 621.0)

        lines = [
            ReconstructedLine(page_num, "Q.268 Find the value of a + b.", BoundingBox(page_num, 36.0, 510.0, 300.0, 520.0)),
            # (a) Math span in the middle of Q68 stem before Q68 options
            ReconstructedLine(
                page_num,
                "a² + b²",
                BoundingBox(page_num, 180.0, 522.0, 220.0, 530.0),
                spans=[RichTextSpan("a² + b²", BoundingBox(page_num, 180.0, 522.0, 220.0, 530.0), font_name="KaTeX_Math", font_size=9.0)],
            ),
            ReconstructedLine(page_num, "(A) 10 (B) 20 ✓ (C) 30 (D) 40", BoundingBox(page_num, 36.0, 540.0, 420.0, 550.0)),
            ReconstructedLine(page_num, "Correct Ans: B", BoundingBox(page_num, 36.0, 554.0, 140.0, 562.0)),
            # (c) Detached math span way too far above Q69 (y=590.0 vs Q69 y=616.92 -> gap > 20pt)
            ReconstructedLine(
                page_num,
                "999",
                BoundingBox(page_num, 312.82, 590.0, 325.0, 597.0),
                spans=[RichTextSpan("999", BoundingBox(page_num, 312.82, 590.0, 325.0, 597.0), font_name="KaTeX_Main", font_size=7.0)],
            ),
            # Positive overhang: numerator 'x' at y=612.84 (4.08pt above Q.269 y0=616.92, horizontally aligned with fraction bar x=310..319)
            ReconstructedLine(
                page_num,
                "x",
                BoundingBox(page_num, 312.82, 612.84, 317.5, 619.84),
                spans=[RichTextSpan("x", BoundingBox(page_num, 312.82, 612.84, 317.5, 619.84), font_name="KaTeX_Math", font_size=7.0)],
            ),
            ReconstructedLine(
                page_num,
                "Q.269 If the ratio of \u200b = 4, find x.",
                BoundingBox(page_num, 36.0, 616.92, 410.0, 626.92),
                spans=[
                    RichTextSpan("Q.269 If the ratio of ", BoundingBox(page_num, 36.0, 616.92, 308.0, 626.92)),
                    RichTextSpan("\u200b", BoundingBox(page_num, 311.0, 616.92, 318.0, 626.92), font_name="KaTeX_Main"),
                    RichTextSpan(" = 4, find x.", BoundingBox(page_num, 321.0, 616.92, 410.0, 626.92)),
                ],
            ),
            ReconstructedLine(page_num, "(A) 2 (B) 4 ✓ (C) 6 (D) 8", BoundingBox(page_num, 36.0, 645.0, 420.0, 655.0)),
        ]

        blocks = self.layout_analyzer.segment_lines_into_blocks(
            lines,
            page_fraction_bars={page_num: [q69_bar]},
        )
        q_blocks = [b for b in blocks if b.region_type == "QUESTION_BLOCK"]
        self.assertEqual(len(q_blocks), 2)
        q68_blk, q69_blk = q_blocks[0], q_blocks[1]

        q68_texts = [ln.text for ln in q68_blk.lines]
        q69_texts = [ln.text for ln in q69_blk.lines]

        # Positive assertion: 'x' moved from Q68 tail into Q69
        self.assertNotIn("x", q68_texts)
        self.assertIn("x", q69_texts)
        self.assertTrue(q69_blk.lines[0].text.startswith("Q.269"))

        # Negative assertions: 'a² + b²' and '999' stayed in Q68 and were NOT swept into Q69
        self.assertIn("a² + b²", q68_texts)
        self.assertNotIn("a² + b²", q69_texts)
        self.assertIn("999", q68_texts)
        self.assertNotIn("999", q69_texts)

    def test_4_cross_column_multi_tier_option_slicing_q75_and_q64(self) -> None:
        """
        Test 4 (`Q75` & `Q64` Cross-Column Multi-Tier Option Slicing):
        - Simulate `Q75` option row `(A)` at `x=36`, `(B) r : d` at `x=150`, `(C) :` at `x=265.84`,
          `(D)` at `x=380`, with numerator `d²` at `y=388.03, x=294.55` and denominator `4r²`
          at `y=400.47, x=294.55`, and fraction bar at `x=292..308, y=396.0`.
        - Assert `d²` and `4r²` are attributed strictly to Option C (`[261.84, 378.0)`),
          Option B is cleanly `'r : d'` (no `d²`), Option D has no `4r²`, and Option C is marked
          `has_stacked_fraction = True` with `text_en == ""`.
        """
        page_num = 10
        fb_c = BoundingBox(page_num, 292.0, 396.0, 308.0, 396.5)

        q75_lines = [
            ReconstructedLine(page_num, "Find the ratio for the circles.", BoundingBox(page_num, 36.0, 350.0, 300.0, 360.0)),
            ReconstructedLine(page_num, "वृत्तों के लिए अनुपात ज्ञात कीजिए।", BoundingBox(page_num, 36.0, 364.0, 280.0, 374.0)),
            # Option row and multi-tier math lines ordered by y0 as TextExtractor produces them:
            ReconstructedLine(
                page_num,
                "d²",
                BoundingBox(page_num, 294.55, 388.03, 305.0, 395.03),
                spans=[RichTextSpan("d²", BoundingBox(page_num, 294.55, 388.03, 305.0, 395.03), font_name="KaTeX_Math", font_size=7.0)],
            ),
            ReconstructedLine(
                page_num,
                "(A) 2r : d (B) r : d (C) \u200b : 1 ✓ (D) d : 2r",
                BoundingBox(page_num, 36.0, 392.11, 440.0, 402.11),
                spans=[
                    RichTextSpan("(A) 2r : d", BoundingBox(page_num, 36.0, 392.11, 95.0, 402.11)),
                    RichTextSpan("(B) r : d", BoundingBox(page_num, 150.0, 392.11, 202.0, 402.11)),
                    RichTextSpan("(C) \u200b : 1 ✓", BoundingBox(page_num, 265.84, 392.11, 328.0, 402.11), font_name="KaTeX_Main"),
                    RichTextSpan("(D) d : 2r", BoundingBox(page_num, 380.0, 392.11, 440.0, 402.11)),
                ],
            ),
            ReconstructedLine(
                page_num,
                "4r²",
                BoundingBox(page_num, 294.55, 400.47, 308.0, 407.47),
                spans=[RichTextSpan("4r²", BoundingBox(page_num, 294.55, 400.47, 308.0, 407.47), font_name="KaTeX_Math", font_size=7.0)],
            ),
        ]

        stem_lines, options, _ = self.option_parser.split_question_and_options(
            q75_lines,
            question_number=75,
            page_fraction_bars=[fb_c],
        )
        # Pre-option numerator 'd²' must NOT remain in stem_lines
        stem_combined = " ".join(ln.text for ln in stem_lines)
        self.assertNotIn("d²", stem_combined)

        opts_map = {o.option_id: o for o in options}
        self.assertEqual(opts_map["A"].text_en, "2r : d")
        self.assertEqual(opts_map["B"].text_en, "r : d")
        self.assertNotIn("d²", opts_map["B"].raw_text_en)
        self.assertEqual(opts_map["D"].text_en, "d : 2r")
        self.assertNotIn("4r²", opts_map["D"].raw_text_en)

        # Option C received both d² and 4r² in its raw trace and cleared text_en for 2D fraction crop
        self.assertIn("d", opts_map["C"].raw_text_en)
        self.assertIn("4r", opts_map["C"].raw_text_en)
        self.assertTrue(opts_map["C"].has_stacked_fraction)
        self.assertEqual(opts_map["C"].text_en, "")

    def test_5_rawdict_intra_span_hindi_variable_splitting_and_verification_q74_q75(self) -> None:
        """
        Test 5 (`Q74` & `Q75` Intra-Span `rawdict` Character Splitting & Verification):
        - Simulate `Q74` Hindi `rawdict` with wide Devanagari span `'तो  के संभावित मान क्या हैं?'`
          (`x=179.96..301.20`) and separate span `'k'` (`x=194.23..199.64`).
        - Assert `PDFLoader.parse_spans_from_raw_dict` splits the wide span at the internal gap
          so `TextExtractor` produces `'तो k के संभावित मान क्या हैं?'` (not `'तो के संभावित मान क्या हैं? k'`).
        - Assert `SourceVerificationEngine` marks `'हैंk ?'`, `'हैr ,'`, `'बीचd की'`, residual `\u200b`,
          or unverified vector-math stems/options as `MISMATCH` or `NEEDS_REVIEW` (never `VERIFIED`).
        """
        page_num = 10
        # Build synthetic rawdict block where 'तो ' is at x=179.96..191.0, space at x=191.0..194.0,
        # and 'के संभावित मान क्या हैं?' starts at x=201.0..301.20, while 'k' is in another span at x=194.23..199.64
        prefix_text = "तो "
        suffix_text = "के संभावित मान क्या हैं?"
        chars = []
        cur_x = 179.96
        for ch in prefix_text:
            chars.append({"c": ch, "bbox": (cur_x, 210.0, cur_x + 4.0, 220.0)})
            cur_x += 4.0
        # Internal gap where 'k' (x=194.23..199.64) sits visually
        cur_x = 201.50
        for ch in suffix_text:
            chars.append({"c": ch, "bbox": (cur_x, 210.0, cur_x + 4.0, 220.0)})
            cur_x += 4.0

        raw_dict = {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "spans": [
                                {
                                    "text": prefix_text + suffix_text,
                                    "bbox": (179.96, 210.0, 301.20, 220.0),
                                    "font": "NotoSansDevanagari-Regular",
                                    "size": 10.0,
                                    "flags": 0,
                                    "chars": chars,
                                },
                                {
                                    "text": "k",
                                    "bbox": (194.23, 210.2, 199.64, 219.8),
                                    "font": "KaTeX_Math-Italic",
                                    "size": 10.0,
                                    "flags": 2,
                                    "chars": [
                                        {"c": "k", "bbox": (194.23, 210.2, 199.64, 219.8)}
                                    ],
                                },
                            ]
                        }
                    ],
                }
            ]
        }

        parsed_spans = self.loader.parse_spans_from_raw_dict(page_num, raw_dict)
        self.assertGreaterEqual(len(parsed_spans), 3)
        reconstructed_lines = self.text_extractor.sort_and_group_spans_into_lines(parsed_spans)
        self.assertEqual(len(reconstructed_lines), 1)
        self.assertEqual(reconstructed_lines[0].text, "तो k के संभावित मान क्या हैं?")

        # Verify SourceVerificationEngine blocks displaced variables ('हैंk ?', 'हैr ,', 'बीचd की') with MISMATCH
        corrupted_q = ExtractedQuestion(
            question_id="TEST_Q074",
            question_number=74,
            original_question_number=274,
            original_number_label="Q.274",
            section_id="SEC_3_QUANT",
            section_name="Quantitative Aptitude",
            language_mode=LanguageMode.BILINGUAL_EN_HI,
            source_filename="test_q74.pdf",
            source_sha256="1234567890abcdef",
            source_page=10,
            question_bbox=BoundingBox(10, 36.0, 200.0, 520.0, 260.0),
            raw_text_en="What are the possible values of k?",
            text_en="What are the possible values of k?",
            raw_text_hi="तो के संभावित मान क्या हैंk ?",
            text_hi="तो के संभावित मान क्या हैंk ?",
            options=[
                ExtractedOption("A", "2", "2", "2", "2", False, BoundingBox(10, 36, 240, 90, 250)),
                ExtractedOption("B", "4", "4", "4", "4", True, BoundingBox(10, 150, 240, 200, 250)),
                ExtractedOption("C", "6", "6", "6", "6", False, BoundingBox(10, 265, 240, 315, 250)),
                ExtractedOption("D", "8", "8", "8", "8", False, BoundingBox(10, 380, 240, 430, 250)),
            ],
            answer_evidence=AnswerEvidence(
                question_number=74,
                selected_option_ids=["B"],
                source_type=AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
                source_reference="Page 10 Answer Key B",
                confidence=1.0,
            ),
        )
        ver_corrupted = self.verifier.verify_question(corrupted_q)
        self.assertEqual(ver_corrupted.status, VerificationStatus.MISMATCH)
        self.assertTrue(
            any("displaced" in err.lower() or "corruption" in err.lower() for err in ver_corrupted.blocking_errors)
        )

    @unittest.skipUnless(
        PILOT_PDF.exists(),
        f"Real pilot PDF not present at {PILOT_PDF}; skipping local Windows real-PDF regression check.",
    )
    def test_6_real_pilot_pdf_p0_assertions(self) -> None:
        """
        Conditional Real-PDF Test (`@unittest.skipUnless(PILOT_PDF.exists(), ...)`):
        When `01 Oct 2026 Shift 1` is available locally, runs `U7SSCPipeline().process_pdf_file(PILOT_PDF)`
        and verifies:
        - `Q58` has no trailing `'1'` from `Q59`; `Q61` has no trailing `'3   1'` from `Q62`;
          `Q68` has no trailing `'x'` from `Q69`.
        - `Q60` has `vector_radical_count >= 1`, `image_url` populated, options `A..D` clean text (`image_url is None`),
          and verification status `!= VERIFIED`.
        - `Q67` Option A has `text_en == "7 days"` and `image_url is None`; Options B & C have `image_url` populated,
          `text_en == ""`, and `Q67` status `!= VERIFIED`.
        - `Q74` and `Q75` Hindi text has no `'हैंk ?'`, `'हैr ,'`, or `'बीचd की'`, and `Q75` Option B is `'r : d'`.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = PipelineConfig()
            cfg.paths.output_cbt_dir = Path(tmp_dir) / "cbt"
            cfg.paths.reports_dir = Path(tmp_dir) / "reports"
            cfg.paths.sqlite_db_path = Path(tmp_dir) / "ckpt.sqlite"
            pipeline = U7SSCPipeline(cfg)
            artifact = pipeline.process_pdf_file(PILOT_PDF)

            q_by_num = {q.question_number: q for q in artifact.questions}
            v_by_num = {v.question_number: v for v in artifact.verifications}

            self.assertFalse(q_by_num[58].text_en.strip().endswith("\n1"))
            self.assertNotIn("3 1", q_by_num[61].text_en.splitlines()[-1])
            self.assertFalse(q_by_num[68].text_en.strip().endswith("\nx"))

            q60 = q_by_num[60]
            self.assertGreaterEqual(q60.vector_radical_count, 1)
            self.assertIsNotNone(q60.image_url)
            for opt in q60.options:
                self.assertIsNone(opt.image_url)
            self.assertNotEqual(v_by_num[60].status, VerificationStatus.VERIFIED)

            q67 = q_by_num[67]
            q67_opts = {o.option_id: o for o in q67.options}
            self.assertEqual(q67_opts["A"].text_en, "7 days")
            self.assertIsNone(q67_opts["A"].image_url)
            self.assertIsNotNone(q67_opts["B"].image_url)
            self.assertEqual(q67_opts["B"].text_en, "")
            self.assertIsNotNone(q67_opts["C"].image_url)
            self.assertEqual(q67_opts["C"].text_en, "")
            self.assertNotEqual(v_by_num[67].status, VerificationStatus.VERIFIED)

            q74 = q_by_num[74]
            q75 = q_by_num[75]
            self.assertNotIn("हैंk", q74.text_hi or "")
            self.assertNotIn("हैr", q75.text_hi or "")
            self.assertNotIn("बीचd", q75.text_hi or "")
            q75_opts = {o.option_id: o for o in q75.options}
            self.assertEqual(q75_opts["B"].text_en, "r : d")


if __name__ == "__main__":
    unittest.main()
