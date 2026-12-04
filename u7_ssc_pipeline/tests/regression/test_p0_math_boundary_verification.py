"""
Mandatory P0 & P1 Regression Tests (`tests/regression/test_p0_math_boundary_verification.py`)
Validates `ADR-002 Revision 2` (`BUG-P1-04`: Geometric Math-to-Unicode Reconstruction + Diagram-Only `imageUrl`),
`ADR-003` (`BUG-P0-02`), `ADR-004` (`BUG-P0-03`), `ADR-005` (`BUG-P1-01`: `Q5` `(केवल 2)` option split),
`ADR-006` (`BUG-P1-02`: Style-run coalescing + boundary whitespace preservation), and
`ADR-007` (`BUG-P1-03`: Zero false underline warnings on fill-in-the-blanks `Q81, Q83`)
against exact real-PDF coordinate geometries from `01 Oct 2026 Shift 1`.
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
from core.rich_text_detector import RichTextDetector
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
    1. Clipped Vector Radical Detection & Pure-Unicode Collapse (`Q60` geometry: Bezier `'c'` with `rect.x1 = 1091.19 > page_width`).
    2. 3-Tier Mixed-Fraction Pure-Unicode Collapse & Fallback Isolation (`Q67` geometry).
    3. Context-Guarded Pre-Anchor Overhang vs Negative Guards (`Q58->59, Q61->62, Q68->69, Q69->70`).
    4. Cross-Column Multi-Tier Option Slicing & Radical-Over-Fraction Collapse (`Q75` & `Q64` geometry).
    5. Intra-Span `rawdict` Character Splitting & Verification Rejections (`Q74` & `Q75` HI).
    6. P1 Stabilization (`BUG-P1-01` `Q5` `(केवल 2)`, `BUG-P1-02` Rich-Text Coalescing & Spacing, `BUG-P1-03` `Q81/Q83` Fill-in-the-blank Underline Check, `BUG-P1-04` `Q59/Q64/Q68/Q69/Q70` Pure Unicode Math).
    """

    def setUp(self) -> None:
        self.config = PipelineConfig()
        self.loader = PDFLoader(self.config)
        self.math_extractor = MathExtractor()
        self.text_extractor = TextExtractor()
        self.layout_analyzer = LayoutAnalyzer()
        self.option_parser = OptionParser(self.text_extractor, self.math_extractor)
        self.question_parser = QuestionParser(self.config)
        self.rich_detector = RichTextDetector()
        self.sanitizer = SanitizerFormatter(self.config)
        self.verifier = SourceVerificationEngine(self.config)
        self.diagram_extractor = DiagramExtractor(self.config, self.loader)

    def test_1_clipped_vector_radical_detection_and_pure_unicode_q60_geometry(self) -> None:
        """
        Test 1 (`Q60` Clipped Vector Radical Detection & `ADR-002 Revision 2` Pure-Unicode Collapse):
        - Simulate a PyMuPDF drawing with `'c'` Bezier items and `rect = (212.56, 369.51, 1091.19, 391.11)`
          on a page of width `595.92`.
        - Assert `PDFLoader.clip_bbox_to_page` clips `x1` to `595.92` instead of discarding the path.
        - Assert `MathExtractor.extract_vector_math_primitives` detects the radical box.
        - Assert `TextExtractor.sort_and_group_spans_into_lines` with `radical_boxes` collapses
          the radical directly into `√0.09` with `unconsumed_rads == []`, `image_url is None`, and
          `VERIFIED` status.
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

        # Build Q60 spans with radicand '0.09' inside the clipped radical box (x=212.56..595.92, y=369.51..391.11)
        q60_spans = [
            RichTextSpan(
                "Q.260 Simplify the expression: 1.2 × 2.5 + ",
                BoundingBox(page_num, 36.0, 372.0, 211.0, 382.0),
                font_name="Helvetica",
                font_size=10.0,
            ),
            RichTextSpan(
                "\u200b",
                BoundingBox(page_num, 212.5, 372.0, 213.0, 382.0),
                font_name="KaTeX_Main",
                font_size=10.0,
            ),
            RichTextSpan(
                "0.09",
                BoundingBox(page_num, 220.0, 372.0, 240.0, 382.0),
                font_name="KaTeX_Main",
                font_size=10.0,
            ),
            RichTextSpan(
                "व्यंजक को सरल कीजिए: 1.2 × 2.5 + √0.09",
                BoundingBox(page_num, 36.0, 394.0, 310.0, 404.0),
                font_name="NotoSansDevanagari",
                font_size=10.0,
            ),
            RichTextSpan("(A) 3.1", BoundingBox(page_num, 36.0, 412.0, 80.0, 422.0)),
            RichTextSpan("(B) 3.3 ✓", BoundingBox(page_num, 150.0, 412.0, 200.0, 422.0)),
            RichTextSpan("(C) 3.5", BoundingBox(page_num, 265.0, 412.0, 310.0, 422.0)),
            RichTextSpan("(D) 3.7", BoundingBox(page_num, 380.0, 412.0, 430.0, 422.0)),
        ]
        q60_lines = self.text_extractor.sort_and_group_spans_into_lines(
            q60_spans,
            radical_boxes=rad_boxes,
            math_extractor=self.math_extractor,
        )
        collapse_meta = self.text_extractor.last_collapse_metadata.get(page_num, {})
        unconsumed_rads = collapse_meta.get("unconsumed_rads", [])
        self.assertEqual(len(unconsumed_rads), 0)

        blocks = self.layout_analyzer.segment_lines_into_blocks(
            q60_lines,
            page_radical_boxes={page_num: unconsumed_rads},
        )
        questions = self.question_parser.parse_blocks_into_questions(
            blocks=blocks,
            source_filename="test_q60.pdf",
            source_sha256="1234567890abcdef",
            page_radical_boxes={page_num: unconsumed_rads},
        )
        self.assertEqual(len(questions), 1)
        q60 = self.sanitizer.enforce_question_governance(questions[0])
        self.assertIn("√0.09", q60.text_en)
        self.assertFalse(q60.has_unrendered_vector_math)
        self.assertIsNone(q60.image_url)
        for opt in q60.options:
            self.assertIsNone(opt.image_url)
            self.assertFalse(opt.has_unrendered_vector_math)

        ver = self.verifier.verify_question(q60)
        self.assertEqual(ver.status, VerificationStatus.VERIFIED)

    def test_2_three_tier_mixed_fraction_pure_unicode_collapse_q67_geometry(self) -> None:
        """
        Test 2 (`Q67` 3-Tier Mixed-Fraction Pure-Unicode Collapse — `ADR-002 Revision 2`):
        - Feed `Q67` option spans on page 9 with Prepp Type3 split option markers `['(', 'A', ')']..['(', 'D', ')']`
          and mixed fractions `11 2/3 days` and `14 3/5 days` (or `12 1/3 days`, `5 2/3 days`):
        - Assert `TextExtractor.sort_and_group_spans_into_lines` with `fraction_bars` collapses
          the 3-tier mixed fractions directly into baseline Pure Unicode (`"11 2/3 days"`, `"14 3/5 days"`),
          with `unconsumed_bars == []`, `has_stacked_fraction == False`, `image_url is None` on all options,
          and `VERIFIED` status.
        """
        page_num = 9
        fb_b = BoundingBox(page_num, 194.43, 389.03, 202.98, 389.51)
        fb_c = BoundingBox(page_num, 310.28, 389.03, 318.83, 389.51)
        fraction_bars = [fb_b, fb_c]

        type3_spans = [
            RichTextSpan("Q.267 In how many days will the work be completed?", BoundingBox(page_num, 36.0, 345.0, 380.0, 355.0)),
            RichTextSpan("कार्य कितने दिनों में पूरा होगा?", BoundingBox(page_num, 36.0, 359.0, 260.0, 369.0)),
            # Numerator tier (y=381.03)
            RichTextSpan("2", BoundingBox(page_num, 196.45, 381.03, 200.95, 388.03), font_name="KaTeX_Main", font_size=7.0),
            RichTextSpan("3", BoundingBox(page_num, 312.30, 381.03, 316.80, 388.03), font_name="KaTeX_Main", font_size=7.0),
            # Baseline tier (y=385.11) with split Type3 option markers and split 'Correct Ans:'
            RichTextSpan("(", BoundingBox(page_num, 36.0, 385.11, 39.5, 395.11), font_name="Type3", font_size=10.0),
            RichTextSpan("A", BoundingBox(page_num, 39.5, 385.11, 46.5, 395.11), font_name="Type3", font_size=10.0),
            RichTextSpan(")", BoundingBox(page_num, 46.5, 385.11, 50.0, 395.11), font_name="Type3", font_size=10.0),
            RichTextSpan("7 days", BoundingBox(page_num, 53.0, 385.11, 86.0, 395.11), font_name="Helvetica", font_size=10.0),
            RichTextSpan("(", BoundingBox(page_num, 143.86, 385.11, 147.36, 395.11), font_name="Type3", font_size=10.0),
            RichTextSpan("B", BoundingBox(page_num, 147.36, 385.11, 154.36, 395.11), font_name="Type3", font_size=10.0),
            RichTextSpan(")", BoundingBox(page_num, 154.36, 385.11, 157.86, 395.11), font_name="Type3", font_size=10.0),
            RichTextSpan("11", BoundingBox(page_num, 180.0, 385.11, 193.0, 395.11), font_name="KaTeX_Main", font_size=10.0),
            RichTextSpan("days", BoundingBox(page_num, 205.0, 385.11, 228.0, 395.11), font_name="Helvetica", font_size=10.0),
            RichTextSpan("(", BoundingBox(page_num, 265.84, 388.6, 269.34, 398.6), font_name="Type3", font_size=10.0),
            RichTextSpan("C", BoundingBox(page_num, 269.34, 388.6, 276.34, 398.6), font_name="Type3", font_size=10.0),
            RichTextSpan(")", BoundingBox(page_num, 276.34, 388.6, 279.84, 398.6), font_name="Type3", font_size=10.0),
            RichTextSpan("14", BoundingBox(page_num, 297.0, 385.11, 309.0, 395.11), font_name="KaTeX_Main", font_size=10.0),
            RichTextSpan("days", BoundingBox(page_num, 321.0, 385.11, 344.0, 395.11), font_name="Helvetica", font_size=10.0),
            RichTextSpan("(", BoundingBox(page_num, 380.0, 385.11, 383.5, 395.11), font_name="Type3", font_size=10.0),
            RichTextSpan("D", BoundingBox(page_num, 383.5, 385.11, 390.5, 395.11), font_name="Type3", font_size=10.0),
            RichTextSpan(")", BoundingBox(page_num, 390.5, 385.11, 394.0, 395.11), font_name="Type3", font_size=10.0),
            RichTextSpan("15 days", BoundingBox(page_num, 397.0, 385.11, 435.0, 395.11), font_name="Helvetica", font_size=10.0),
            RichTextSpan("Correct Ans:", BoundingBox(page_num, 462.0, 385.11, 515.0, 395.11), font_name="Helvetica", font_size=10.0),
            RichTextSpan("C", BoundingBox(page_num, 520.0, 388.6, 528.0, 398.6), font_name="Helvetica-Bold", font_size=10.0),
            # Denominator tier (y=393.47)
            RichTextSpan("3", BoundingBox(page_num, 196.45, 393.47, 200.95, 400.47), font_name="KaTeX_Main", font_size=7.0),
            RichTextSpan("5", BoundingBox(page_num, 312.30, 393.47, 316.80, 400.47), font_name="KaTeX_Main", font_size=7.0),
        ]
        t3_lines = self.text_extractor.sort_and_group_spans_into_lines(
            type3_spans,
            fraction_bars=fraction_bars,
            math_extractor=self.math_extractor,
        )
        collapse_meta = self.text_extractor.last_collapse_metadata.get(page_num, {})
        unconsumed_bars = collapse_meta.get("unconsumed_bars", [])
        self.assertEqual(len(unconsumed_bars), 0)

        t3_blocks = self.layout_analyzer.segment_lines_into_blocks(
            t3_lines, page_fraction_bars={page_num: unconsumed_bars}
        )
        t3_questions = self.question_parser.parse_blocks_into_questions(
            blocks=t3_blocks,
            source_filename="test_q67_type3.pdf",
            source_sha256="abcdef1234567890",
            page_fraction_bars={page_num: unconsumed_bars},
        )
        self.assertEqual(len(t3_questions), 1)
        q67_t3 = self.sanitizer.enforce_question_governance(t3_questions[0])
        t3_opts = {o.option_id: o for o in q67_t3.options}
        self.assertEqual(list(t3_opts.keys()), ["A", "B", "C", "D"])
        self.assertEqual(t3_opts["A"].text_en, "7 days")
        self.assertEqual(t3_opts["B"].text_en, "11 2/3 days")
        self.assertEqual(t3_opts["C"].text_en, "14 3/5 days")
        self.assertEqual(t3_opts["D"].text_en, "15 days")
        self.assertTrue(t3_opts["C"].is_correct)
        for opt in q67_t3.options:
            self.assertFalse(opt.has_stacked_fraction)
            self.assertFalse(opt.has_unrendered_vector_math)
            self.assertIsNone(opt.image_url)

        ver = self.verifier.verify_question(q67_t3)
        self.assertEqual(ver.status, VerificationStatus.VERIFIED)

    def test_3_context_guarded_pre_anchor_overhang_and_negative_guards(self) -> None:
        """
        Test 3 (`Q58->59, Q61->62, Q68->69, Q69->70` Context-Guarded Pre-Anchor Overhang vs Negative Guards):
        - Multi-line x-sorted overhang cluster (`Q68 -> Q69` `'θ θ'` at `y=680.75, x=233.90` and
          `'cosec² + sec²'` at `y=678.28, x=212.56`): Assert BOTH lines move into the next question stem
          and do NOT leak into `Q68 Opt B` (`'44 m'`).
        - Negative guard cases (Conditions #1 & #2):
          (a) A math span in the middle of `Q68` (before `Q68` options/answer) is NEVER moved to `Q69`.
          (b) A math span `> 10pt` away from `Q69`'s top `y0` is NEVER transitively swept into `Q69`.
        """
        page_num = 9
        q69_bar = BoundingBox(page_num, 202.0, 687.5, 290.0, 688.0)

        lines = [
            ReconstructedLine(page_num, "Q.268 Find the height of the tower (Take 3 = 1.732).", BoundingBox(page_num, 36.0, 510.0, 350.0, 520.0)),
            # (a) Math span in the middle of Q68 stem before Q68 options
            ReconstructedLine(
                page_num,
                "a² + b²",
                BoundingBox(page_num, 180.0, 522.0, 220.0, 530.0),
                spans=[RichTextSpan("a² + b²", BoundingBox(page_num, 180.0, 522.0, 220.0, 530.0), font_name="KaTeX_Math", font_size=9.0)],
            ),
            ReconstructedLine(
                page_num,
                "(A) 42 m (B) 44 m ✓ (C) 46 m (D) 48 m",
                BoundingBox(page_num, 36.0, 540.0, 420.0, 550.0),
                spans=[
                    RichTextSpan("(A) 42 m", BoundingBox(page_num, 36.0, 540.0, 90.0, 550.0)),
                    RichTextSpan("(B) 44 m ✓", BoundingBox(page_num, 150.0, 540.0, 210.0, 550.0)),
                    RichTextSpan("(C) 46 m", BoundingBox(page_num, 265.0, 540.0, 320.0, 550.0)),
                    RichTextSpan("(D) 48 m", BoundingBox(page_num, 380.0, 540.0, 435.0, 550.0)),
                ],
            ),
            ReconstructedLine(page_num, "Correct Ans: B", BoundingBox(page_num, 36.0, 554.0, 140.0, 562.0)),
            # (c) Detached math span way too far above Q69 (y=590.0 vs Q69 y=682.8 -> gap > 20pt)
            ReconstructedLine(
                page_num,
                "999",
                BoundingBox(page_num, 230.0, 590.0, 245.0, 597.0),
                spans=[RichTextSpan("999", BoundingBox(page_num, 230.0, 590.0, 245.0, 597.0), font_name="KaTeX_Main", font_size=7.0)],
            ),
            # Positive 2-line x-sorted overhang cluster:
            # 'cosec2 + sec2' (y=678.28, x=212.56) sorted before 'θ θ' (y=680.75, x=233.90)
            ReconstructedLine(
                page_num,
                "cosec2 + sec2",
                BoundingBox(page_num, 212.56, 678.28, 282.0, 686.28),
                spans=[RichTextSpan("cosec2 + sec2", BoundingBox(page_num, 212.56, 678.28, 282.0, 686.28), font_name="KaTeX_Main", font_size=9.0)],
            ),
            ReconstructedLine(
                page_num,
                "θ θ",
                BoundingBox(page_num, 233.90, 680.75, 275.0, 687.75),
                spans=[RichTextSpan("θ θ", BoundingBox(page_num, 233.90, 680.75, 275.0, 687.75), font_name="KaTeX_Math", font_size=7.0)],
            ),
            ReconstructedLine(
                page_num,
                "Q.269 If tan θ = 1, find the value of \u200b = ?",
                BoundingBox(page_num, 36.0, 682.80, 410.0, 692.80),
                spans=[
                    RichTextSpan("Q.269 If tan θ = 1, find the value of ", BoundingBox(page_num, 36.0, 682.80, 200.0, 692.80)),
                    RichTextSpan("\u200b", BoundingBox(page_num, 210.0, 682.80, 285.0, 692.80), font_name="KaTeX_Main"),
                    RichTextSpan(" = ?", BoundingBox(page_num, 288.0, 682.80, 320.0, 692.80)),
                ],
            ),
            ReconstructedLine(page_num, "(A) 2 (B) 4 (C) 6 (D) 8 ✓", BoundingBox(page_num, 36.0, 715.0, 420.0, 725.0)),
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

        # Positive assertions: BOTH 'cosec2 + sec2' and 'θ θ' moved from Q68 tail into Q69
        self.assertNotIn("cosec2 + sec2", q68_texts)
        self.assertNotIn("θ θ", q68_texts)
        self.assertIn("cosec2 + sec2", q69_texts)
        self.assertIn("θ θ", q69_texts)
        self.assertTrue(q69_blk.lines[0].text.startswith("Q.269"))

        # Negative assertions: 'a² + b²' and '999' stayed in Q68 and were NOT swept into Q69
        self.assertIn("a² + b²", q68_texts)
        self.assertNotIn("a² + b²", q69_texts)
        self.assertIn("999", q68_texts)
        self.assertNotIn("999", q69_texts)

        # Parse Q68 and verify Q68 Option B is cleanly '44 m' with no overhang spillover
        parsed_qs = self.question_parser.parse_blocks_into_questions(
            blocks=[q68_blk],
            source_filename="test_q68.pdf",
            source_sha256="1234567890abcdef",
        )
        q68_opts = {o.option_id: o for o in parsed_qs[0].options}
        self.assertEqual(q68_opts["B"].text_en, "44 m")

    def test_4_cross_column_multi_tier_option_slicing_and_radical_collapse_q75(self) -> None:
        """
        Test 4 (`Q75` Cross-Column Multi-Tier Option Slicing & Radical-Over-Fraction Collapse):
        - Simulate `Q75` with split Type3 option markers where `(A), (B), (D)` sit at `y=387.34`
          and `(C)` sits `7.06pt` lower at `y=394.40, x=265.84`, with numerator `d²` at `y=388.03, x=294.55`,
          denominator `4r²` at `y=400.47, x=294.55`, fraction bar at `x=292..308, y=396.0`, and tall
          Bezier radical box wrapping the fraction (`x=282..312, y=384..408`).
        - Assert `collapse_2d_math_spans` collapses Option C directly into `"√(d² / 4r²) : d"`,
          Option B is cleanly `"r : d"`, Option D is cleanly `"2d : r"`, and all options have `image_url is None`.
        """
        page_num = 10
        fb_c = BoundingBox(page_num, 292.0, 396.0, 308.0, 396.5)
        rad_c = BoundingBox(page_num, 282.0, 384.0, 312.0, 408.0)

        q75_spans = [
            RichTextSpan("Q.275 Find the ratio for the circles.", BoundingBox(page_num, 36.0, 350.0, 300.0, 360.0)),
            RichTextSpan("वृत्तों के लिए अनुपात ज्ञात कीजिए।", BoundingBox(page_num, 36.0, 364.0, 280.0, 374.0)),
            # Row 1 at y=387.34: (A), (B), d², (D)
            RichTextSpan("(", BoundingBox(page_num, 36.0, 387.34, 39.5, 397.34), font_name="Type3"),
            RichTextSpan("A", BoundingBox(page_num, 39.5, 387.34, 46.5, 397.34), font_name="Type3"),
            RichTextSpan(")", BoundingBox(page_num, 46.5, 387.34, 50.0, 397.34), font_name="Type3"),
            RichTextSpan("2r : d", BoundingBox(page_num, 53.0, 387.34, 95.0, 397.34)),
            RichTextSpan("(", BoundingBox(page_num, 143.86, 387.34, 147.36, 397.34), font_name="Type3"),
            RichTextSpan("B", BoundingBox(page_num, 147.36, 387.34, 154.36, 397.34), font_name="Type3"),
            RichTextSpan(")", BoundingBox(page_num, 154.36, 387.34, 157.86, 397.34), font_name="Type3"),
            RichTextSpan("r : d", BoundingBox(page_num, 161.0, 387.34, 202.0, 397.34)),
            RichTextSpan("d²", BoundingBox(page_num, 294.55, 388.03, 305.0, 395.03), font_name="KaTeX_Math", font_size=7.0),
            RichTextSpan("(", BoundingBox(page_num, 380.0, 387.34, 383.5, 397.34), font_name="Type3"),
            RichTextSpan("D", BoundingBox(page_num, 383.5, 387.34, 390.5, 397.34), font_name="Type3"),
            RichTextSpan(")", BoundingBox(page_num, 390.5, 387.34, 394.0, 397.34), font_name="Type3"),
            RichTextSpan("2d : r", BoundingBox(page_num, 397.0, 387.34, 440.0, 397.34)),
            # Row 2 at y=394.40 (7.06pt lower): (C)
            RichTextSpan("(", BoundingBox(page_num, 265.84, 394.40, 269.34, 404.40), font_name="Type3"),
            RichTextSpan("C", BoundingBox(page_num, 269.34, 394.40, 276.34, 404.40), font_name="Type3"),
            RichTextSpan(")", BoundingBox(page_num, 276.34, 394.40, 279.84, 404.40), font_name="Type3"),
            RichTextSpan(": d ✓", BoundingBox(page_num, 314.0, 394.40, 342.0, 404.40), font_name="KaTeX_Main"),
            # Row 3 at y=400.47: denominator 4r²
            RichTextSpan("4r²", BoundingBox(page_num, 294.55, 400.47, 308.0, 407.47), font_name="KaTeX_Math", font_size=7.0),
        ]

        q75_lines = self.text_extractor.sort_and_group_spans_into_lines(
            q75_spans,
            fraction_bars=[fb_c],
            radical_boxes=[rad_c],
            math_extractor=self.math_extractor,
        )
        collapse_meta = self.text_extractor.last_collapse_metadata.get(page_num, {})
        unconsumed_bars = collapse_meta.get("unconsumed_bars", [])
        unconsumed_rads = collapse_meta.get("unconsumed_rads", [])
        self.assertEqual(len(unconsumed_bars), 0)
        self.assertEqual(len(unconsumed_rads), 0)

        stem_lines, options, _ = self.option_parser.split_question_and_options(
            q75_lines,
            question_number=75,
            page_fraction_bars=unconsumed_bars,
            page_radical_boxes=unconsumed_rads,
        )
        stem_combined = " ".join(ln.text for ln in stem_lines)
        self.assertNotIn("d²", stem_combined)

        opts_map = {o.option_id: o for o in options}
        self.assertEqual(opts_map["A"].text_en, "2r : d")
        self.assertEqual(opts_map["B"].text_en, "r : d")
        self.assertEqual(opts_map["C"].text_en, "√(d² / 4r²) : d")
        self.assertEqual(opts_map["D"].text_en, "2d : r")
        self.assertTrue(opts_map["C"].is_correct)
        for opt in options:
            self.assertFalse(opt.has_stacked_fraction)
            self.assertFalse(opt.has_unrendered_vector_math)
            self.assertIsNone(opt.image_url)

    def test_5_rawdict_intra_span_hindi_variable_splitting_and_verification_q74_q75(self) -> None:
        """
        Test 5 (`Q74` & `Q75` Intra-Span `rawdict` Character Splitting & Verification + Fix 3 & Fix 5 Guards):
        - Simulate `Q74` Hindi `rawdict` with wide Devanagari span `'तो  के संभावित मान क्या हैं?'`
          (`x=179.96..301.20`) and separate span `'k'` (`x=194.23..199.64`).
        - Assert `PDFLoader.parse_spans_from_raw_dict` splits the wide span at the internal gap
          so `TextExtractor` produces `'तो k के संभावित मान क्या हैं?'` (not `'तो के संभावित मान क्या हैं? k'`).
        - Assert `'औरA,'` (`Q14`) / `'अगरa * b'` (`Q53`) pass `SourceVerificationEngine` as `VERIFIED`,
          while genuinely displaced `'हैंk ?'` is blocked as `MISMATCH`.
        """
        page_num = 10
        prefix_text = "तो "
        suffix_text = "के संभावित मान क्या हैं?"
        chars = []
        cur_x = 179.96
        for ch in prefix_text:
            chars.append({"c": ch, "bbox": (cur_x, 210.0, cur_x + 4.0, 220.0)})
            cur_x += 4.0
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

        self.assertEqual(
            self.math_extractor.detect_math_or_variable_corruption(
                "Find the height of the tower (Take √3 = 1.732)."
            ),
            [],
        )
        self.assertEqual(
            self.math_extractor.detect_math_or_variable_corruption(
                "कथन औरA, B के बीच संबंध और अगरa * b = 12 है।"
            ),
            [],
        )
        q14_clean = ExtractedQuestion(
            question_id="TEST_Q014",
            question_number=14,
            original_question_number=214,
            original_number_label="Q.214",
            section_id="SEC_1_REASONING",
            section_name="General Intelligence and Reasoning",
            language_mode=LanguageMode.BILINGUAL_EN_HI,
            source_filename="test_q14.pdf",
            source_sha256="1234567890abcdef",
            source_page=2,
            question_bbox=BoundingBox(2, 36.0, 200.0, 520.0, 260.0),
            raw_text_en="In a certain code language, A and B are related.",
            text_en="In a certain code language, A and B are related.",
            raw_text_hi="एक निश्चित कूट भाषा में औरA, B तथा अगरa * b संबंधित हैं।",
            text_hi="एक निश्चित कूट भाषा में औरA, B तथा अगरa * b संबंधित हैं।",
            options=[
                ExtractedOption("A", "1", "1", "1", "1", False, BoundingBox(2, 36, 240, 90, 250)),
                ExtractedOption("B", "2", "2", "2", "2", True, BoundingBox(2, 150, 240, 200, 250)),
                ExtractedOption("C", "3", "3", "3", "3", False, BoundingBox(2, 265, 240, 315, 250)),
                ExtractedOption("D", "4", "4", "4", "4", False, BoundingBox(2, 380, 240, 430, 250)),
            ],
            answer_evidence=AnswerEvidence(
                question_number=14,
                selected_option_ids=["B"],
                source_type=AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
                source_reference="Page 2 Answer Key B",
                confidence=1.0,
            ),
        )
        self.assertEqual(self.verifier.verify_question(q14_clean).status, VerificationStatus.VERIFIED)

        # Verify SourceVerificationEngine still blocks genuinely displaced variables ('हैंk ?') with MISMATCH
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

    def test_6_p1_stabilization_unit_tests_adr_002_rev2_005_006_007(self) -> None:
        """
        Test 6 (Unit tests for `BUG-P1-01`, `BUG-P1-02`, `BUG-P1-03`, `BUG-P1-04`):
        1. `BUG-P1-01` (`ADR-005`): `Q5` option line `(A) 2 Only (केवल 2) (B) 3 Only (केवल 3) (C) 1 Only (केवल 1) ✓ (D) 4 Only (केवल 4)`
           splits cleanly into 4 options `['A', 'B', 'C', 'D']` with `C` marked `is_correct=True`.
        2. `BUG-P1-02` (`ADR-006`):
           - Contiguous bold/underlined Type3 sub-spans coalesce into `**in high spirits**`, `**Prudent**`, `**__pernicious__**`
             (never `**i****n**` or `**__p__****__e__**`).
           - Boundary spaces in `'एक व्यक्ति ने एक वस्तु '`, `'1200'`, `' रुपये में खरीदी और उसे '`, `'10%'`, `' की हानि'`
             and `'decided '`, `'______'`, `' a'` are preserved (`'वस्तु 1200 रुपये'`, `'उसे 10% की'`, `'decided _____ a'`).
        3. `BUG-P1-03` (`ADR-007`): Fill-in-the-blank `'______'` in `raw_text_en` (`Q81, Q83`) triggers zero lost-underline
           warnings and achieves `VERIFIED`.
        4. `BUG-P1-04` (`ADR-002 Revision 2`):
           - `Q64` options `−3/2` and `3/2`
           - `Q69` stem `(cosec² θ + sec² θ) / (cosec² θ − sec² θ)`
           - `Q70` stem `(6 + 2√2) / √2`
        """
        # 1. BUG-P1-01 (Q5 `(केवल 2)` option splitting)
        q5_lines = [
            ReconstructedLine(1, "Q.205 Which of the following conclusions is correct?", BoundingBox(1, 36.0, 400.0, 420.0, 410.0)),
            ReconstructedLine(1, "निम्नलिखित में से कौन सा निष्कर्ष सही है?", BoundingBox(1, 36.0, 414.0, 360.0, 424.0)),
            ReconstructedLine(
                1,
                "(A) 2 Only (केवल 2) (B) 3 Only (केवल 3) (C) 1 Only (केवल 1) ✓ (D) 4 Only (केवल 4)",
                BoundingBox(1, 36.0, 432.0, 500.0, 442.0),
                spans=[
                    RichTextSpan("(A) 2 Only (केवल 2)", BoundingBox(1, 36.0, 432.0, 140.0, 442.0)),
                    RichTextSpan("(B) 3 Only (केवल 3)", BoundingBox(1, 155.0, 432.0, 260.0, 442.0)),
                    RichTextSpan("(C) 1 Only (केवल 1) ✓", BoundingBox(1, 275.0, 432.0, 380.0, 442.0)),
                    RichTextSpan("(D) 4 Only (केवल 4)", BoundingBox(1, 395.0, 432.0, 500.0, 442.0)),
                ],
            ),
        ]
        q5_blocks = self.layout_analyzer.segment_lines_into_blocks(q5_lines)
        q5_parsed = self.question_parser.parse_blocks_into_questions(
            q5_blocks, source_filename="test_q5.pdf", source_sha256="1234567890abcdef"
        )
        self.assertEqual(len(q5_parsed), 1)
        q5 = self.sanitizer.enforce_question_governance(q5_parsed[0])
        q5_opts = {o.option_id: o for o in q5.options}
        self.assertEqual(list(q5_opts.keys()), ["A", "B", "C", "D"])
        self.assertEqual(q5_opts["A"].text_en, "2 Only")
        self.assertEqual(q5_opts["A"].text_hi, "केवल 2")
        self.assertEqual(q5_opts["B"].text_en, "3 Only")
        self.assertEqual(q5_opts["B"].text_hi, "केवल 3")
        self.assertEqual(q5_opts["C"].text_en, "1 Only")
        self.assertEqual(q5_opts["C"].text_hi, "केवल 1")
        self.assertTrue(q5_opts["C"].is_correct)
        self.assertEqual(q5_opts["D"].text_en, "4 Only")
        self.assertEqual(q5_opts["D"].text_hi, "केवल 4")
        self.assertEqual(self.verifier.verify_question(q5).status, VerificationStatus.VERIFIED)

        # 2. BUG-P1-02 (Style-run coalescing + boundary whitespace preservation)
        q85_spans = [
            RichTextSpan("Select the meaning of the idiom ", BoundingBox(12, 36.0, 200.0, 180.0, 210.0)),
            RichTextSpan("i", BoundingBox(12, 180.0, 200.0, 183.0, 210.0), is_bold=True),
            RichTextSpan("n", BoundingBox(12, 183.0, 200.0, 189.0, 210.0), is_bold=True),
            RichTextSpan(" ", BoundingBox(12, 189.0, 200.0, 192.0, 210.0), is_bold=True),
            RichTextSpan("high", BoundingBox(12, 192.0, 200.0, 212.0, 210.0), is_bold=True),
            RichTextSpan(" ", BoundingBox(12, 212.0, 200.0, 215.0, 210.0), is_bold=True),
            RichTextSpan("sp", BoundingBox(12, 215.0, 200.0, 225.0, 210.0), is_bold=True),
            RichTextSpan("i", BoundingBox(12, 225.0, 200.0, 228.0, 210.0), is_bold=True),
            RichTextSpan("r", BoundingBox(12, 228.0, 200.0, 232.0, 210.0), is_bold=True),
            RichTextSpan("i", BoundingBox(12, 232.0, 200.0, 235.0, 210.0), is_bold=True),
            RichTextSpan("ts", BoundingBox(12, 235.0, 200.0, 244.0, 210.0), is_bold=True),
            RichTextSpan(".", BoundingBox(12, 244.0, 200.0, 247.0, 210.0)),
        ]
        formatted_q85, _ = self.rich_detector.apply_flutter_rich_markers_to_spans(q85_spans)
        self.assertIn("**in high spirits**", formatted_q85)
        self.assertNotIn("****", formatted_q85)

        q100_spans = [
            RichTextSpan("Smoking is ", BoundingBox(13, 36.0, 500.0, 90.0, 510.0)),
            RichTextSpan("p", BoundingBox(13, 90.0, 500.0, 96.0, 510.0), is_bold=True, is_underlined=True),
            RichTextSpan("e", BoundingBox(13, 96.0, 500.0, 101.0, 510.0), is_bold=True, is_underlined=True),
            RichTextSpan("r", BoundingBox(13, 101.0, 500.0, 105.0, 510.0), is_bold=True, is_underlined=True),
            RichTextSpan("ni", BoundingBox(13, 105.0, 500.0, 113.0, 510.0), is_bold=True, is_underlined=True),
            RichTextSpan("c", BoundingBox(13, 113.0, 500.0, 118.0, 510.0), is_bold=True, is_underlined=True),
            RichTextSpan("i", BoundingBox(13, 118.0, 500.0, 121.0, 510.0), is_bold=True, is_underlined=True),
            RichTextSpan("ous", BoundingBox(13, 121.0, 500.0, 136.0, 510.0), is_bold=True, is_underlined=True),
            RichTextSpan(" to health.", BoundingBox(13, 136.0, 500.0, 185.0, 510.0)),
        ]
        formatted_q100, _ = self.rich_detector.apply_flutter_rich_markers_to_spans(q100_spans)
        self.assertIn("**__pernicious__**", formatted_q100)
        self.assertNotIn("****", formatted_q100)
        self.assertNotIn("____", formatted_q100)

        q2_hi_spans = [
            RichTextSpan("एक व्यक्ति ने एक वस्तु ", BoundingBox(1, 36.0, 180.0, 135.10, 190.0)),
            RichTextSpan("1200", BoundingBox(1, 135.10, 180.0, 156.40, 190.0)),
            RichTextSpan(" रुपये में खरीदी और उसे ", BoundingBox(1, 156.40, 180.0, 250.0, 190.0)),
            RichTextSpan("10%", BoundingBox(1, 250.0, 180.0, 268.0, 190.0)),
            RichTextSpan(" की हानि हुई।", BoundingBox(1, 268.0, 180.0, 330.0, 190.0)),
        ]
        formatted_q2_hi, _ = self.rich_detector.apply_flutter_rich_markers_to_spans(q2_hi_spans)
        self.assertIn("वस्तु 1200 रुपये", formatted_q2_hi)
        self.assertIn("उसे 10% की", formatted_q2_hi)

        # 3. BUG-P1-03 (Q81/Q83 fill-in-the-blank spacing and zero false underline warnings)
        q81_spans = [
            RichTextSpan("She decided ", BoundingBox(12, 36.0, 100.0, 95.0, 110.0)),
            RichTextSpan("______", BoundingBox(12, 95.0, 100.0, 125.0, 110.0)),
            RichTextSpan(" a new career path.", BoundingBox(12, 125.0, 100.0, 210.0, 110.0)),
        ]
        formatted_q81, markers_q81 = self.rich_detector.apply_flutter_rich_markers_to_spans(q81_spans)
        self.assertEqual(formatted_q81, "She decided _____ a new career path.")
        self.assertNotIn("underline", markers_q81)

        q81_question = ExtractedQuestion(
            question_id="TEST_Q081",
            question_number=81,
            original_question_number=281,
            original_number_label="Q.281",
            section_id="SEC_4_ENGLISH",
            section_name="English Comprehension",
            language_mode=LanguageMode.ENGLISH_ONLY,
            source_filename="test_q81.pdf",
            source_sha256="1234567890abcdef",
            source_page=12,
            question_bbox=BoundingBox(12, 36.0, 100.0, 520.0, 150.0),
            raw_text_en="She decided ______ a new career path.",
            text_en=formatted_q81,
            raw_text_hi=None,
            text_hi=None,
            rich_formatting_markers=markers_q81,
            options=[
                ExtractedOption("A", "on", "on", None, None, True, BoundingBox(12, 36, 130, 90, 140)),
                ExtractedOption("B", "in", "in", None, None, False, BoundingBox(12, 150, 130, 200, 140)),
                ExtractedOption("C", "at", "at", None, None, False, BoundingBox(12, 265, 130, 315, 140)),
                ExtractedOption("D", "for", "for", None, None, False, BoundingBox(12, 380, 130, 430, 140)),
            ],
            answer_evidence=AnswerEvidence(
                question_number=81,
                selected_option_ids=["A"],
                source_type=AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
                source_reference="Page 12 Answer Key A",
                confidence=1.0,
            ),
        )
        ver_q81 = self.verifier.verify_question(q81_question)
        self.assertEqual(ver_q81.status, VerificationStatus.VERIFIED)
        self.assertEqual(ver_q81.review_warnings, [])

        # 4. BUG-P1-04 (Q64 unary minus fraction -3/2 and 3/2; Q70 radical fraction (6 + 2√2) / √2)
        q70_bar = BoundingBox(9, 200.0, 748.0, 248.0, 748.5)
        q70_rad_num = BoundingBox(9, 226.0, 738.0, 244.0, 747.0)
        q70_rad_den = BoundingBox(9, 215.0, 749.0, 232.0, 758.0)
        q70_spans = [
            RichTextSpan("Q.270 Find the value of ", BoundingBox(9, 36.0, 743.0, 195.0, 753.0), font_size=10.0),
            RichTextSpan("6 + 2", BoundingBox(9, 202.0, 739.0, 225.0, 746.5), font_name="KaTeX_Main", font_size=7.0),
            RichTextSpan("2", BoundingBox(9, 233.0, 739.0, 240.0, 746.5), font_name="KaTeX_Main", font_size=7.0),
            RichTextSpan("2", BoundingBox(9, 222.0, 750.0, 229.0, 757.5), font_name="KaTeX_Main", font_size=7.0),
        ]
        q70_lines = self.text_extractor.sort_and_group_spans_into_lines(
            q70_spans,
            fraction_bars=[q70_bar],
            radical_boxes=[q70_rad_num, q70_rad_den],
            math_extractor=self.math_extractor,
        )
        self.assertEqual(len(q70_lines), 1)
        self.assertIn("(6 + 2√2) / √2", q70_lines[0].text)

        # 5. Round-2 Surgical Fixes (Fix 1: Q69 bilingual split with 'cosec', Fix 2: Q69 Opt A '−3/2' dy split, Fix 3: Q13 matrix grid border rejection)
        # (a) Fix 1: split_bilingual_text separates Q69 English and Hindi lines cleanly despite 'cosec' (5 Latin letters) and ' / '
        q69_bilingual = (
            "If tanθ = √3, find the value of (cosec² θ + sec² θ) / (cosec² θ − sec² θ).\n"
            "यदि tanθ = √3, तो (cosec² θ + sec² θ) / (cosec² θ − sec² θ) का मान ज्ञात कीजिए।"
        )
        q69_en, q69_hi = self.text_extractor.split_bilingual_text(q69_bilingual)
        self.assertIsNotNone(q69_hi)
        assert q69_hi is not None
        self.assertNotIn("यदि", q69_en)
        self.assertIn("यदि tanθ = √3", q69_hi)
        self.assertIn("(cosec² θ + sec² θ) / (cosec² θ − sec² θ)", q69_hi)

        # (b) Fix 2: _split_katex_span_into_tokens splits '−2' when vertical mid_y shifts by >= 3.5pt so Q69 Opt A collapses to '−3/2'
        q69_opt_a_raw_dict = {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "spans": [
                                {
                                    "text": "(A)",
                                    "bbox": (16.5, 730.95, 34.0, 742.05),
                                    "font": "Helvetica",
                                    "size": 10.0,
                                    "flags": 0,
                                    "chars": [
                                        {"c": "(", "bbox": (16.5, 730.95, 20.0, 742.05)},
                                        {"c": "A", "bbox": (20.0, 730.95, 28.0, 742.05)},
                                        {"c": ")", "bbox": (28.0, 730.95, 34.0, 742.05)},
                                    ],
                                },
                                {
                                    "text": "3",
                                    "bbox": (46.28, 724.47, 51.00, 735.57),
                                    "font": "KaTeX_Main-Regular",
                                    "size": 7.0,
                                    "flags": 0,
                                    "chars": [
                                        {"c": "3", "bbox": (46.28, 724.47, 51.00, 735.57)},
                                    ],
                                },
                                {
                                    "text": "−2",
                                    "bbox": (37.79, 730.95, 51.00, 748.32),
                                    "font": "KaTeX_Main-Regular",
                                    "size": 10.0,
                                    "flags": 0,
                                    "chars": [
                                        {"c": "−", "bbox": (37.79, 730.95, 45.15, 742.05)},
                                        {"c": "2", "bbox": (46.28, 737.22, 51.00, 748.32)},
                                    ],
                                },
                            ]
                        }
                    ],
                }
            ]
        }
        q69_opt_a_spans = self.loader.parse_spans_from_raw_dict(9, q69_opt_a_raw_dict)
        q69_opt_a_bar = BoundingBox(9, 46.50, 736.00, 51.00, 736.75)
        q69_opt_a_lines = self.text_extractor.sort_and_group_spans_into_lines(
            q69_opt_a_spans,
            fraction_bars=[q69_opt_a_bar],
            math_extractor=self.math_extractor,
        )
        self.assertEqual(len(q69_opt_a_lines), 1)
        self.assertIn("−3/2", q69_opt_a_lines[0].text)
        self.assertNotIn("3 / −2", q69_opt_a_lines[0].text)

        # (c) Fix 3: Matrix grid horizontal borders touching vertical strokes never become fraction bars
        q13_matrix_drawings = [
            # 3 horizontal cell borders at y=695.5..696.2 abutting each other
            {"rect": (16.5, 695.5, 30.5, 696.2), "items": [("re", (16.5, 695.5, 30.5, 696.2))]},
            {"rect": (30.5, 695.5, 44.5, 696.2), "items": [("re", (30.5, 695.5, 44.5, 696.2))]},
            {"rect": (44.5, 695.5, 58.5, 696.2), "items": [("re", (44.5, 695.5, 58.5, 696.2))]},
            # Vertical cell borders touching the horizontal borders
            {"rect": (16.5, 695.5, 17.2, 709.5), "items": [("re", (16.5, 695.5, 17.2, 709.5))]},
            {"rect": (30.5, 695.5, 31.2, 709.5), "items": [("re", (30.5, 695.5, 31.2, 709.5))]},
            {"rect": (44.5, 695.5, 45.2, 709.5), "items": [("re", (44.5, 695.5, 45.2, 709.5))]},
            {"rect": (58.5, 695.5, 59.2, 709.5), "items": [("re", (58.5, 695.5, 59.2, 709.5))]},
        ]
        q13_rads, q13_bars = self.math_extractor.extract_vector_math_primitives(
            page_number=2, drawings=q13_matrix_drawings
        )
        self.assertEqual(len(q13_rads), 0)
        self.assertEqual(len(q13_bars), 0)
        q13_grid_boxes = self.math_extractor.detect_grid_border_boxes(
            page_number=2, drawings=q13_matrix_drawings
        )
        self.assertEqual(len(q13_grid_boxes), 7)

        # (d) Round-3 + BUG-P2-02 Fixes: thin 3x3 matrix grid clusters properly with clamped bounds & wrapped prose hyphen stays intact
        full_3x3_matrix = [
            # Vertical strokes across 4 column dividers
            {"rect": (16.5, 695.5, 17.2, 709.8), "items": [("re",)]},
            {"rect": (30.0, 695.5, 30.8, 709.8), "items": [("re",)]},
            {"rect": (43.5, 695.5, 44.2, 709.8), "items": [("re",)]},
            {"rect": (57.8, 695.5, 58.5, 709.8), "items": [("re",)]},
            {"rect": (16.5, 709.8, 17.2, 723.2), "items": [("re",)]},
            {"rect": (30.0, 709.8, 30.8, 723.2), "items": [("re",)]},
            {"rect": (43.5, 709.8, 44.2, 723.2), "items": [("re",)]},
            {"rect": (57.8, 709.8, 58.5, 723.2), "items": [("re",)]},
            {"rect": (16.5, 723.2, 17.2, 736.8), "items": [("re",)]},
            {"rect": (30.0, 723.2, 30.8, 736.8), "items": [("re",)]},
            {"rect": (43.5, 723.2, 44.2, 736.8), "items": [("re",)]},
            {"rect": (57.8, 723.2, 58.5, 736.8), "items": [("re",)]},
            # Horizontal thin 're' borders across 4 row dividers (12 strokes)
            {"rect": (16.5, 695.5, 30.8, 696.2), "items": [("re",)]},
            {"rect": (30.8, 695.5, 44.2, 696.2), "items": [("re",)]},
            {"rect": (44.2, 695.5, 58.5, 696.2), "items": [("re",)]},
            {"rect": (16.5, 709.0, 30.8, 709.8), "items": [("re",)]},
            {"rect": (30.8, 709.0, 44.2, 709.8), "items": [("re",)]},
            {"rect": (44.2, 709.0, 58.5, 709.8), "items": [("re",)]},
            {"rect": (16.5, 722.5, 30.8, 723.2), "items": [("re",)]},
            {"rect": (30.8, 722.5, 44.2, 723.2), "items": [("re",)]},
            {"rect": (44.2, 722.5, 58.5, 723.2), "items": [("re",)]},
            {"rect": (16.5, 736.0, 30.8, 736.8), "items": [("re",)]},
            {"rect": (30.8, 736.0, 44.2, 736.8), "items": [("re",)]},
            {"rect": (44.2, 736.0, 58.5, 736.8), "items": [("re",)]},
        ]
        de = DiagramExtractor(self.config)
        mat_clusters = de.cluster_vector_drawings(page_number=2, drawings=full_3x3_matrix)
        self.assertEqual(len(mat_clusters), 1)
        mat_box, is_mat = mat_clusters[0]
        self.assertTrue(is_mat)
        self.assertAlmostEqual(mat_box.x0, 16.5)
        self.assertAlmostEqual(mat_box.y0, 695.5)
        self.assertAlmostEqual(mat_box.x1, 58.5)
        self.assertAlmostEqual(mat_box.y1, 736.8)

        clamped_mat = de._clamp_diagram_crop_bbox(
            mat_box,
            is_matrix=True,
            target_role="question",
            avoid_text_boxes=[
                BoundingBox(2, 16.5, 681.3, 324.0, 691.6),
                BoundingBox(2, 16.5, 738.6, 576.5, 750.9),
            ],
        )
        self.assertGreaterEqual(clamped_mat.y0, 692.8)
        self.assertLessEqual(clamped_mat.y1, 737.4)

        hyphen_res = self.math_extractor.normalize_math_to_unicode(
            "either row-wise or column- wise. Also check a- b, 2x- y, and 5- 3."
        )
        self.assertNotIn("column − wise", hyphen_res.normalized_text)
        self.assertIn("a − b", hyphen_res.normalized_text)
        self.assertIn("2x − y", hyphen_res.normalized_text)
        self.assertIn("5 − 3", hyphen_res.normalized_text)

        # (e) BUG-P2-02: Partial-span underline split preserves spaces outside underlined word (`RESILIENT`)
        raw_line_dict = {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "spans": [
                                {
                                    "text": "Select RESILIENT now.",
                                    "bbox": (32.0, 410.0, 200.0, 421.0),
                                    "font": "Helvetica",
                                    "size": 11.0,
                                    "flags": 0,
                                    "chars": [
                                        {"c": ch, "bbox": (32.0 + k * 8.0, 410.0, 39.5 + k * 8.0, 421.0)}
                                        for k, ch in enumerate("Select RESILIENT now.")
                                    ],
                                }
                            ]
                        }
                    ],
                }
            ]
        }
        base_spans = self.loader.parse_spans_from_raw_dict(1, raw_line_dict)
        # Underline covers only "RESILIENT" (chars 7..15 => x=88..160)
        hl_box = BoundingBox(1, 88.0, 421.2, 160.0, 422.0)
        split_spans = self.loader.split_spans_at_underline_boxes(1, base_spans, raw_line_dict, [hl_box])
        marked_spans = RichTextDetector().detect_vector_underlines_on_spans(split_spans, [hl_box])
        formatted_u, _ = RichTextDetector().apply_flutter_rich_markers_to_spans(marked_spans)
        self.assertEqual(formatted_u, "Select __RESILIENT__ now.")

        # (f) Multi-shift fixes: (1) parenthesized options ignore 'E.'/'F.' sentence initials,
        # (2) 'direction ...' is not treated as PASSAGE_START_RE, (3) coding-decoding spaced '$'
        # stays untouched and passes SourceVerificationEngine, (4) distinct visual diagrams are not duplicates
        line_r1 = ReconstructedLine(
            2,
            "(A) E is granddaughter of H. (E, H की पोती है।) (B) C is daughter-in-law of F. (C, F की बहू है।)",
            BoundingBox(2, 21.8, 517.3, 463.1, 529.5),
        )
        line_r2 = ReconstructedLine(
            2,
            "(C) F is mother of E. (F, E की माँ है।) (D) D is son of G. (D, G का बेटा है।)",
            BoundingBox(2, 21.8, 533.1, 415.4, 545.3),
        )
        _, s1_q9_opts, _ = OptionParser().split_question_and_options(
            [
                ReconstructedLine(2, "Which option is not correct?", BoundingBox(2, 21.8, 490.0, 300.0, 502.0)),
                line_r1,
                line_r2,
                ReconstructedLine(2, "Correct Ans: C", BoundingBox(2, 500.0, 533.1, 575.0, 545.0)),
            ],
            question_number=9,
        )
        self.assertEqual([o.option_id for o in s1_q9_opts], ["A", "B", "C", "D"])
        self.assertIn("daughter-in-law of F.", s1_q9_opts[1].text_en)

        clock_blocks = LayoutAnalyzer().segment_lines_into_blocks(
            [
                ReconstructedLine(1, "4102. What is the angle at 1:24 pm taken in a clockwise", BoundingBox(1, 21.8, 295.0, 569.9, 307.0)),
                ReconstructedLine(1, "direction from the hour hand?", BoundingBox(1, 16.5, 307.3, 145.2, 318.1)),
                ReconstructedLine(1, "(A) 180° (B) 82° (C) 102° (D) 95° Correct Ans: C", BoundingBox(1, 21.8, 337.3, 573.0, 348.1)),
            ]
        )
        self.assertEqual(len(clock_blocks), 1)
        self.assertIn("direction from the hour hand?", clock_blocks[0].raw_text)

        dollar_norm = self.math_extractor.normalize_math_to_unicode("3. M $ N means M is father; check C % B @ F $ E.")
        self.assertIn("M $ N", dollar_norm.normalized_text)
        self.assertIn("F $ E", dollar_norm.normalized_text)

        # (g) Same short prompt ("Identify the misspelt word.") with different option sets must NOT trigger false DUPLICATE
        from core.quality_gate import ZeroToleranceQualityGate
        q_sp1 = ExtractedQuestion(
            question_id="SP1",
            question_number=1,
            original_question_number=91,
            original_number_label="Q.91",
            reading_order_index=1,
            section_id="SEC_4_ENGLISH",
            section_name="English Comprehension",
            language_mode=LanguageMode.ENGLISH_ONLY,
            source_filename="s.pdf",
            source_sha256="a" * 64,
            source_page=1,
            question_bbox=BoundingBox(1, 20.0, 50.0, 420.0, 80.0),
            raw_text_en="Identify the misspelt word.",
            text_en="Identify the misspelt word.",
            native_extracted_text="Identify the misspelt word.",
            raw_source_lines=[
                ReconstructedLine(1, "Identify the misspelt word.", BoundingBox(1, 20.0, 50.0, 220.0, 62.0)),
                ReconstructedLine(1, "(A) Redolant (B) Paroxysm (C) Inchoate (D) Pulchritude Correct Ans: A", BoundingBox(1, 20.0, 65.0, 420.0, 77.0)),
            ],
            options=[
                ExtractedOption("A", "Redolant", "Redolant", None, None, True),
                ExtractedOption("B", "Paroxysm", "Paroxysm", None, None, False),
                ExtractedOption("C", "Inchoate", "Inchoate", None, None, False),
                ExtractedOption("D", "Pulchritude", "Pulchritude", None, None, False),
            ],
            answer_evidence=AnswerEvidence(1, ["A"], AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT, "Correct Ans: A", 1.0),
        )
        q_sp2 = ExtractedQuestion(
            question_id="SP2",
            question_number=2,
            original_question_number=92,
            original_number_label="Q.92",
            reading_order_index=2,
            section_id="SEC_4_ENGLISH",
            section_name="English Comprehension",
            language_mode=LanguageMode.ENGLISH_ONLY,
            source_filename="s.pdf",
            source_sha256="a" * 64,
            source_page=1,
            question_bbox=BoundingBox(1, 20.0, 150.0, 420.0, 180.0),
            raw_text_en="Identify the misspelt word.",
            text_en="Identify the misspelt word.",
            native_extracted_text="Identify the misspelt word.",
            raw_source_lines=[
                ReconstructedLine(1, "Identify the misspelt word.", BoundingBox(1, 20.0, 150.0, 220.0, 162.0)),
                ReconstructedLine(1, "(A) Sobriquett (B) Anachronism (C) Elucubrate (D) Peremptory Correct Ans: A", BoundingBox(1, 20.0, 165.0, 420.0, 177.0)),
            ],
            options=[
                ExtractedOption("A", "Sobriquett", "Sobriquett", None, None, True),
                ExtractedOption("B", "Anachronism", "Anachronism", None, None, False),
                ExtractedOption("C", "Elucubrate", "Elucubrate", None, None, False),
                ExtractedOption("D", "Peremptory", "Peremptory", None, None, False),
            ],
            answer_evidence=AnswerEvidence(2, ["A"], AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT, "Correct Ans: A", 1.0),
        )
        sp_vers, _ = ZeroToleranceQualityGate(self.config).evaluate_shift([q_sp1, q_sp2], "s.pdf", "a" * 64, expected_total_questions=2)
        self.assertNotIn(VerificationStatus.DUPLICATE, [v.status for v in sp_vers])
        self.assertEqual([v.status for v in sp_vers], [VerificationStatus.VERIFIED, VerificationStatus.VERIFIED])

    @unittest.skipUnless(
        PILOT_PDF.exists(),
        f"Real pilot PDF not present at {PILOT_PDF}; skipping local Windows real-PDF regression check.",
    )
    def test_7_real_pilot_pdf_p0_and_p1_assertions(self) -> None:
        """
        Conditional Real-PDF Test (`@unittest.skipUnless(PILOT_PDF.exists(), ...)`):
        When `01 Oct 2026 Shift 1` is available locally, runs `U7SSCPipeline().process_pdf_file(PILOT_PDF)`
        and verifies all P0 + P1 (`ADR-002 Revision 2`, `ADR-005`, `ADR-006`, `ADR-007`) invariants.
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

            # Q2: Devanagari<->digit/% boundary spacing preserved
            self.assertIn("वस्तु 1200 रुपये", q_by_num[2].text_hi or "")
            self.assertIn("उसे 10% की", q_by_num[2].text_hi or "")

            # Q5: All 4 options A..D extracted with '(केवल 2)' intact and C marked is_correct
            q5_opts = {o.option_id: o for o in q_by_num[5].options}
            self.assertEqual(list(q5_opts.keys()), ["A", "B", "C", "D"])
            self.assertTrue(q5_opts["C"].is_correct)
            self.assertEqual(v_by_num[5].status, VerificationStatus.VERIFIED)

            # Q13: Genuine visual matrix diagram retains image_url, clean prose stem (no 'wi / 3se', 'column − ify', or 'column − wise'), zero underline warnings
            q13 = q_by_num[13]
            self.assertIsNotNone(q13.image_url)
            self.assertGreaterEqual(len(q13.diagram_assets), 1)
            self.assertTrue(q13.diagram_assets[0].is_matrix_diagram)
            self.assertNotIn("wi / 3se", q13.text_en)
            self.assertNotIn("column − ify", q13.text_en)
            self.assertNotIn("column − wise", q13.text_en)
            self.assertIn("Identify this pattern", q13.text_en)
            self.assertTrue(
                artifact.schema_validation.is_valid,
                f"Schema validation errors: {artifact.schema_validation.errors}",
            )
            self.assertFalse(
                any("underline" in w.lower() for w in v_by_num[13].review_warnings)
            )

            # Q14 & Q53: VERIFIED (no false-positive Hindi variable corruption)
            self.assertEqual(v_by_num[14].status, VerificationStatus.VERIFIED)
            self.assertEqual(v_by_num[53].status, VerificationStatus.VERIFIED)

            # Q58, Q61, Q68: No pre-anchor overhang leakage
            self.assertFalse(q_by_num[58].text_en.strip().endswith("\n1"))
            self.assertNotIn("3 1", q_by_num[61].text_en.splitlines()[-1])
            self.assertFalse(q_by_num[68].text_en.strip().endswith("\nx"))

            # Q59: Pure Unicode fraction collapse, Option A == '0.07', Option B == '0.09', image_url is None
            q59 = q_by_num[59]
            q59_opts = {o.option_id: o for o in q59.options}
            self.assertIsNone(q59.image_url)
            self.assertEqual(q59_opts["A"].text_en, "0.07")
            self.assertEqual(q59_opts["B"].text_en, "0.09")
            self.assertIsNone(q59_opts["A"].image_url)
            self.assertIsNone(q59_opts["B"].image_url)

            # Q60: Pure Unicode radical '√0.09' in text_en/text_hi, image_url is None
            q60 = q_by_num[60]
            self.assertIn("√0.09", q60.text_en)
            self.assertIn("√0.09", q60.text_hi or "")
            self.assertIsNone(q60.image_url)
            for opt in q60.options:
                self.assertIsNone(opt.image_url)

            # Q61: Option A == '34.87 km/h'
            q61_opts = {o.option_id: o for o in q_by_num[61].options}
            self.assertEqual(q61_opts["A"].text_en, "34.87 km/h")

            # Q64: Pure Unicode fractions in options, image_url is None
            q64 = q_by_num[64]
            self.assertIsNone(q64.image_url)
            for opt in q64.options:
                self.assertIsNone(opt.image_url)
                self.assertTrue(bool(opt.text_en.strip()))

            # Q67: Pure Unicode mixed fractions in Options B & C, image_url is None on all options
            q67 = q_by_num[67]
            q67_opts = {o.option_id: o for o in q67.options}
            self.assertEqual(list(q67_opts.keys()), ["A", "B", "C", "D"])
            self.assertTrue(q67_opts["C"].is_correct)
            self.assertEqual(q67_opts["A"].text_en, "7 days")
            self.assertIn("/", q67_opts["B"].text_en)
            self.assertIn("/", q67_opts["C"].text_en)
            self.assertEqual(q67_opts["D"].text_en, "15 days")
            for opt in q67.options:
                self.assertIsNone(opt.image_url)

            # Q68: '√3 = 1.732' in stem, Option B == '44 m', image_url is None
            q68 = q_by_num[68]
            q68_opts = {o.option_id: o for o in q68.options}
            self.assertIn("√3", q68.text_en)
            self.assertEqual(q68_opts["B"].text_en, "44 m")
            self.assertIsNone(q68.image_url)

            # Q69: '(cosec² θ + sec² θ) / (cosec² θ − sec² θ)' in stem, text_hi populated, Opt A == '−3/2', is_correct=True on D, VERIFIED
            q69 = q_by_num[69]
            q69_opts = {o.option_id: o for o in q69.options}
            self.assertIn("cosec² θ + sec² θ", q69.text_en)
            self.assertIn("cosec² θ − sec² θ", q69.text_en)
            self.assertNotIn("यदि", q69.text_en)
            self.assertIsNotNone(q69.text_hi)
            self.assertIn("यदि tanθ = √3", q69.text_hi or "")
            self.assertEqual(q69_opts["A"].text_en, "−3/2")
            self.assertTrue(q69_opts["D"].is_correct)
            self.assertIsNone(q69.image_url)
            self.assertEqual(v_by_num[69].status, VerificationStatus.VERIFIED)

            # Q70: '(6 + 2√2) / √2' in stem, Option A == '2.346', image_url is None
            q70 = q_by_num[70]
            q70_opts = {o.option_id: o for o in q70.options}
            self.assertIn("2√2", q70.text_en)
            self.assertIn("√2", q70.text_en)
            self.assertEqual(q70_opts["A"].text_en, "2.346")
            self.assertIsNone(q70.image_url)

            # Q74 & Q75: Hindi variables properly split, Q75 Opt C Pure Unicode '√(d² / 4r²)', image_url is None
            q74 = q_by_num[74]
            q75 = q_by_num[75]
            self.assertNotIn("हैंk", q74.text_hi or "")
            self.assertNotIn("हैr", q75.text_hi or "")
            self.assertNotIn("बीचd", q75.text_hi or "")
            q75_opts = {o.option_id: o for o in q75.options}
            self.assertEqual(q75_opts["B"].text_en, "r : d")
            self.assertIn("√(d² / 4r²)", q75_opts["C"].text_en)
            self.assertEqual(q75_opts["D"].text_en, "2d : r")
            for opt in q75.options:
                self.assertIsNone(opt.image_url)

            # Q81 & Q83: Fill-in-the-blank spacing preserved and VERIFIED with zero underline warnings
            self.assertIn("decided _____ a", q_by_num[81].text_en)
            self.assertIn("he _____ risky", q_by_num[83].text_en)
            self.assertEqual(v_by_num[81].status, VerificationStatus.VERIFIED)
            self.assertEqual(v_by_num[83].status, VerificationStatus.VERIFIED)

            # Q85, Q90, Q100: Coalesced bold/underline runs (zero '****' or '____') and Q100 Opt A == 'Beneficial'
            self.assertIn("**in high spirits**", q_by_num[85].text_en)
            self.assertNotIn("****", q_by_num[85].text_en)
            self.assertIn("**Prudent**", q_by_num[90].text_en)
            self.assertNotIn("****", q_by_num[90].text_en)
            self.assertIn("pernicious", q_by_num[100].text_en)
            self.assertNotIn("****", q_by_num[100].text_en)
            self.assertNotIn("____", q_by_num[100].text_en)
            q100_opts = {o.option_id: o for o in q_by_num[100].options}
            self.assertEqual(q100_opts["A"].text_en, "Beneficial")


if __name__ == "__main__":
    unittest.main()
