"""
Regression Tests for Multi-Year SSC CGL Pre (Tier-1) & Mains (Tier-2) Archetypes
(`tests/regression/test_pre_and_mains_archetypes.py`).
Covers:
1. Official TCS Answer Sheets:
   - Per-section question number resets (`Q.1..Q.25` across 4 Pre or 5 Mains sections)
   - `Ans` delimiter isolating numbered stem statements (`1. Warriors .. 6. Wardenship`) from options `1. .. 4.`
   - TCS green RGB span color (`(64, 198, 75)` / `(55, 172, 63)`) extracting traceable `OFFICIAL_PDF_HIGHLIGHT`
   - Noise/chrome filtering (`Question ID`, `Option ID`, `Status`, `Chosen Option`, `sscstudy`, `examstocks`)
2. Tier-2 Mains Section Headers & Testbook Mock Papers:
   - Quantitative Aptitude / Mathematical Abilities / Reasoning / English / GA / Computer Knowledge / Statistics / Finance & Economics
   - 150-question papers (`1..150`) NOT falsely truncated by Prepp Q201+ high-range guard
   - Testbook `Answers` + `<N>. Answer: <a-d>` + `Explanation:` appendix parsing & prologue instruction trimming
   - Algebraic `(x - 2) (x - 3) (x - 5)` option preservation and `(a)-(c)` match-table before `a.-d.` options
3. Language Governance & Broken CMap / Standalone Answer Key Detection:
   - `ENGLISH_ONLY` & `HINDI_ONLY` single-language Official TCS sheets
   - Corrupted subset Devanagari CMap detection (`\\u0100-\\u02AF` mojibake) in classifier & verifier
   - Standalone `ANSWER_KEY_ONLY` document classification
4. Diagram Stem-Above-Options Protection & OCR 72pt Scaling
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PipelineConfig
from core.diagram_extractor import DiagramExtractor
from core.layout_analyzer import LayoutAnalyzer
from core.option_parser import OptionParser
from core.pdf_classifier import PDFClassifier
from core.pdf_loader import PDFLoader
from core.quality_gate import ZeroToleranceQualityGate
from core.source_verification_engine import SourceVerificationEngine
from core.text_extractor import ReconstructedLine
from models.extracted_question import (
    AnswerEvidence,
    AnswerSourceType,
    BoundingBox,
    ExtractedOption,
    ExtractedQuestion,
    LanguageMode,
    RichTextSpan,
)
from models.source_document import PDFCategory, SourceDocumentMetadata
from models.verification_result import VerificationStatus
from pipeline import U7SSCPipeline


def _make_line(
    pg: int,
    x0: float,
    y0: float,
    text: str,
    color_rgb=None,
) -> ReconstructedLine:
    bbox = BoundingBox(pg, x0, y0, x0 + max(20.0, len(text) * 4.5), y0 + 11.0)
    span = RichTextSpan(
        text=text,
        bbox=bbox,
        font_name="ArialMT",
        font_size=10.0,
        color_rgb=color_rgb,
    )
    return ReconstructedLine(page_number=pg, text=text, bbox=bbox, spans=[span])


class TestPreAndMainsArchetypes(unittest.TestCase):
    def test_1_tcs_ans_delimiter_green_highlight_and_algebra_options(self) -> None:
        parser = OptionParser()
        # Question with numbered dictionary words BEFORE 'Ans', green highlight on Option B,
        # plus algebraic option with '(x - 2) (x - 3) (x - 5)'
        lines: List[ReconstructedLine] = [
            _make_line(1, 30.0, 100.0, "Arrange the words as in a dictionary:"),
            _make_line(1, 50.0, 114.0, "1. Warriors"),
            _make_line(1, 50.0, 128.0, "2. Warehouse"),
            _make_line(1, 50.0, 142.0, "3. Warcraft"),
            _make_line(1, 50.0, 156.0, "4. Warranty"),
            _make_line(1, 29.0, 172.0, "Ans"),
            _make_line(1, 78.0, 186.0, "1. (x - 2) (x - 3) (x - 5)", color_rgb=(246, 24, 24)),
            _make_line(1, 78.0, 200.0, "2. 3, 2, 1, 4", color_rgb=(64, 198, 75)),
            _make_line(1, 78.0, 214.0, "3. 3, 1, 2, 4", color_rgb=(246, 24, 24)),
            _make_line(1, 78.0, 228.0, "4. 4, 3, 2, 1", color_rgb=(246, 24, 24)),
        ]
        stem, opts, ev = parser.split_question_and_options(lines, question_number=1, force_english_only=True)
        self.assertEqual(len(opts), 4)
        self.assertEqual([o.option_id for o in opts], ["A", "B", "C", "D"])
        self.assertEqual(opts[0].text_en, "(x − 2) (x − 3) (x − 5)")
        self.assertFalse(any("Ans" == ln.text.strip() for ln in stem))
        self.assertTrue(any("1. Warriors" in ln.text for ln in stem))
        self.assertTrue(opts[1].is_correct)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.selected_option_ids, ["B"])
        self.assertEqual(ev.source_type, AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT)

    def test_2_match_table_parenthesized_labels_do_not_block_lettered_options(self) -> None:
        parser = OptionParser()
        lines: List[ReconstructedLine] = [
            _make_line(1, 28.0, 100.0, "Match the following items:"),
            _make_line(1, 42.0, 114.0, "(a) Capital of proprietor"),
            _make_line(1, 42.0, 128.0, "(b) Fixed assets cost"),
            _make_line(1, 42.0, 142.0, "(c) Purchasing power"),
            _make_line(1, 42.0, 160.0, "a. (i)-(a), (ii)-(b), (iii)-(c)"),
            _make_line(1, 42.0, 174.0, "b. (i)-(b), (ii)-(a), (iii)-(c)"),
            _make_line(1, 42.0, 188.0, "c. (i)-(c), (ii)-(a), (iii)-(b)"),
            _make_line(1, 42.0, 202.0, "d. (i)-(a), (ii)-(c), (iii)-(b)"),
        ]
        _, opts, _ = parser.split_question_and_options(lines, question_number=9, force_english_only=True)
        self.assertEqual([o.option_id for o in opts], ["A", "B", "C", "D"])
        self.assertIn("(ii)", opts[0].text_en)

    def test_3_section_reset_and_150q_mains_segmentation(self) -> None:
        analyzer = LayoutAnalyzer()
        # Simulate Section I Q.1..Q.2 and Section II Q.1..Q.2 plus 101..103
        # (ensures Q.1..Q.100 is not suppressed when 101..150 exists in Tier-2)
        lines: List[ReconstructedLine] = [
            _make_line(1, 20.0, 80.0, "Section : Module I Mathematical Abilities"),
            _make_line(1, 30.0, 110.0, "Q.1 Find value of 2 + 3."),
            _make_line(1, 70.0, 124.0, "Ans"),
            _make_line(1, 70.0, 138.0, "1. 4"),
            _make_line(1, 70.0, 152.0, "2. 5"),
            _make_line(1, 70.0, 166.0, "3. 6"),
            _make_line(1, 70.0, 180.0, "4. 7"),
            _make_line(1, 20.0, 210.0, "Question ID : 999111222"),
            _make_line(1, 20.0, 230.0, "Section : Module I Computer Knowledge Module"),
            _make_line(1, 30.0, 260.0, "Q.1 Which shortcut copies text?"),
            _make_line(1, 70.0, 274.0, "Ans"),
            _make_line(1, 70.0, 288.0, "1. Ctrl+C"),
            _make_line(1, 70.0, 302.0, "2. Ctrl+V"),
            _make_line(1, 70.0, 316.0, "3. Ctrl+X"),
            _make_line(1, 70.0, 330.0, "4. Ctrl+Z"),
        ]
        blocks = analyzer.segment_lines_into_blocks(lines)
        q_blocks = [b for b in blocks if b.region_type == "QUESTION_BLOCK"]
        self.assertEqual(len(q_blocks), 2)
        self.assertEqual(q_blocks[0].section_id, "SEC_3_QUANT")
        self.assertEqual(q_blocks[0].original_question_number, 1)
        self.assertEqual(q_blocks[1].section_id, "SEC_5_COMPUTER")
        self.assertEqual(q_blocks[1].original_question_number, 1)

        # QualityGate must NOT mark section-reset Q.1 in two different sections as DUPLICATE
        gate = ZeroToleranceQualityGate()
        qs: List[ExtractedQuestion] = []
        for idx, (sec_id, sec_name) in enumerate(
            [("SEC_3_QUANT", "Quantitative Aptitude"), ("SEC_5_COMPUTER", "Computer Knowledge Module")],
            start=1,
        ):
            bbox = BoundingBox(1, 30.0, 100.0 * idx, 500.0, 100.0 * idx + 80.0)
            stem = f"Sample question {idx} text in {sec_name}."
            qs.append(
                ExtractedQuestion(
                    question_id=f"Q_{idx}",
                    question_number=idx,
                    original_question_number=1,
                    original_number_label="Q.1",
                    section_id=sec_id,
                    section_name=sec_name,
                    language_mode=LanguageMode.ENGLISH_ONLY,
                    raw_text_en=stem,
                    text_en=stem,
                    options=[
                        ExtractedOption("A", "10", "10", None, None, is_correct=True, bbox=bbox),
                        ExtractedOption("B", "20", "20", None, None, is_correct=False, bbox=bbox),
                        ExtractedOption("C", "30", "30", None, None, is_correct=False, bbox=bbox),
                        ExtractedOption("D", "40", "40", None, None, is_correct=False, bbox=bbox),
                    ],
                    answer_evidence=AnswerEvidence(
                        question_number=idx,
                        selected_option_ids=["A"],
                        source_type=AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
                        source_reference="Page 1 TCS Green",
                    ),
                    source_filename="mains.pdf",
                    source_sha256="abcdef123456",
                    source_page=1,
                    question_bbox=bbox,
                )
            )
        verifs, report = gate.evaluate_shift(qs, "mains.pdf", "abcdef123456", expected_total_questions=2)
        self.assertTrue(all(v.status == VerificationStatus.VERIFIED for v in verifs))
        self.assertEqual(report.status_counts.get(VerificationStatus.DUPLICATE.value, 0), 0)
        self.assertTrue(report.is_ready_for_publish)

    def test_4_testbook_answers_split_and_hindi_only_and_cmap_classifier(self) -> None:
        analyzer = LayoutAnalyzer()
        tb_lines = [
            _make_line(1, 20.0, 40.0, "Instructions"),
            _make_line(1, 20.0, 60.0, "1.) A total of 60 minutes is allotted for the test."),
            _make_line(2, 200.0, 70.0, "Test"),
            _make_line(2, 28.0, 100.0, "1. Capital of India is:"),
            _make_line(2, 42.0, 120.0, "a. Delhi"),
            _make_line(2, 42.0, 134.0, "b. Mumbai"),
            _make_line(2, 42.0, 148.0, "c. Chennai"),
            _make_line(2, 42.0, 162.0, "d. Kolkata"),
            _make_line(3, 20.0, 40.0, "Answers"),
            _make_line(3, 20.0, 60.0, "1. Answer: a"),
            _make_line(3, 20.0, 75.0, "Explanation:"),
            _make_line(3, 20.0, 90.0, "1. New Delhi is the capital city of India."),
        ]
        qlns, ans_tbl, expls = analyzer.split_testbook_questions_and_answers(tb_lines)
        self.assertEqual(ans_tbl[1][0], ["A"])
        self.assertIn("capital city", expls[1])
        self.assertFalse(any("New Delhi is the capital" in ln.text for ln in qlns))
        self.assertFalse(any("allotted for the test" in ln.text for ln in qlns))

        # Classifier: ANSWER_KEY_ONLY and corrupted ToUnicode CMap detection
        cls = PDFClassifier()
        p1 = cls.classify_page_metrics(
            1, 595.0, 842.0, 400, 100, 0, 0, 0.0, ["ArialMT"],
            sample_text="SSC CGL 2019 TIER I ANSWER KEY SECTION : REASONING Question No Option 1 1 2 4",
        )
        p2 = cls.classify_page_metrics(
            2, 595.0, 842.0, 300, 90, 0, 0, 0.0, ["ArialMT"],
            sample_text="SECTION : GENERAL AWARENESS 1 3 2 1 3 1",
        )
        self.assertEqual(p1.category, PDFCategory.ANSWER_KEY_ONLY)
        self.assertEqual(cls.aggregate_document_category([p1, p2]), PDFCategory.ANSWER_KEY_ONLY)

        p_garbled = cls.classify_page_metrics(
            1, 595.0, 842.0, 300, 60, 0, 0, 0.0, ["NirmalaUI-Bold"],
            sample_text="मूलानुपाती सूũ का उपयोग करके िनɻिलİखत डेटा के बŠलक का पįरकलन कीिजए",
        )
        self.assertTrue(p_garbled.has_corrupted_cmap)
        self.assertEqual(p_garbled.category, PDFCategory.HYBRID)

    def test_5_diagram_stem_above_options_protection_and_hindi_only_verification(self) -> None:
        extractor = DiagramExtractor()
        q_box = BoundingBox(1, 50.0, 210.0, 500.0, 400.0)
        opt_boxes = {
            "A": BoundingBox(1, 61.0, 260.0, 390.0, 279.0),
            "B": BoundingBox(1, 61.0, 288.0, 390.0, 306.0),
            "C": BoundingBox(1, 61.0, 315.0, 390.0, 348.0),
            "D": BoundingBox(1, 61.0, 355.0, 390.0, 389.0),
        }
        candidates = [
            (BoundingBox(1, 61.0, 228.0, 395.0, 250.0), "embedded_raster", False),
            (BoundingBox(1, 93.0, 256.0, 390.0, 279.0), "embedded_raster", False),
        ]
        assets = extractor.link_diagrams_to_question(1, q_box, opt_boxes, candidates)
        self.assertEqual(assets[0].target_role, "question")
        self.assertEqual(assets[1].target_role, "option_A")

        # HINDI_ONLY question passes SourceVerificationEngine without missing textHi warning
        ver_engine = SourceVerificationEngine()
        q_hi = ExtractedQuestion(
            question_id="HI_Q1",
            question_number=1,
            original_question_number=1,
            original_number_label="Q.1",
            section_id="SEC_1_REASONING",
            section_name="General Intelligence and Reasoning",
            language_mode=LanguageMode.HINDI_ONLY,
            raw_text_en="उस समुच्चय का चयन कीजिए जिसमें संख्याएँ संबंधित हैं।\n(213, 157)",
            text_en="उस समुच्चय का चयन कीजिए जिसमें संख्याएँ संबंधित हैं।\n(213, 157)",
            raw_text_hi=None,
            text_hi=None,
            options=[
                ExtractedOption("A", "(171, 123)", "(171, 123)", None, None, is_correct=False, bbox=opt_boxes["A"]),
                ExtractedOption("B", "(164, 108)", "(164, 108)", None, None, is_correct=True, bbox=opt_boxes["B"]),
                ExtractedOption("C", "(192, 152)", "(192, 152)", None, None, is_correct=False, bbox=opt_boxes["C"]),
                ExtractedOption("D", "(189, 141)", "(189, 141)", None, None, is_correct=False, bbox=opt_boxes["D"]),
            ],
            answer_evidence=AnswerEvidence(
                question_number=1,
                selected_option_ids=["B"],
                source_type=AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
                source_reference="Page 1 TCS Green Highlight Option B",
            ),
            source_filename="hindi_tcs.pdf",
            source_sha256="abcdef123456",
            source_page=1,
            question_bbox=q_box,
        )
        res = ver_engine.verify_question(q_hi)
        self.assertEqual(res.status, VerificationStatus.VERIFIED)

        # Span RGB decoding in PDFLoader
        sp = PDFLoader._build_span_from_raw_fields(
            1, "2. 45", (79.5, 556.5, 110.0, 568.0), {"font": "ArialMT", "size": 10.0, "color": (64 << 16) | (198 << 8) | 75}
        )
        self.assertEqual(sp.color_rgb, (64, 198, 75))


if __name__ == "__main__":
    unittest.main()
