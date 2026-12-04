"""
Regression Tests for the 01 October 2026 Tier-1 Shift 1 Pilot (`tests/regression/test_pilot_2026_10_01_shift1.py`).
Tests all 5 known failure modes reported from the pilot audit:
1. Detached KaTeX/vector mathematical expressions.
2. Matrix diagram detection & clustering.
3. Option crops (6pt safety padding preventing edge truncation).
4. Multi-line option boundaries.
5. Rich formatting detection (vector underlines & Flutter markers without HTML `<u>` tags).
6. Pilot baseline distribution simulation:
   Total questions: 100 | VERIFIED: 76 | MISMATCH: 15 | NEEDS_REVIEW: 9 | MISSING: 0 | DUPLICATE: 0 -> Shift BLOCKED,
   followed by autonomous self-correction of deterministic errors.

NOTE: Synthetic fixtures in this file are used ONLY for isolated software regression testing
and are never included in production question output or represented as real exam questions.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PipelineConfig
from core.diagram_extractor import DiagramExtractor
from core.option_parser import OptionParser
from core.quality_gate import ZeroToleranceQualityGate
from core.self_correction_engine import SelfCorrectionEngine
from core.source_verification_engine import SourceVerificationEngine
from core.text_extractor import ReconstructedLine
from models.extracted_question import (
    AnswerEvidence,
    AnswerSourceType,
    BoundingBox,
    ExtractedOption,
    ExtractedQuestion,
    ExtractionMethod,
    LanguageMode,
)
from models.pipeline_status import ShiftPublishStatus
from models.verification_result import VerificationStatus


def _make_clean_test_question(q_num: int) -> ExtractedQuestion:
    """Helper creating a synthetic unit-test question fixture."""
    is_en_sec = 76 <= q_num <= 100
    sec_id = (
        "SEC_1_REASONING"
        if q_num <= 25
        else "SEC_2_GA"
        if q_num <= 50
        else "SEC_3_QUANT"
        if q_num <= 75
        else "SEC_4_ENGLISH"
    )
    sec_name = (
        "General Intelligence and Reasoning"
        if q_num <= 25
        else "General Awareness"
        if q_num <= 50
        else "Quantitative Aptitude"
        if q_num <= 75
        else "English Comprehension"
    )
    lang = LanguageMode.ENGLISH_ONLY if is_en_sec else LanguageMode.BILINGUAL_EN_HI

    opts = [
        ExtractedOption(
            option_id=oid,
            raw_text_en=f"Option {oid} value for Q{q_num}",
            text_en=f"Option {oid} value for Q{q_num}",
            raw_text_hi=None if is_en_sec else f"विकल्प {oid} मान Q{q_num}",
            text_hi=None if is_en_sec else f"विकल्प {oid} मान Q{q_num}",
            is_correct=(oid == "B"),
            bbox=BoundingBox(1, 50.0, 200.0 + idx * 20, 300.0, 215.0 + idx * 20),
        )
        for idx, oid in enumerate(("A", "B", "C", "D"))
    ]

    return ExtractedQuestion(
        question_id=f"TEST_PILOT_Q{q_num:03d}",
        question_number=q_num,
        original_number_label=f"Q.{q_num}",
        section_id=sec_id,
        section_name=sec_name,
        language_mode=lang,
        raw_text_en=f"Unit test fixture stem for question {q_num}",
        text_en=f"Unit test fixture stem for question {q_num}",
        raw_text_hi=None if is_en_sec else f"प्रश्न {q_num} के लिए परीक्षण पाठ",
        text_hi=None if is_en_sec else f"प्रश्न {q_num} के लिए परीक्षण पाठ",
        options=opts,
        answer_evidence=AnswerEvidence(
            question_number=q_num,
            selected_option_ids=["B"],
            source_type=AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
            source_reference=f"Page {(q_num - 1) // 4 + 1} official highlight",
        ),
        source_filename="SSC_CGL_01_Oct_2026_Tier1_Shift1_Fixture.pdf",
        source_sha256="a" * 64,
        source_page=(q_num - 1) // 4 + 1,
        question_bbox=BoundingBox((q_num - 1) // 4 + 1, 40.0, 100.0, 520.0, 320.0),
        extraction_method=ExtractionMethod.PYMUPDF_SPANS,
    )


class TestPilot20261001Shift1Regressions(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PipelineConfig()
        self.option_parser = OptionParser()
        self.diagram_extractor = DiagramExtractor(self.config)
        self.verifier = SourceVerificationEngine(self.config)
        self.self_correction = SelfCorrectionEngine(self.config, self.verifier)
        self.quality_gate = ZeroToleranceQualityGate(self.config, self.verifier)

    def test_regression_1_multiline_option_boundaries(self) -> None:
        """Verify that multi-line options (statement lists and wrapped bilingual lines) are never truncated."""
        lines = [
            ReconstructedLine(1, "Which of the following statements are correct?", BoundingBox(1, 40, 100, 400, 115)),
            ReconstructedLine(1, "(A) Only statement I is correct", BoundingBox(1, 40, 130, 350, 145)),
            ReconstructedLine(1, "and statement II is false.", BoundingBox(1, 55, 146, 320, 160)),
            ReconstructedLine(1, "केवल कथन I सही है और कथन II गलत है।", BoundingBox(1, 55, 162, 340, 176)),
            ReconstructedLine(1, "(B) ✓ Both statements I and II", BoundingBox(1, 40, 185, 350, 200)),
            ReconstructedLine(1, "are independently correct.", BoundingBox(1, 55, 201, 320, 215)),
            ReconstructedLine(1, "(C) Neither statement I nor II", BoundingBox(1, 40, 225, 350, 240)),
            ReconstructedLine(1, "(D) Only statement II is correct", BoundingBox(1, 40, 250, 350, 265)),
        ]
        stem, options, evidence = self.option_parser.split_question_and_options(
            lines, question_number=14, force_english_only=False
        )
        self.assertEqual(len(stem), 1)
        self.assertEqual(len(options), 4)
        self.assertTrue(options[0].is_multiline)
        self.assertIn("and statement II is false.", options[0].text_en)
        self.assertEqual(options[0].text_hi, "केवल कथन I सही है और कथन II गलत है।")
        self.assertTrue(options[1].is_correct)
        self.assertIn("are independently correct.", options[1].text_en)
        self.assertIsNotNone(evidence)
        self.assertEqual(evidence.selected_option_ids, ["B"])

    def test_regression_2_matrix_diagram_clustering_and_option_crop_padding(self) -> None:
        """Verify that 16+ vector grid segments cluster into a single matrix diagram and option crops receive 6pt padding."""
        drawings = []
        # Create a 4x4 grid (20 vector rectangles) inside (100, 300) -> (220, 420)
        for r in range(4):
            for c in range(5):
                x0 = 100.0 + c * 24.0
                y0 = 300.0 + r * 24.0
                drawings.append({"rect": (x0, y0, x0 + 24.0, y0 + 24.0)})

        clusters = self.diagram_extractor.cluster_vector_drawings(page_number=2, drawings=drawings)
        self.assertEqual(len(clusters), 1)
        cluster_bbox, is_matrix = clusters[0]
        self.assertTrue(is_matrix)
        self.assertAlmostEqual(cluster_bbox.x0, 100.0)
        self.assertAlmostEqual(cluster_bbox.y0, 300.0)

        # Verify option crop padding prevents clipping
        padded = self.diagram_extractor.pad_option_crop_bbox(cluster_bbox, pad_pt=6.0)
        self.assertAlmostEqual(padded.x0, 94.0)
        self.assertAlmostEqual(padded.y0, 294.0)
        self.assertAlmostEqual(padded.x1, cluster_bbox.x1 + 6.0)
        self.assertAlmostEqual(padded.y1, cluster_bbox.y1 + 6.0)

    def test_regression_3_pilot_distribution_76_15_9_and_self_correction(self) -> None:
        """
        Reproduce the exact 01 Oct 2026 Tier-1 Shift 1 pilot profile:
        100 questions: 76 VERIFIED, 15 MISMATCH (LaTeX/HTML/Hindi-null errors), 9 NEEDS_REVIEW (low OCR confidence).
        Verify that:
        1. Before self-correction, the shift is BLOCKED with exact counts (76 VERIFIED, 15 MISMATCH, 9 NEEDS_REVIEW).
        2. The SelfCorrectionEngine deterministically resolves the 15 recoverable MISMATCH cases into VERIFIED
           while keeping the 9 low-OCR-confidence cases in NEEDS_REVIEW (never silently upgrading them).
        """
        questions: List[ExtractedQuestion] = [
            _make_clean_test_question(i) for i in range(1, 101)
        ]

        # Inject 15 MISMATCH cases (Q51..Q65 have raw LaTeX residue in text_en before self-correction)
        for q_num in range(51, 66):
            q = questions[q_num - 1]
            q.raw_text_en = rf"Evaluate \frac{{x^2 + {q_num}}}{{\sqrt{{3}}}} \times 2"
            q.text_en = rf"Evaluate \frac{{x^2 + {q_num}}}{{\sqrt{{3}}}} \times 2"

        # Inject 9 NEEDS_REVIEW cases (Q67..Q75 have low OCR confidence < 0.82)
        for q_num in range(67, 76):
            q = questions[q_num - 1]
            q.ocr_confidence = 0.68

        per_q_initial, initial_report = self.quality_gate.evaluate_shift(
            questions=questions,
            source_filename="SSC_CGL_01_Oct_2026_Tier1_Shift1_Fixture.pdf",
            source_sha256="a" * 64,
            expected_total_questions=100,
        )

        self.assertEqual(initial_report.publish_status, ShiftPublishStatus.BLOCKED)
        self.assertEqual(initial_report.status_counts[VerificationStatus.VERIFIED.value], 76)
        self.assertEqual(initial_report.status_counts[VerificationStatus.MISMATCH.value], 15)
        self.assertEqual(initial_report.status_counts[VerificationStatus.NEEDS_REVIEW.value], 9)
        self.assertEqual(initial_report.status_counts[VerificationStatus.MISSING.value], 0)
        self.assertEqual(initial_report.status_counts[VerificationStatus.DUPLICATE.value], 0)

        # Run SelfCorrectionEngine across all 100 questions
        after_questions: List[ExtractedQuestion] = []
        for q, ver in zip(questions, per_q_initial):
            fixed_q, _, _ = self.self_correction.attempt_self_correction(q, ver)
            after_questions.append(fixed_q)

        _, post_report = self.quality_gate.evaluate_shift(
            questions=after_questions,
            source_filename="SSC_CGL_01_Oct_2026_Tier1_Shift1_Fixture.pdf",
            source_sha256="a" * 64,
            expected_total_questions=100,
        )

        # The 15 MISMATCH math cases are deterministically repaired (76 + 15 = 91 VERIFIED),
        # while the 9 low-OCR-confidence cases remain NEEDS_REVIEW so the shift stays safely BLOCKED.
        self.assertEqual(post_report.status_counts[VerificationStatus.VERIFIED.value], 91)
        self.assertEqual(post_report.status_counts[VerificationStatus.MISMATCH.value], 0)
        self.assertEqual(post_report.status_counts[VerificationStatus.NEEDS_REVIEW.value], 9)
        self.assertEqual(post_report.publish_status, ShiftPublishStatus.BLOCKED)

    def test_regression_4_real_raw_source_lines_option_reextraction(self) -> None:
        """
        Verify that SelfCorrectionEngine genuinely re-extracts missing options from raw_source_lines
        rather than merely re-normalizing the existing broken question.
        """
        broken_q = _make_clean_test_question(12)
        broken_q.raw_source_lines = [
            "Which of the following is an alkali metal?",
            "निम्नलिखित में से कौन एक क्षार धातु है?",
            "(A) Calcium / कैल्शियम",
            "(B) ✓ Sodium / सोडियम",
            "(C) Aluminium / एल्युमिनियम",
            "(D) Iron / लोहा",
        ]
        broken_q.raw_text_en = "Which of the following is an alkali metal?"
        broken_q.text_en = "Which of the following is an alkali metal?"
        broken_q.raw_text_hi = "निम्नलिखित में से कौन एक क्षार धातु है?"
        broken_q.text_hi = "निम्नलिखित में से कौन एक क्षार धातु है?"
        # Simulate broken initial parse that only extracted 2 options (A and B)
        broken_q.options = broken_q.options[:2]
        broken_q.expected_option_count = 4

        initial_ver = self.verifier.verify_question(broken_q)
        self.assertEqual(initial_ver.status, VerificationStatus.MISMATCH)

        fixed_q, final_ver, corr_rec = self.self_correction.attempt_self_correction(
            broken_q, initial_ver
        )
        self.assertEqual(final_ver.status, VerificationStatus.VERIFIED)
        self.assertTrue(corr_rec.accepted_correction)
        self.assertEqual(len(fixed_q.options), 4)
        self.assertEqual(fixed_q.options[1].text_en, "Sodium")
        self.assertEqual(fixed_q.options[1].text_hi, "सोडियम")
        self.assertTrue(fixed_q.options[1].is_correct)

    def test_regression_5_multi_source_disagreement_and_numeric_preservation(self) -> None:
        """
        Verify that SourceVerificationEngine flags disagreement between native/OCR/Gemini Vision
        channels and blocks questions where numeric values were altered despite high text similarity.
        """
        q = _make_clean_test_question(5)
        q.raw_text_en = "If a train travels 120 km in 2 hours, find its average speed."
        q.text_en = "If a train travels 180 km in 2 hours, find its average speed."  # Altered 120 -> 180
        ver = self.verifier.verify_question(q)
        self.assertEqual(ver.status, VerificationStatus.MISMATCH)
        self.assertTrue(any("numeric" in err.lower() for err in ver.blocking_errors))

        # Test multi-source disagreement warning
        q2 = _make_clean_test_question(6)
        q2.native_extracted_text = "Find the value of 24 × 5."
        q2.ocr_extracted_text = "Find the value of 34 × 5."  # OCR misread 24 as 34
        ver2 = self.verifier.verify_question(q2)
        self.assertEqual(ver2.status, VerificationStatus.NEEDS_REVIEW)

    def test_regression_6_reconstructed_line_self_correction_and_none_svg_options_no_crash(self) -> None:
        """
        Verify Bug #1 and Bug #2 fixes:
        1. `SelfCorrectionEngine` accepts `raw_source_lines` containing `ReconstructedLine` objects
           (as populated by `QuestionParser.parse_single_question_block`) without crashing with
           `AttributeError: 'ReconstructedLine' object has no attribute 'strip'`.
        2. `SourceVerificationEngine` verifies a visual question (`is_visual=True`) where `svg_options=None`
           without crashing with `TypeError: object of type 'NoneType' has no len()`.
        """
        # Bug #1 regression check: raw_source_lines holds ReconstructedLine instances
        bbox = BoundingBox(1, 32.0, 120.0, 520.0, 240.0)
        q_bug1 = _make_clean_test_question(1)
        q_bug1.raw_source_lines = [
            ReconstructedLine(1, "Find the Odd word out:", bbox),
            ReconstructedLine(1, "विषम शब्द चुनें:", bbox),
            ReconstructedLine(1, "(A) Rs. 1080 (1080 रुपये)", bbox),
            ReconstructedLine(1, "(B) Rs. 1240 (1240 रुपये)", bbox),
            ReconstructedLine(1, "(C) Rs. 1420 (1420 रुपये)", bbox),
            ReconstructedLine(1, "(D) Rs. 1680 (1680 रुपये) Correct Ans: C", bbox),
        ]
        # Force MULTILINE_OPTION_BOUNDARY by dropping option D initially
        q_bug1.options = q_bug1.options[:3]
        q_bug1.expected_option_count = 4
        q_bug1.answer_evidence = AnswerEvidence(
            question_number=1,
            selected_option_ids=["C"],
            source_type=AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
            source_reference="Page 1 Correct Ans: C",
        )

        ver_initial = self.verifier.verify_question(q_bug1)
        self.assertEqual(ver_initial.status, VerificationStatus.MISMATCH)
        fixed_q, ver_final, corr_rec = self.self_correction.attempt_self_correction(
            q_bug1, ver_initial
        )
        self.assertEqual(len(fixed_q.options), 4)
        self.assertEqual(fixed_q.options[0].text_en, "Rs. 1080")
        self.assertEqual(fixed_q.options[0].text_hi, "1080 रुपये")
        self.assertEqual(fixed_q.options[3].text_en, "Rs. 1680")
        self.assertNotIn("Correct Ans", fixed_q.options[3].text_en)

        # Bug #2 regression check: is_visual=True with svg_options=None
        q_bug2 = _make_clean_test_question(2)
        q_bug2.is_visual = True
        q_bug2.svg_options = None
        q_bug2.diagram_assets = []
        ver_vis = self.verifier.verify_question(q_bug2)
        self.assertEqual(ver_vis.status, VerificationStatus.NEEDS_REVIEW)

    def test_regression_7_real_pymupdf_pdf_process_pdf_file_end_to_end(self) -> None:
        """
        Bug #10 Fix: Build a real PDF binary (using PyMuPDF `fitz.open()` when installed,
        or a `%PDF-1.4` binary with raw PyMuPDF page dictionaries in headless CI) and run
        `U7SSCPipeline().process_pdf_file()` end-to-end on disk.
        Exercises:
        - Page chrome filtering (`Your Personal Exams Guide`, `Q 201-225`, `Page 1 / 1`)
        - High-range question numbering (`201.`, `202.`, `203.`) with numbered sub-items (`1.`, `2.`)
          inside Q.201 that must NOT cause spurious question splits
        - Prepp Type3 bold spans (`Type3 (379 0 R)`, `flags=0`)
        - Option row vertical jitter (`(B)` at `y=167.6` vs `(A)` at `y=168.0`)
        - Balanced-parenthesis trailing Hindi options (`(A) Rs. 1080 (1080 रुपये)`)
        - Right-column `Correct Ans: B` extraction without leaking into Option D
        - 4x5 Vector Matrix diagram (`20` vector rects) clustered and saved as 300-DPI PNG
        - Vector horizontal underline directly beneath `RESILIENT` converted to `__RESILIENT__`
        - Authoritative `FullTest.js` schema validation (`_id`, `order`, `section`, `sectionHi`, `type`, `options[].imageUrl`)
        """
        import tempfile
        from unittest.mock import patch
        from models.source_document import PageClassification, PDFCategory, SourceDocumentMetadata
        from pipeline import U7SSCPipeline

        has_fitz = False
        try:
            import fitz  # type: ignore
            has_fitz = True
        except ImportError:
            has_fitz = False

        deva_font_candidates = [
            Path("C:/Windows/Fonts/Nirmala.ttf"),
            Path("C:/Windows/Fonts/mangal.ttf"),
            Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
            Path("/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf"),
        ]
        deva_font_path = next((p for p in deva_font_candidates if p.exists()), None)
        use_real_fitz = has_fitz and (deva_font_path is not None)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pdf_file = tmp_path / "ssc_cgl_oct_1_2026_shift1_real_sample.pdf"

            if use_real_fitz:
                import fitz  # type: ignore

                assert deva_font_path is not None
                deva_font = str(deva_font_path)
                doc = fitz.open()
                page = doc.new_page(width=595, height=842)
                page.insert_text((36, 42), "Your Personal Exams Guide - 01 Oct 2026 Shift 1", fontsize=10)
                page.insert_text((480, 42), "Q 201-225", fontsize=10)

                page.insert_text((32, 115), "201. Consider the following statements regarding weight:", fontsize=11)
                page.insert_text((48, 132), "1. Packet A weighs 10 gram", fontsize=10)
                page.insert_text((48, 147), "2. Packet B weighs 10 gram", fontsize=10)
                page.insert_text((32, 158), "भार के संबंध में निम्नलिखित कथनों पर विचार करें:", fontfile=deva_font, fontname="deva", fontsize=10)
                page.insert_text((36, 168), "(A) Rs. 1080 (1080 रुपये)", fontfile=deva_font, fontname="deva", fontsize=10)
                page.insert_text((240, 167.6), "(B) Rs. 1240 (1240 रुपये)", fontfile=deva_font, fontname="deva", fontsize=10)
                page.insert_text((36, 188), "(C) Rs. 1420 (1420 रुपये)", fontfile=deva_font, fontname="deva", fontsize=10)
                page.insert_text((240, 188), "(D) Rs. 1680 (1680 रुपये)", fontfile=deva_font, fontname="deva", fontsize=10)
                page.insert_text((500, 188), "Correct Ans: B", fontsize=10)

                page.insert_text((32, 225), "202. Study the given matrix figure and find the missing number:", fontsize=11)
                page.insert_text((32, 236), "दी गई आव्यूह आकृति का अध्ययन करें और लुप्त संख्या ज्ञात करें:", fontfile=deva_font, fontname="deva", fontsize=10)
                for r in range(4):
                    for c in range(5):
                        rx0 = 120.0 + c * 18.0
                        ry0 = 242.0 + r * 18.0
                        page.draw_rect(fitz.Rect(rx0, ry0, rx0 + 18.0, ry0 + 18.0), color=(0, 0, 0), width=0.8)
                page.insert_text((36, 335), "(A) 15", fontsize=10)
                page.insert_text((180, 335), "(B) 25", fontsize=10)
                page.insert_text((36, 355), "(C) 35", fontsize=10)
                page.insert_text((180, 355), "(D) 45", fontsize=10)
                page.insert_text((500, 355), "Correct Ans: A", fontsize=10)

                page.insert_text((32, 395), "Section : English Comprehension", fontsize=11)
                page.insert_text((32, 420), "203. Select the synonym of the word RESILIENT in the sentence.", fontsize=11)
                text_instances = page.search_for("RESILIENT")
                if text_instances:
                    r_box = text_instances[0]
                    page.draw_line(
                        fitz.Point(r_box.x0, r_box.y1 + 0.8),
                        fitz.Point(r_box.x1, r_box.y1 + 0.8),
                        color=(0, 0, 0),
                        width=1.0,
                    )
                page.insert_text((36, 445), "(A) Fragile", fontsize=10)
                page.insert_text((180, 445), "(B) Weak", fontsize=10)
                page.insert_text((36, 465), "(C) Strong", fontsize=10)
                page.insert_text((180, 465), "(D) Rigid", fontsize=10)
                page.insert_text((500, 465), "Correct Ans: C", fontsize=10)
                page.insert_text((260, 860), "Page 1 / 1", fontsize=9)
                doc.save(str(pdf_file))
                doc.close()
            else:
                pdf_file.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n")

            cfg = PipelineConfig()
            cfg.paths.working_dir = tmp_path
            cfg.paths.output_cbt_dir = tmp_path / "cbt_output"
            cfg.paths.reports_dir = tmp_path / "reports"
            cfg.paths.checkpoint_dir = tmp_path / "checkpoints"
            cfg.paths.sqlite_db_path = tmp_path / "db" / "u7_real_pdf_test.db"
            cfg.ai.enable_ai = False

            pipeline = U7SSCPipeline(cfg)

            if not use_real_fitz:
                # Provide the exact PyMuPDF raw page dictionary structure (with Type3 bold, vector rects,
                # vector underline, row jitter, and page chrome) so process_pdf_file() runs its full page loop!
                matrix_drawings = [
                    {"rect": (120.0 + c * 18.0, 242.0 + r * 18.0, 138.0 + c * 18.0, 260.0 + r * 18.0), "items": [("re",)]}
                    for r in range(4)
                    for c in range(5)
                ]
                underline_drawing = [
                    {"rect": (220.0, 421.0, 285.0, 421.8), "items": [("l",)]}
                ]
                raw_page_dict = {
                    "page_number": 1,
                    "width": 595.0,
                    "height": 842.0,
                    "drawings": matrix_drawings + underline_drawing,
                    "vector_drawing_count": len(matrix_drawings) + 1,
                    "image_list": [],
                    "image_bboxes": [
                        {"xref": 99, "bbox": (200.0, 400.0, 390.0, 480.0)}
                    ],
                    "backend": "pymupdf",
                    "text_dict": {
                        "blocks": [
                            {
                                "type": 0,
                                "lines": [
                                    {"spans": [{"text": "Your Personal Exams Guide - 01 Oct 2026 Shift 1", "bbox": (36.0, 35.0, 320.0, 46.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "Q 201-225", "bbox": (480.0, 35.0, 540.0, 46.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "201. Consider the following statements regarding weight:", "bbox": (32.0, 110.0, 420.0, 122.0), "font": "Helvetica", "size": 11.0, "flags": 0}]},
                                    {"spans": [{"text": "1. Packet A weighs 10 gram", "bbox": (48.0, 126.0, 250.0, 137.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "2. Packet B weighs 10 gram", "bbox": (48.0, 140.0, 250.0, 151.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "भार के संबंध में निम्नलिखित कथनों पर विचार करें:", "bbox": (32.0, 152.0, 350.0, 163.0), "font": "Mangal", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(B) Rs. 1240 (1240 रुपये)", "bbox": (240.0, 167.6, 410.0, 178.6), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(A) Rs. 1080 (1080 रुपये)", "bbox": (36.0, 168.0, 210.0, 179.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(C) Rs. 1420 (1420 रुपये)", "bbox": (36.0, 185.0, 210.0, 196.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(D) Rs. 1680 (1680 रुपये)", "bbox": (240.0, 185.0, 410.0, 196.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "Correct Ans: B", "bbox": (500.0, 185.2, 575.0, 196.2), "font": "Helvetica-Bold", "size": 10.0, "flags": 16}]},
                                    {"spans": [{"text": "202. Study the given matrix figure and find the missing number:", "bbox": (32.0, 215.0, 450.0, 227.0), "font": "Helvetica", "size": 11.0, "flags": 0}]},
                                    {"spans": [{"text": "दी गई आव्यूह आकृति का अध्ययन करें और लुप्त संख्या ज्ञात करें:", "bbox": (32.0, 228.0, 420.0, 239.0), "font": "Mangal", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(A) 15", "bbox": (36.0, 335.0, 100.0, 346.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(B) 25", "bbox": (180.0, 335.0, 240.0, 346.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(C) 35", "bbox": (36.0, 355.0, 100.0, 366.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(D) 45", "bbox": (180.0, 355.0, 240.0, 366.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "Correct Ans: A", "bbox": (500.0, 355.0, 575.0, 366.0), "font": "Helvetica-Bold", "size": 10.0, "flags": 16}]},
                                    {"spans": [{"text": "Section : English Comprehension", "bbox": (32.0, 390.0, 280.0, 402.0), "font": "Helvetica-Bold", "size": 11.0, "flags": 16}]},
                                    {
                                        "spans": [
                                            {"text": "203. Select the synonym of the word", "bbox": (32.0, 410.0, 216.0, 421.0), "font": "Helvetica", "size": 11.0, "flags": 0},
                                            {"text": "RESILIENT", "bbox": (220.0, 410.0, 285.0, 421.0), "font": "Type3 (379 0 R)", "size": 11.0, "flags": 0},
                                            {"text": "in the sentence.", "bbox": (289.0, 410.0, 390.0, 421.0), "font": "Helvetica", "size": 11.0, "flags": 0},
                                        ]
                                    },
                                    {"spans": [{"text": "(A) Fragile", "bbox": (36.0, 445.0, 110.0, 456.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(B) Weak", "bbox": (180.0, 445.0, 250.0, 456.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(C) Strong", "bbox": (36.0, 465.0, 110.0, 476.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "(D) Rigid", "bbox": (180.0, 465.0, 250.0, 476.0), "font": "Helvetica", "size": 10.0, "flags": 0}]},
                                    {"spans": [{"text": "Correct Ans: C", "bbox": (500.0, 465.0, 575.0, 476.0), "font": "Helvetica-Bold", "size": 10.0, "flags": 16}]},
                                    {"spans": [{"text": "Page 1 / 1", "bbox": (260.0, 860.0, 320.0, 870.0), "font": "Helvetica", "size": 9.0, "flags": 0}]},
                                ],
                            }
                        ]
                    },
                }
                fake_meta = SourceDocumentMetadata(
                    file_path=str(pdf_file),
                    filename=pdf_file.name,
                    sha256_hash="7" * 64,
                    file_size_bytes=2048,
                    total_pages=1,
                    overall_category=PDFCategory.TEXT_BASED,
                    page_classifications=[
                        PageClassification(
                            page_number=1,
                            category=PDFCategory.TEXT_BASED,
                            width=595.0,
                            height=842.0,
                            char_count=620,
                            word_count=110,
                            image_count=0,
                            vector_drawing_count=21,
                            image_coverage_ratio=0.0,
                            has_devanagari_unicode=True,
                            has_katex_or_math_fonts=False,
                            detected_fonts=["Helvetica", "Mangal", "Type3 (379 0 R)"],
                            recommended_method="pymupdf_spans",
                        )
                    ],
                )
                with (
                    patch.object(pipeline.classifier, "classify_pdf_file", return_value=fake_meta),
                    patch.object(pipeline.loader, "extract_page_raw_dict", return_value=raw_page_dict),
                    patch.object(pipeline.loader, "render_page_region_png_bytes", return_value=b"\x89PNG\r\n\x1a\n_300DPI_CROP"),
                ):
                    artifact = pipeline.process_pdf_file(pdf_file, expected_total_questions=3)
            else:
                artifact = pipeline.process_pdf_file(pdf_file, expected_total_questions=3)

            # Exactly 3 questions parsed (numbered sub-items 1. and 2. did NOT inflate question count!)
            self.assertEqual(len(artifact.questions), 3)
            self.assertEqual(
                [q.original_question_number for q in artifact.questions],
                [201, 202, 203],
            )

            # Q1 (Orig Q.201): Correct Ans: B extracted and stripped from Option D, balanced parenthetical Hindi split
            q1 = artifact.questions[0]
            self.assertIsNotNone(q1.answer_evidence)
            assert q1.answer_evidence is not None
            self.assertEqual(q1.answer_evidence.selected_option_ids, ["B"])
            self.assertEqual([o.option_id for o in q1.options], ["A", "B", "C", "D"])
            self.assertEqual(q1.options[0].text_en, "Rs. 1080")
            self.assertEqual(q1.options[0].text_hi, "1080 रुपये")
            self.assertNotIn("Correct Ans", q1.options[3].text_en)

            # Q2 (Orig Q.202): Matrix diagram clustered and saved as 300-DPI PNG
            q2_mat = artifact.questions[1]
            self.assertTrue(q2_mat.is_visual)
            self.assertGreaterEqual(len(q2_mat.diagram_assets), 1)
            self.assertTrue(q2_mat.diagram_assets[0].is_matrix_diagram)
            self.assertTrue(Path(q2_mat.diagram_assets[0].file_path or "").exists())

            # Q3 (Orig Q.203): Vector underline + Prepp Type3 bold detected and formatted as __RESILIENT__ / **__RESILIENT__**
            q3_en = artifact.questions[2]
            self.assertEqual(q3_en.language_mode, LanguageMode.ENGLISH_ONLY)
            self.assertIsNone(q3_en.text_hi)
            self.assertIn("__RESILIENT__", q3_en.text_en)
            self.assertTrue(q3_en.options[2].is_correct)

            # Schema validation passes FullTest.js compliance
            self.assertTrue(
                artifact.schema_validation.is_valid,
                f"Schema validation errors: {artifact.schema_validation.errors}",
            )
            self.assertTrue(artifact.schema_validation.fulltest_schema_compliant)


if __name__ == "__main__":
    unittest.main()


