"""
End-to-End Integration Tests for Pipeline, Checkpointing, and HTML/JSON/CSV Reporting
(`tests/integration/test_end_to_end_pipeline.py`).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PipelineConfig
from core.layout_analyzer import LayoutAnalyzer
from core.question_parser import QuestionParser
from core.text_extractor import ReconstructedLine
from models.extracted_question import BoundingBox, LanguageMode
from models.pipeline_status import CheckpointState, PipelineJobStatus
from models.source_document import PDFCategory, SourceDocumentMetadata
from pipeline import U7SSCPipeline


class TestEndToEndPipeline(unittest.TestCase):
    def test_end_to_end_parsing_verification_and_report_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            cfg = PipelineConfig()
            cfg.paths.working_dir = tmp_path
            cfg.paths.output_cbt_dir = tmp_path / "cbt_output"
            cfg.paths.reports_dir = tmp_path / "reports"
            cfg.paths.checkpoint_dir = tmp_path / "checkpoints"
            cfg.paths.sqlite_db_path = tmp_path / "db" / "u7_test.db"

            pipeline = U7SSCPipeline(cfg)

            # Test SQLite checkpoint persistence
            ckpt = CheckpointState(
                job_id="JOB_TEST_001",
                source_filename="Sample_Shift.pdf",
                source_sha256="c" * 64,
                total_pages=10,
                last_completed_page=5,
                extracted_question_count=20,
                status=PipelineJobStatus.IN_PROGRESS,
            )
            pipeline.database.save_checkpoint(ckpt)
            loaded_ckpt = pipeline.database.load_checkpoint("c" * 64)
            self.assertIsNotNone(loaded_ckpt)
            assert loaded_ckpt is not None
            self.assertEqual(loaded_ckpt["last_completed_page"], 5)

            # Build synthetic raw lines for a 2-question mini-shift to test full pipeline flow
            lines = [
                ReconstructedLine(1, "Section : Quantitative Aptitude", BoundingBox(1, 40, 40, 300, 55)),
                ReconstructedLine(
                    1,
                    r"Q.1 If $x^2 + y^2 = 25$, find $x \times y$ when $x = 3$ and $y = 4$. / यदि $x^2 + y^2 = 25$ है, तो $x = 3$ और $y = 4$ होने पर $x \times y$ ज्ञात कीजिए।",
                    BoundingBox(1, 40, 70, 500, 95),
                ),
                ReconstructedLine(1, "(A) 10", BoundingBox(1, 40, 105, 150, 120)),
                ReconstructedLine(1, "(B) ✓ 12", BoundingBox(1, 40, 125, 150, 140)),
                ReconstructedLine(1, "(C) 14", BoundingBox(1, 40, 145, 150, 160)),
                ReconstructedLine(1, "(D) 16", BoundingBox(1, 40, 165, 150, 180)),
                ReconstructedLine(1, "Section : English Comprehension", BoundingBox(1, 40, 200, 300, 215)),
                ReconstructedLine(
                    1,
                    "Q.2 Select the most appropriate synonym of the word <u>ABUNDANT</u>.",
                    BoundingBox(1, 40, 230, 500, 245),
                ),
                ReconstructedLine(1, "(A) Scarce", BoundingBox(1, 40, 255, 150, 270)),
                ReconstructedLine(1, "(B) Meagre", BoundingBox(1, 40, 275, 150, 290)),
                ReconstructedLine(1, "(C) ✓ Plentiful", BoundingBox(1, 40, 295, 150, 310)),
                ReconstructedLine(1, "(D) Rare", BoundingBox(1, 40, 315, 150, 330)),
            ]

            analyzer = LayoutAnalyzer()
            blocks = analyzer.segment_lines_into_blocks(lines)
            parser = QuestionParser(cfg)
            questions = parser.parse_blocks_into_questions(
                blocks=blocks,
                source_filename="Sample_Shift.pdf",
                source_sha256="c" * 64,
            )
            self.assertEqual(len(questions), 2)

            doc_meta = SourceDocumentMetadata(
                filename="Sample_Shift.pdf",
                file_path=str(tmp_path / "Sample_Shift.pdf"),
                sha256_hash="c" * 64,
                file_size_bytes=4096,
                total_pages=1,
                overall_category=PDFCategory.TEXT_BASED,
            )

            artifact = pipeline.process_extracted_questions(
                doc_metadata=doc_meta,
                questions=questions,
                expected_total_questions=2,
                write_outputs=True,
            )

            self.assertTrue(artifact.quality_report.is_ready_for_publish)
            self.assertEqual(artifact.questions[0].text_en, "If x² + y² = 25, find x × y when x = 3 and y = 4.")
            self.assertIsNotNone(artifact.questions[0].text_hi)
            self.assertIsNone(artifact.questions[1].text_hi)
            self.assertIn("__ABUNDANT__", artifact.questions[1].text_en)

            # Verify HTML, JSON, CSV reports and CBT JSON were written to disk
            self.assertTrue(Path(artifact.report_paths["html"]).exists())
            self.assertTrue(Path(artifact.report_paths["json"]).exists())
            self.assertTrue(Path(artifact.report_paths["csv"]).exists())
            assert artifact.cbt_output_path is not None
            self.assertTrue(Path(artifact.cbt_output_path).exists())

            cbt_disk = json.loads(Path(artifact.cbt_output_path).read_text(encoding="utf-8"))
            self.assertEqual(len(cbt_disk["questions"]), 2)
            self.assertEqual(len(cbt_disk["sections"]), 2)
            self.assertNotIn("questions", cbt_disk["sections"][0])
            self.assertEqual(cbt_disk["questions"][0]["order"], 1)
            self.assertEqual(cbt_disk["questions"][0]["type"], "single")
            self.assertIn("totalQuestions", cbt_disk["sections"][0])


if __name__ == "__main__":
    unittest.main()
