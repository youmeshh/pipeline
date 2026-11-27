"""
Unified Report Generator Coordinator (`core/report_generator.py`)
Coordinates side-by-side HTML verification reports, structured JSON audit artifacts,
and CSV tabular summaries via the `reporting/` package.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from config import PipelineConfig
from models.correction_record import CorrectionRecord
from models.extracted_question import ExtractedQuestion
from models.pipeline_status import ShiftQualityReport
from models.verification_result import QuestionVerificationResult
from reporting.csv_report import CSVReportWriter
from reporting.html_report import HTMLVerificationReportWriter
from reporting.json_report import JSONReportWriter


class ReportGenerator:
    """
    Generates complete audit and verification reports (HTML side-by-side comparison,
    JSON full audit log, and CSV question summary) for a processed shift.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.html_writer = HTMLVerificationReportWriter()
        self.json_writer = JSONReportWriter()
        self.csv_writer = CSVReportWriter()

    def generate_all_reports(
        self,
        output_dir: Path | str,
        shift_id: str,
        questions: List[ExtractedQuestion],
        verifications: List[QuestionVerificationResult],
        quality_report: ShiftQualityReport,
        correction_records: Optional[List[CorrectionRecord]] = None,
    ) -> Dict[str, str]:
        """
        Write HTML, JSON, and CSV verification reports to `output_dir` and return
        a dictionary mapping report format to file path.
        """
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        corrections = correction_records or []

        html_path = target_dir / f"{shift_id}_verification_report.html"
        json_path = target_dir / f"{shift_id}_quality_audit.json"
        csv_path = target_dir / f"{shift_id}_question_summary.csv"

        self.html_writer.write_report(
            output_path=html_path,
            questions=questions,
            verifications=verifications,
            quality_report=quality_report,
            correction_records=corrections,
        )
        self.json_writer.write_report(
            output_path=json_path,
            questions=questions,
            verifications=verifications,
            quality_report=quality_report,
            correction_records=corrections,
        )
        self.csv_writer.write_report(
            output_path=csv_path,
            questions=questions,
            verifications=verifications,
        )

        return {
            "html": str(html_path),
            "json": str(json_path),
            "csv": str(csv_path),
        }
