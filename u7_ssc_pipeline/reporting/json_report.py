"""
Structured JSON Verification & Quality Audit Report Writer (`reporting/json_report.py`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from models.correction_record import CorrectionRecord
from models.extracted_question import ExtractedQuestion
from models.pipeline_status import ShiftQualityReport
from models.verification_result import QuestionVerificationResult


class JSONReportWriter:
    """Serializes full verification, self-correction, and 9-layer gate telemetry to JSON."""

    def build_report_dict(
        self,
        questions: List[ExtractedQuestion],
        verifications: List[QuestionVerificationResult],
        quality_report: ShiftQualityReport,
        correction_records: Optional[List[CorrectionRecord]] = None,
    ) -> Dict[str, Any]:
        return {
            "shiftQualityReport": quality_report.to_dict(),
            "questionVerifications": [v.to_dict() for v in verifications],
            "correctionHistory": [
                c.to_dict() for c in (correction_records or [])
            ],
            "sourceTraceIndex": [
                {
                    "questionNumber": q.question_number,
                    "questionId": q.question_id,
                    "sourcePage": q.source_page,
                    "bbox": q.question_bbox.to_dict() if q.question_bbox else None,
                    "extractionMethod": q.extraction_method.value,
                }
                for q in questions
            ],
        }

    def write_report(
        self,
        output_path: Path | str,
        questions: List[ExtractedQuestion],
        verifications: List[QuestionVerificationResult],
        quality_report: ShiftQualityReport,
        correction_records: Optional[List[CorrectionRecord]] = None,
    ) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.build_report_dict(
            questions=questions,
            verifications=verifications,
            quality_report=quality_report,
            correction_records=correction_records,
        )
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return path
