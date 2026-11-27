"""
CSV Tabular Verification Summary Writer (`reporting/csv_report.py`)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

from models.extracted_question import ExtractedQuestion
from models.verification_result import QuestionVerificationResult


class CSVReportWriter:
    """Writes a tabular CSV summary of all extracted questions and their verification status."""

    HEADERS = [
        "question_number",
        "question_id",
        "section_id",
        "language_mode",
        "source_page",
        "extraction_method",
        "verification_status",
        "option_count",
        "answer_option",
        "answer_source",
        "has_math",
        "is_visual",
        "was_self_corrected",
        "blocking_errors",
    ]

    def write_report(
        self,
        output_path: Path | str,
        questions: List[ExtractedQuestion],
        verifications: List[QuestionVerificationResult],
    ) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ver_map: Dict[int, QuestionVerificationResult] = {
            v.question_number: v for v in verifications
        }

        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(self.HEADERS)
            for q in questions:
                v = ver_map.get(q.question_number)
                ans_opts = (
                    ",".join(q.answer_evidence.selected_option_ids)
                    if q.answer_evidence
                    else ""
                )
                ans_src = (
                    q.answer_evidence.source_type.value
                    if q.answer_evidence
                    else "UNRESOLVED"
                )
                writer.writerow(
                    [
                        q.question_number,
                        q.question_id,
                        q.section_id,
                        q.language_mode.value,
                        q.source_page,
                        q.extraction_method.value,
                        v.status.value if v else "UNKNOWN",
                        len(q.options),
                        ans_opts,
                        ans_src,
                        q.has_math_expressions,
                        q.is_visual,
                        v.was_self_corrected if v else False,
                        " | ".join(v.blocking_errors) if v else "",
                    ]
                )
        return path
