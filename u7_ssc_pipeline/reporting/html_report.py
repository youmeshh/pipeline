"""
Side-by-Side HTML Verification Report Generator (`reporting/html_report.py`)
Generates a standalone, self-contained HTML report displaying:
- 9-Layer Zero-Tolerance Quality Gate status (`READY` vs `BLOCKED`)
- Source PDF filename, SHA-256 hash, coverage, and traceability percentage
- Side-by-side comparison for every question:
  • Original raw PDF text, numbering, and bounding box coordinates
  • Extracted U7 CBT English & Hindi text, options A-D, math normalization, and verification status
  • Self-correction history and blocking discrepancy notes
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List, Optional

from models.correction_record import CorrectionRecord
from models.extracted_question import ExtractedQuestion
from models.pipeline_status import ShiftQualityReport
from models.verification_result import QuestionVerificationResult


class HTMLVerificationReportWriter:
    """Renders side-by-side HTML verification reports for human and QA audit."""

    def render_html(
        self,
        questions: List[ExtractedQuestion],
        verifications: List[QuestionVerificationResult],
        quality_report: ShiftQualityReport,
        correction_records: Optional[List[CorrectionRecord]] = None,
    ) -> str:
        ver_map: Dict[int, QuestionVerificationResult] = {
            v.question_number: v for v in verifications
        }
        corr_map: Dict[int, CorrectionRecord] = {
            c.question_number: c for c in (correction_records or [])
        }

        gate_color = (
            "#16a34a" if quality_report.is_ready_for_publish else "#dc2626"
        )

        rows_html: List[str] = []
        for q in questions:
            v = ver_map.get(q.question_number)
            c = corr_map.get(q.question_number)
            status_str = v.status.value if v else "UNKNOWN"
            bbox_str = (
                f"Page {q.source_page} ({q.question_bbox.x0:.1f}, {q.question_bbox.y0:.1f}, "
                f"{q.question_bbox.x1:.1f}, {q.question_bbox.y1:.1f})"
                if q.question_bbox
                else f"Page {q.source_page}"
            )
            raw_opts = "<br/>".join(
                f"<b>({html.escape(o.option_id)})</b> {html.escape(o.raw_text_en)}"
                for o in q.options
            )
            cbt_opts = "<br/>".join(
                f"<b>({html.escape(o.option_id)})</b> {html.escape(o.text_en)}"
                + (
                    f" / <i>{html.escape(o.text_hi)}</i>"
                    if o.text_hi
                    else ""
                )
                + (" <strong>[CORRECT]</strong>" if o.is_correct else "")
                for o in q.options
            )
            issues_list = (v.blocking_errors + v.review_warnings) if v else []
            issues_html = (
                "<ul>"
                + "".join(f"<li>{html.escape(i)}</li>" for i in issues_list)
                + "</ul>"
                if issues_list
                else "<span>None</span>"
            )
            corr_html = (
                f"Attempts: {len(c.attempts)} | Accepted: {c.accepted_correction}"
                if c and c.attempts
                else "0 attempts"
            )

            rows_html.append(
                f"""
                <tr>
                    <td><b>Q{q.question_number}</b><br/><small>{html.escape(q.original_number_label)}</small><br/><small>{html.escape(q.section_id)}</small></td>
                    <td><small>{html.escape(bbox_str)}<br/>Method: {html.escape(q.extraction_method.value)}</small></td>
                    <td>
                        <div><b>Raw EN:</b> {html.escape(q.raw_text_en)}</div>
                        <div><b>Raw HI:</b> {html.escape(q.raw_text_hi or 'NULL')}</div>
                        <hr/>
                        <div>{raw_opts}</div>
                    </td>
                    <td>
                        <div><b>CBT EN:</b> {html.escape(q.text_en)}</div>
                        <div><b>CBT HI:</b> {html.escape(q.text_hi if q.text_hi is not None else 'NULL (Strictly Enforced)')}</div>
                        <hr/>
                        <div>{cbt_opts}</div>
                    </td>
                    <td>
                        <b>{html.escape(status_str)}</b><br/>
                        <small>{corr_html}</small>
                        {issues_html}
                    </td>
                </tr>
                """
            )

        layer_rows = "".join(
            f"<tr><td>Layer {lr.layer_number}</td><td>{html.escape(lr.layer_name)}</td>"
            f"<td><b>{'PASS' if lr.passed else 'FAIL'}</b> ({html.escape(lr.status.value)})</td>"
            f"<td>{html.escape('; '.join(lr.issues) or 'All checks passed')}</td></tr>"
            for lr in quality_report.shift_layer_results
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>U7 Academy Zero-Tolerance Verification Report — {html.escape(quality_report.source_filename)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; color: #0f172a; background: #f8fafc; }}
  h1, h2 {{ margin-bottom: 8px; }}
  .summary {{ background: #ffffff; border: 1px solid #cbd5e1; padding: 16px; margin-bottom: 24px; }}
  .gate-status {{ font-size: 1.25rem; font-weight: 700; color: {gate_color}; }}
  table {{ width: 100%; border-collapse: collapse; background: #ffffff; margin-bottom: 24px; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
</style>
</head>
<body>
  <h1>U7 Academy SSC CGL — Side-by-Side Source Verification Report</h1>
  <div class="summary">
    <div class="gate-status">Final Publishing Gate: {html.escape(quality_report.publish_status.value)}</div>
    <p>
      <b>Source PDF:</b> {html.escape(quality_report.source_filename)} &middot;
      <b>SHA-256:</b> <code>{html.escape(quality_report.source_sha256)}</code> &middot;
      <b>Coverage:</b> {quality_report.source_coverage_percent:.1f}% &middot;
      <b>Traceability:</b> {quality_report.traceability_percent:.1f}%
    </p>
    <p>
      <b>Extracted:</b> {quality_report.extracted_total_questions} / {quality_report.expected_total_questions} &middot;
      <b>VERIFIED:</b> {quality_report.status_counts.get('VERIFIED', 0)} &middot;
      <b>MISMATCH:</b> {quality_report.status_counts.get('MISMATCH', 0)} &middot;
      <b>NEEDS_REVIEW:</b> {quality_report.status_counts.get('NEEDS_REVIEW', 0)} &middot;
      <b>MISSING:</b> {quality_report.status_counts.get('MISSING', 0)} &middot;
      <b>DUPLICATE:</b> {quality_report.status_counts.get('DUPLICATE', 0)}
    </p>
  </div>

  <h2>9-Layer Zero-Tolerance Quality Gate Summary</h2>
  <table>
    <thead>
      <tr><th>Layer</th><th>Validation Domain</th><th>Outcome</th><th>Details</th></tr>
    </thead>
    <tbody>
      {layer_rows}
    </tbody>
  </table>

  <h2>Side-by-Side Source vs. CBT Question Comparison</h2>
  <table>
    <thead>
      <tr>
        <th style="width:8%">Question</th>
        <th style="width:14%">Source Trace</th>
        <th style="width:32%">Original PDF Source Evidence</th>
        <th style="width:32%">Extracted U7 CBT Output</th>
        <th style="width:14%">Verification &amp; Audit</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
</body>
</html>"""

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
        html_str = self.render_html(
            questions=questions,
            verifications=verifications,
            quality_report=quality_report,
            correction_records=correction_records,
        )
        path.write_text(html_str, encoding="utf-8")
        return path
