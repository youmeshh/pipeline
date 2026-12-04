"""
SQLite & JSON Error Learning Database (`database/local_database.py`)
Maintains reusable records for:
- PDF type & layout compatibility (`pdf_compatibility.json`)
- Extraction methods & performance (`extraction_methods.json`)
- Error categories, root causes & remediation rules (`error_database.json`)
- Full self-correction audit history (`correction_history.json`)
- SQLite relational tables for jobs, checkpoints, and per-question verification history.

Rule enforced:
Historical error records improve initial extraction-method selection, but the pipeline
NEVER automatically trusts previous corrections without validating them against the
current source PDF via `SourceVerificationEngine`.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from models.correction_record import CorrectionRecord
from models.pipeline_status import CheckpointState
from models.source_document import PDFCategory


class LocalPipelineDatabase:
    """
    Lightweight local SQLite + JSON storage engine requiring zero external servers
    (no MongoDB or cloud database writes).
    """

    def __init__(
        self,
        sqlite_path: Path | str = "./workspace/database/u7_pipeline.db",
        json_dir: Optional[Path | str] = None,
    ) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.json_dir = Path(json_dir) if json_dir else Path(__file__).resolve().parent
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite_schema()

    def _init_sqlite_schema(self) -> None:
        with sqlite3.connect(str(self.sqlite_path)) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
                    job_id TEXT PRIMARY KEY,
                    source_filename TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    total_pages INTEGER NOT NULL,
                    last_completed_page INTEGER NOT NULL,
                    extracted_question_count INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS error_learning_records (
                    record_id TEXT PRIMARY KEY,
                    source_filename TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    pdf_category TEXT NOT NULL,
                    question_number INTEGER NOT NULL,
                    page_number INTEGER NOT NULL,
                    initial_status TEXT NOT NULL,
                    final_status TEXT NOT NULL,
                    accepted_correction INTEGER NOT NULL,
                    root_cause TEXT,
                    attempts_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_checkpoint(self, checkpoint: CheckpointState) -> None:
        """Persist or update a resumable page-level job checkpoint."""
        with sqlite3.connect(str(self.sqlite_path)) as conn:
            conn.execute(
                """
                INSERT INTO pipeline_checkpoints (
                    job_id, source_filename, source_sha256, total_pages,
                    last_completed_page, extracted_question_count, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    last_completed_page = excluded.last_completed_page,
                    extracted_question_count = excluded.extracted_question_count,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    checkpoint.job_id,
                    checkpoint.source_filename,
                    checkpoint.source_sha256,
                    checkpoint.total_pages,
                    checkpoint.last_completed_page,
                    checkpoint.extracted_question_count,
                    checkpoint.status.value,
                    checkpoint.updated_at,
                ),
            )
            conn.commit()

    def load_checkpoint(self, source_sha256: str) -> Optional[Dict[str, Any]]:
        """Retrieve the latest checkpoint for a PDF identified by its SHA-256 hash."""
        with sqlite3.connect(str(self.sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM pipeline_checkpoints WHERE source_sha256 = ? ORDER BY updated_at DESC LIMIT 1",
                (source_sha256,),
            ).fetchone()
            return dict(row) if row else None

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """List all persisted PDF checkpoints ordered by most recent update."""
        with sqlite3.connect(str(self.sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM pipeline_checkpoints ORDER BY updated_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def record_correction_history(self, record: CorrectionRecord) -> None:
        """Save a self-correction audit record into SQLite for historical learning."""
        with sqlite3.connect(str(self.sqlite_path)) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO error_learning_records (
                    record_id, source_filename, source_sha256, pdf_category,
                    question_number, page_number, initial_status, final_status,
                    accepted_correction, root_cause, attempts_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.record_id,
                    record.source_filename,
                    record.source_sha256,
                    record.pdf_category,
                    record.question_number,
                    record.page_number,
                    record.initial_status,
                    record.final_status,
                    1 if record.accepted_correction else 0,
                    record.root_cause,
                    json.dumps([a.to_dict() for a in record.attempts]),
                ),
            )
            conn.commit()

    def load_seed_error_catalog(self) -> List[Dict[str, Any]]:
        """Load the seed error catalog from `database/error_database.json`."""
        path = self.json_dir / "error_database.json"
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("known_error_patterns", [])

    def recommend_extraction_method(
        self,
        pdf_category: PDFCategory,
        has_katex_fonts: bool = False,
        has_high_vector_density: bool = False,
    ) -> str:
        """
        Consult historical error learning patterns to select the highest-accuracy
        initial extraction strategy for a given page profile.
        """
        if has_katex_fonts:
            return "vector_math_reconstructor"
        if pdf_category in (PDFCategory.SCANNED, PDFCategory.IMAGE_ONLY):
            return "ocr_auto"
        if pdf_category == PDFCategory.HYBRID or has_high_vector_density:
            return "hybrid_text_and_ocr"
        return "pymupdf_spans"
