"""
Portable Codebase Archive Exporter (`scripts/export_portable_zip.py`)
Packages the complete `u7_ssc_pipeline/` engineering codebase into a clean,
self-contained `.zip` archive excluding `__pycache__`, `.pyc`, `.env`, and runtime temp files.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import List

EXCLUDED_DIRS = {"__pycache__", ".pytest_cache", "workspace", ".venv", "venv", ".git"}
EXCLUDED_EXTENSIONS = {".pyc", ".pyo", ".db", ".sqlite", ".sqlite3"}
EXCLUDED_FILES = {".env", ".DS_Store", "Thumbs.db"}


def create_portable_zip(
    pipeline_root: Path, output_zip_path: Path
) -> List[str]:
    """Create a portable ZIP archive of `pipeline_root` at `output_zip_path`."""
    output_zip_path.parent.mkdir(parents=True, exist_ok=True)
    archived_files: List[str] = []

    with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(pipeline_root.rglob("*")):
            if file_path.is_dir():
                continue
            rel_parts = file_path.relative_to(pipeline_root).parts
            if any(part in EXCLUDED_DIRS for part in rel_parts):
                continue
            if file_path.suffix in EXCLUDED_EXTENSIONS:
                continue
            if file_path.name in EXCLUDED_FILES:
                continue

            arcname = f"u7_ssc_pipeline/{file_path.relative_to(pipeline_root).as_posix()}"
            zf.write(file_path, arcname=arcname)
            archived_files.append(arcname)

    return archived_files


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    default_out = root.parent / "public" / "u7_ssc_pipeline_v1.0.0.zip"
    files = create_portable_zip(root, default_out)
    print(f"Exported {len(files)} files to {default_out}")
