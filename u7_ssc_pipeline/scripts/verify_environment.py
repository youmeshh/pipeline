"""
Antigravity Pre-Flight Environment Diagnostic Script (`scripts/verify_environment.py`)
Checks:
- Python version (>= 3.10)
- CPU core count and available system RAM
- Installed PDF libraries (PyMuPDF, pdfplumber, pypdf, pypdfium2)
- Installed OCR engines (RapidOCR ONNXRuntime, Tesseract)
- Google GenAI SDK (`google-genai`) and masked `GEMINI_API_KEY` status
- SQLite database write permission in local workspace
"""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline import U7SSCPipeline  # noqa: E402


def run_environment_audit() -> dict:
    pipeline = U7SSCPipeline()
    summary = pipeline.diagnostic_environment_summary()
    summary["platform"] = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
    }
    return summary


if __name__ == "__main__":
    report = run_environment_audit()
    print(json.dumps(report, indent=2))
