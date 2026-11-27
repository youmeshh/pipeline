"""
Batch & Resumable SSC CGL PDF Directory Runner (`scripts/run_batch.py`)
Designed for Antigravity to execute on the user's Windows 10 machine against:
`D:\\SSC_PYQ_PDFs\\SSC_CGL\\` (or a pilot subset via `--limit`).

Features:
- Discovers `.pdf` files in deterministic alphabetical order
- Skips already `COMPLETED_READY` files when `--resume` is active
- Enforces page-level garbage collection and memory safety on 7.8 GB RAM systems
- Never modifies original PDF files
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PipelineConfig  # noqa: E402
from core.pdf_loader import compute_file_sha256  # noqa: E402
from pipeline import U7SSCPipeline  # noqa: E402


def run_batch(
    source_dir: Path,
    limit: int = 1,
    resume: bool = True,
    disable_ai: bool = False,
) -> Dict[str, Any]:
    cfg = PipelineConfig()
    cfg.paths.source_pdf_dir = source_dir
    if disable_ai:
        cfg.ai.enable_ai = False

    pipeline = U7SSCPipeline(cfg)
    if not source_dir.exists():
        return {
            "status": "SOURCE_DIR_NOT_FOUND",
            "source_dir": str(source_dir),
            "message": "Directory does not exist on this machine. Antigravity must configure U7_SOURCE_PDF_DIR on Windows.",
            "processed_files": [],
        }

    pdf_files = sorted(source_dir.rglob("*.pdf"))
    if limit > 0:
        pdf_files = pdf_files[:limit]

    results: List[Dict[str, Any]] = []
    for pdf_path in pdf_files:
        sha = compute_file_sha256(pdf_path)
        if resume:
            ckpt = pipeline.database.load_checkpoint(sha)
            if ckpt and ckpt.get("status") == "COMPLETED_READY":
                results.append(
                    {
                        "filename": pdf_path.name,
                        "sha256": sha,
                        "status": "SKIPPED_ALREADY_READY",
                    }
                )
                continue

        artifact = pipeline.process_pdf_file(pdf_path)
        results.append(
            {
                "filename": pdf_path.name,
                "sha256": sha,
                "publish_status": artifact.quality_report.publish_status.value,
                "verified_count": artifact.quality_report.status_counts.get(
                    "VERIFIED", 0
                ),
                "extracted_count": artifact.quality_report.extracted_total_questions,
                "cbt_output_path": artifact.cbt_output_path,
                "reports": artifact.report_paths,
            }
        )

    return {
        "status": "BATCH_COMPLETE",
        "source_dir": str(source_dir),
        "total_discovered": len(pdf_files),
        "processed_files": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch runner for U7 Academy SSC CGL PDF-to-CBT Pipeline"
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default="D:\\SSC_PYQ_PDFs\\SSC_CGL",
        help="Root directory containing SSC CGL PDFs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Maximum number of PDFs to process in this run (0 = all).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-process files even if already marked COMPLETED_READY in checkpoint DB.",
    )
    parser.add_argument(
        "--disable-ai",
        action="store_true",
        help="Disable selective Gemini API calls.",
    )
    args = parser.parse_args()
    summary = run_batch(
        source_dir=Path(args.source_dir),
        limit=args.limit,
        resume=not args.no_resume,
        disable_ai=args.disable_ai,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
