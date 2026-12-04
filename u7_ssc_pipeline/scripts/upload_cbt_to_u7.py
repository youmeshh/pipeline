#!/usr/bin/env python3
"""
U7 Academy CBT-to-Backend & S3 Image Uploader (`scripts/upload_cbt_to_u7.py`)

Bridges verified pipeline outputs (`*.cbt.json` + local `assets/*.png`) to the
U7 Academy Node.js backend:
  1. Logs into the Admin/Staff auth endpoint to obtain an access token.
  2. Resolves target `examCourseId` (explicit `--exam-course-id` or auto-matched by `--exam-name`).
  3. Uploads every unique local diagram/option image referenced inside `questions[]`
     to `POST /test/assets/upload` (which stores compressed WebP images in AWS S3)
     and rewrites `imageUrl` / `options[].imageUrl` / `explanationImageUrl` to HTTPS URLs.
  4. Calls `POST /test/full-tests/import-cbt` with duplicate protection and section normalization.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

DEFAULT_BASE_URL = "https://api.u7academy.com/api/v1"

logger = logging.getLogger("u7_ssc_pipeline.uploader")


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def _strip_trailing_slash(url: str) -> str:
    return url.rstrip("/")


def login_admin(base_url: str, email: str, password: str) -> str:
    url = f"{_strip_trailing_slash(base_url)}/auth/login"
    resp = requests.post(
        url,
        json={"email": email, "password": password},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Admin login failed ({resp.status_code}): {resp.text[:300]}")
    body = resp.json()
    token = (body.get("data") or {}).get("accessToken") or (body.get("data") or {}).get("token")
    if not token:
        raise RuntimeError(f"Admin login response missing accessToken: {list(body.keys())}")
    return str(token)


def resolve_exam_course_id(base_url: str, headers: Dict[str, str], exam_name: str) -> str:
    url = f"{_strip_trailing_slash(base_url)}/test/courses?limit=100"
    resp = requests.get(url, headers=headers, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to list exam courses ({resp.status_code}): {resp.text[:300]}")
    courses = resp.json().get("data") or []
    target = exam_name.strip().lower()
    for c in courses:
        if str(c.get("title") or "").strip().lower() == target:
            return str(c["_id"])
    for c in courses:
        if target in str(c.get("title") or "").strip().lower():
            return str(c["_id"])
    available = [c.get("title") for c in courses]
    raise RuntimeError(f"ExamCourse '{exam_name}' not found. Available: {available}")


def _resolve_asset_file(raw_path: str, cbt_file: Path, pipeline_root: Path) -> Optional[Path]:
    if not raw_path or raw_path.startswith(("http://", "https://")):
        return None
    cand = Path(raw_path)
    if cand.is_file():
        return cand
    for base in (cbt_file.parent, cbt_file.parent.parent, pipeline_root, pipeline_root / "output" / "cbt"):
        joined = base / raw_path
        if joined.is_file():
            return joined
    # Also try matching by asset relative suffix (`assets/...`)
    norm = raw_path.replace("\\", "/")
    if "assets/" in norm:
        suffix = norm[norm.index("assets/") :]
        for base in (cbt_file.parent, pipeline_root / "output" / "cbt"):
            joined = base / suffix
            if joined.is_file():
                return joined
    return None


def upload_asset_to_s3(
    base_url: str,
    headers: Dict[str, str],
    file_path: Path,
    cache: Dict[str, str],
) -> str:
    resolved_key = str(file_path.resolve())
    if resolved_key in cache:
        return cache[resolved_key]

    url = f"{_strip_trailing_slash(base_url)}/test/assets/upload"
    mime = "image/png" if file_path.suffix.lower() == ".png" else "image/jpeg"
    with file_path.open("rb") as fh:
        resp = requests.post(
            url,
            headers=headers,
            files={"image": (file_path.name, fh, mime)},
            timeout=60,
        )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Asset upload failed for {file_path.name} ({resp.status_code}): {resp.text[:300]}")
    s3_url = ((resp.json().get("data") or {}).get("url") or "").strip()
    if not s3_url:
        raise RuntimeError(f"Empty S3 URL returned for {file_path.name}")
    cache[resolved_key] = s3_url
    return s3_url


def rewrite_and_upload_assets(
    payload: Dict[str, Any],
    cbt_file: Path,
    pipeline_root: Path,
    base_url: str,
    headers: Dict[str, str],
    dry_run: bool = False,
) -> Tuple[Dict[str, Any], int, List[str]]:
    patched = copy.deepcopy(payload)
    upload_cache: Dict[str, str] = {}
    uploaded_count = 0
    missing_assets: List[str] = []

    def process_url(raw_val: Optional[str]) -> Optional[str]:
        nonlocal uploaded_count
        if not raw_val or not isinstance(raw_val, str):
            return raw_val
        raw_val = raw_val.strip()
        if not raw_val or raw_val.startswith(("http://", "https://")):
            return raw_val
        asset_path = _resolve_asset_file(raw_val, cbt_file, pipeline_root)
        if asset_path is None:
            missing_assets.append(raw_val)
            return raw_val
        if dry_run:
            return f"https://s3.dry-run.local/{asset_path.name}"
        before_len = len(upload_cache)
        s3_url = upload_asset_to_s3(base_url, headers, asset_path, upload_cache)
        if len(upload_cache) > before_len:
            uploaded_count += 1
        return s3_url

    for q in patched.get("questions", []):
        q["imageUrl"] = process_url(q.get("imageUrl"))
        q["explanationImageUrl"] = process_url(q.get("explanationImageUrl"))
        for opt in q.get("options", []):
            opt["imageUrl"] = process_url(opt.get("imageUrl"))

    return patched, uploaded_count, missing_assets


def import_cbt_file(
    cbt_file: Path,
    base_url: str,
    headers: Dict[str, str],
    exam_course_id: str,
    pipeline_root: Path,
    publish: bool = False,
    overwrite: bool = False,
    allow_needs_review: bool = False,
    free_preview: bool = False,
    title_override: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    raw_payload = json.loads(cbt_file.read_text(encoding="utf-8"))
    meta = raw_payload.get("examMetadata") or raw_payload.get("metadata") or {}
    pub_status = str(meta.get("publishStatus") or "BLOCKED").upper()
    if pub_status != "READY" and not allow_needs_review:
        logger.warning("Skipping %s: publishStatus=%s (use --allow-needs-review to force)", cbt_file.name, pub_status)
        return {"file": cbt_file.name, "skipped": True, "reason": f"publishStatus={pub_status}"}

    patched, uploaded_assets, missing = rewrite_and_upload_assets(
        raw_payload, cbt_file, pipeline_root, base_url, headers, dry_run=dry_run
    )
    if missing:
        logger.warning("%s has %d unresolved local asset path(s): %s", cbt_file.name, len(missing), missing[:3])

    req_body: Dict[str, Any] = {
        "examCourseId": exam_course_id,
        "type": "previous_year",
        "status": "published" if publish else "draft",
        "overwriteExisting": overwrite,
        "isFreePreview": free_preview,
        "metadata": patched.get("examMetadata") or patched.get("metadata") or {},
        "sections": patched.get("sections") or [],
        "questions": patched.get("questions") or [],
    }
    if title_override:
        req_body["title"] = title_override

    if dry_run:
        logger.info(
            "[DRY-RUN] %s -> questions=%d assets=%d status=%s",
            cbt_file.name,
            len(req_body["questions"]),
            uploaded_assets,
            req_body["status"],
        )
        return {
            "file": cbt_file.name,
            "dryRun": True,
            "questions": len(req_body["questions"]),
            "missingAssets": missing,
        }

    url = f"{_strip_trailing_slash(base_url)}/test/full-tests/import-cbt"
    resp = requests.post(
        url,
        headers={**headers, "Content-Type": "application/json"},
        json=req_body,
        timeout=90,
    )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Import failed for {cbt_file.name} ({resp.status_code}): {resp.text[:400]}")

    result = resp.json().get("data") or {}
    logger.info(
        "%s -> %s (uploadedAssets=%d, fullTest=%s)",
        cbt_file.name,
        resp.json().get("message"),
        uploaded_assets,
        (result.get("fullTest") or {}).get("_id"),
    )
    return {
        "file": cbt_file.name,
        "uploadedAssets": uploaded_assets,
        "missingAssets": missing,
        **result,
    }


def main(argv: Optional[List[str]] = None) -> int:
    _configure_logging()
    parser = argparse.ArgumentParser(description="Upload U7 CBT JSON + diagrams to S3 & Backend.")
    parser.add_argument("--cbt", required=True, help="Path to a .cbt.json file or directory of .cbt.json files.")
    parser.add_argument("--base-url", default=os.environ.get("U7_API_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--email", default=os.environ.get("ADMIN_EMAIL", ""))
    parser.add_argument("--password", default=os.environ.get("ADMIN_PASSWORD", ""))
    parser.add_argument("--exam-course-id", default="", help="Target ExamCourse ObjectId (auto-resolves via --exam-name if omitted).")
    parser.add_argument("--exam-name", default="SSC CGL", help="ExamCourse title used to auto-resolve ID.")
    parser.add_argument("--title", default=None, help="Optional title override for single-file upload.")
    parser.add_argument("--publish", action="store_true", help="Publish imported test immediately (default: draft).")
    parser.add_argument("--overwrite", action="store_true", help="Update existing FullTest if same title+type exists.")
    parser.add_argument("--allow-needs-review", action="store_true", help="Allow importing non-READY CBT files.")
    parser.add_argument("--free-preview", action="store_true", help="Mark imported test as isFreePreview=true.")
    parser.add_argument("--dry-run", action="store_true", help="Validate & preview without uploading to S3/Mongo.")

    args = parser.parse_args(argv)
    target = Path(args.cbt)
    if not target.exists():
        logger.error("Target not found: %s", target)
        return 1

    cbt_files = [target] if target.is_file() else sorted(target.rglob("*.cbt.json"))
    if not cbt_files:
        logger.error("No *.cbt.json files found at %s", target)
        return 1

    pipeline_root = Path(__file__).resolve().parent.parent
    headers: Dict[str, str] = {}
    exam_course_id = args.exam_course_id.strip()

    if not args.dry_run:
        if not args.email or not args.password:
            logger.error("ADMIN_EMAIL / ADMIN_PASSWORD (or --email / --password) required for live upload.")
            return 1
        token = login_admin(args.base_url, args.email, args.password)
        headers["Authorization"] = f"Bearer {token}"
        if not exam_course_id:
            exam_course_id = resolve_exam_course_id(args.base_url, headers, args.exam_name)
        logger.info("Using ExamCourse ID: %s", exam_course_id)
    elif not exam_course_id:
        exam_course_id = "DRY_RUN_EXAM_ID"

    results = []
    for f in cbt_files:
        res = import_cbt_file(
            cbt_file=f,
            base_url=args.base_url,
            headers=headers,
            exam_course_id=exam_course_id,
            pipeline_root=pipeline_root,
            publish=args.publish,
            overwrite=args.overwrite,
            allow_needs_review=args.allow_needs_review,
            free_preview=args.free_preview,
            title_override=args.title if len(cbt_files) == 1 else None,
            dry_run=args.dry_run,
        )
        results.append(res)

    print(json.dumps({"processed": len(results), "results": results}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
