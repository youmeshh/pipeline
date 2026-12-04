from __future__ import annotations

import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[2]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from ai.ai_manager import AIManager
from ai.gemini_adapter import GeminiAdapter
from config import PipelineConfig
from core.hybrid_router import HybridExtractionRouter
from core.ocr_engine import ModularOCREngine
from models.extracted_question import BoundingBox, ExtractedOption, ExtractedQuestion, LanguageMode
from models.source_document import PDFCategory
from scripts import upload_cbt_to_u7 as uploader


def test_rapidocr_active_in_environment() -> None:
    engine = ModularOCREngine(PipelineConfig())
    assert engine.capabilities.rapidocr_available is True
    assert engine.capabilities.active_engine == "rapidocr"
    assert engine.capabilities.has_any_ocr is True


def test_hybrid_router_passes_crop_bytes_to_gemini_vision() -> None:
    seen_crops: list[bytes | None] = []

    def mock_transport(prompt: str, img_bytes: bytes | None) -> str:
        seen_crops.append(img_bytes)
        return json.dumps(
            {
                "text_en": "Find the missing number in the series: 2, 4, 8, ?",
                "text_hi": "दी गई श्रृंखला में लुप्त संख्या ज्ञात कीजिए: 2, 4, 8, ?",
                "options": [
                    {"optionId": "A", "textEn": "12", "textHi": "12"},
                    {"optionId": "B", "textEn": "16", "textHi": "16"},
                    {"optionId": "C", "textEn": "18", "textHi": "18"},
                    {"optionId": "D", "textEn": "20", "textHi": "20"},
                ],
                "confidence": 0.96,
            }
        )

    cfg = PipelineConfig()
    adapter = GeminiAdapter(cfg, mock_transport=mock_transport)
    ai_mgr = AIManager(cfg, adapter=adapter)
    router = HybridExtractionRouter(cfg, ai_manager=ai_mgr)

    q = ExtractedQuestion(
        question_id="SCAN_Q1",
        question_number=1,
        original_number_label="Q.1",
        section_id="SEC_1_REASONING",
        section_name="General Intelligence and Reasoning",
        language_mode=LanguageMode.BILINGUAL_EN_HI,
        source_filename="scan.pdf",
        source_sha256="a" * 64,
        source_page=1,
        question_bbox=BoundingBox(1, 20, 40, 400, 180),
        raw_text_en="Find missing",
        text_en="",
        ocr_confidence=0.65,
        options=[
            ExtractedOption("A", "12", "12"),
            ExtractedOption("B", "16", "16", is_correct=True),
            ExtractedOption("C", "18", "18"),
            ExtractedOption("D", "20", "20"),
        ],
    )

    enriched, decision = router.route_and_enrich_question(
        q,
        page_category=PDFCategory.SCANNED,
        crop_png_bytes=b"\x89PNG\r\n\x1a\nFAKEPNG",
    )

    assert decision.invoked_gemini_vision_layer is True
    assert seen_crops == [b"\x89PNG\r\n\x1a\nFAKEPNG"]
    assert "missing number" in enriched.text_en
    assert enriched.ai_vision_extracted_text == enriched.text_en


def test_uploader_rewrites_local_asset_paths_and_deduplicates(tmp_path: Path, monkeypatch) -> None:
    asset_dir = tmp_path / "assets" / "demo_shift"
    asset_dir.mkdir(parents=True)
    stem_png = asset_dir / "Q013_P02_question_1.png"
    opt_png = asset_dir / "Q015_P03_opt_A.png"
    stem_png.write_bytes(b"PNG_STEM")
    opt_png.write_bytes(b"PNG_OPT")

    cbt_path = tmp_path / "demo_shift.cbt.json"
    payload = {
        "metadata": {"publishStatus": "READY", "examName": "SSC CGL"},
        "sections": [],
        "questions": [
            {
                "_id": "Q13",
                "order": 13,
                "section": "General Intelligence and Reasoning",
                "text": "Matrix question",
                "imageUrl": "assets/demo_shift/Q013_P02_question_1.png",
                "options": [
                    {"_id": "A", "text": "24", "imageUrl": "assets/demo_shift/Q015_P03_opt_A.png", "isCorrect": True},
                    {"_id": "B", "text": "25", "imageUrl": "assets/demo_shift/Q015_P03_opt_A.png", "isCorrect": False},
                    {"_id": "C", "text": "26", "imageUrl": "https://cdn.example.com/already.png", "isCorrect": False},
                    {"_id": "D", "text": "27", "imageUrl": None, "isCorrect": False},
                ],
            }
        ],
    }
    cbt_path.write_text(json.dumps(payload), encoding="utf-8")

    uploads: list[str] = []

    def fake_upload(base_url, headers, file_path: Path, cache: dict[str, str]) -> str:
        key = str(file_path.resolve())
        if key in cache:
            return cache[key]
        uploads.append(file_path.name)
        url = f"https://u7academy-bucket.s3.ap-south-1.amazonaws.com/test-assets/{file_path.name}"
        cache[key] = url
        return url

    monkeypatch.setattr(uploader, "upload_asset_to_s3", fake_upload)

    patched, count, missing = uploader.rewrite_and_upload_assets(
        payload=payload,
        cbt_file=cbt_path,
        pipeline_root=tmp_path,
        base_url="https://api.u7academy.com/api/v1",
        headers={"Authorization": "Bearer test"},
        dry_run=False,
    )

    assert missing == []
    assert count == 2
    assert uploads == ["Q013_P02_question_1.png", "Q015_P03_opt_A.png"]
    q0 = patched["questions"][0]
    assert q0["imageUrl"].startswith("https://u7academy-bucket.s3.")
    assert q0["options"][0]["imageUrl"] == q0["options"][1]["imageUrl"]
    assert q0["options"][2]["imageUrl"] == "https://cdn.example.com/already.png"

    # Also verify import_cbt_file supports examMetadata (U7CBTFormatter root key) in dry-run mode
    exam_meta_path = tmp_path / "exam_meta_shift.cbt.json"
    exam_meta_path.write_text(
        json.dumps(
            {
                "examMetadata": {"publishStatus": "READY", "examName": "SSC CGL"},
                "sections": [],
                "questions": payload["questions"],
            }
        ),
        encoding="utf-8",
    )
    dry_res = uploader.import_cbt_file(
        cbt_file=exam_meta_path,
        base_url="https://api.u7academy.com/api/v1",
        headers={},
        exam_course_id="course123",
        pipeline_root=tmp_path,
        publish=True,
        dry_run=True,
    )
    assert dry_res.get("dryRun") is True
    assert dry_res.get("questions") == 1
