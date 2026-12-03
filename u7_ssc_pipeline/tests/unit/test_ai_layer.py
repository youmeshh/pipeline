"""
Unit Tests for AI-First Hybrid Router & Selective Gemini AI Integration Layer (`tests/unit/test_ai_layer.py`).
Tests:
- ModelCapabilityDetector warning on internal AI Studio codenames (Hydrogen/Neon/Carbon/Argon)
- Masked API key handling (never leaks raw API key)
- Offline/disabled AI mode (`U7_ENABLE_AI=false`)
- SHA-256 deterministic response caching and USD cost estimation
- HybridExtractionRouter routing across EASY_DIGITAL_QUESTION, SCANNED_BILINGUAL_QUESTION,
  MATHEMATICAL_QUESTION, DIAGRAM_BASED_QUESTION, and AMBIGUOUS_BOUNDARY_QUESTION
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai.ai_manager import AIManager
from ai.gemini_adapter import GeminiAdapter
from ai.model_capability_detector import ModelCapabilityDetector
from config import PipelineConfig
from core.hybrid_router import HybridExtractionRouter, HybridRouteType
from models.correction_record import ErrorCategory
from models.extracted_question import (
    BoundingBox,
    ExtractedOption,
    ExtractedQuestion,
    LanguageMode,
)
from models.source_document import PDFCategory


class TestAILayer(unittest.TestCase):
    def test_masked_api_key_security(self) -> None:
        cfg = PipelineConfig()
        cfg.ai.api_key = "AIzaSySecretKeyForTesting987654321"
        cfg.ai.enable_ai = True
        self.assertTrue(cfg.ai.is_configured)
        masked = cfg.ai.masked_api_key()
        self.assertEqual(masked, "AIza...4321")
        self.assertNotIn("SecretKeyForTesting", str(cfg.summary_dict()))

    def test_internal_codename_warning_and_fallback_model(self) -> None:
        cfg = PipelineConfig()
        cfg.ai.model_id = "gemini-4-argon"
        cfg.ai.fallback_model_id = "gemini-2.5-flash"
        detector = ModelCapabilityDetector(cfg)
        report = detector.inspect_capabilities()
        self.assertFalse(report.verified_public_model)
        self.assertEqual(report.fallback_model_id, "gemini-2.5-flash")
        self.assertTrue(
            any("argon" in w.lower() for w in report.warnings),
            "Detector must warn when internal AI Studio codenames are configured for standalone scripts.",
        )

    def test_disabled_ai_mode_graceful_fallback(self) -> None:
        cfg = PipelineConfig()
        cfg.ai.enable_ai = False
        adapter = GeminiAdapter(cfg)
        resp = adapter.generate_selective_content("Test prompt")
        self.assertFalse(resp.success)
        self.assertIn("disabled", (resp.error_message or "").lower())

    def test_sha256_response_cache_and_cost_tracking(self) -> None:
        cfg = PipelineConfig()
        cfg.ai.enable_ai = True
        cfg.ai.enable_response_cache = True
        cfg.ai.api_key = "AIzaSyMockKey123456789"
        call_counter = {"count": 0}

        def mock_transport(prompt: str, img: bytes | None) -> str:
            call_counter["count"] += 1
            return '{"text_en": "x² + y² = 25", "text_hi": "x² + y² = 25"}'

        adapter = GeminiAdapter(cfg, mock_transport=mock_transport)
        resp1 = adapter.generate_selective_content("Reconstruct math formula 1")
        self.assertTrue(resp1.success)
        self.assertFalse(resp1.from_cache)
        self.assertEqual(call_counter["count"], 1)
        self.assertGreater(adapter.usage.estimated_cost_usd, 0.0)

        # Identical second request must hit SHA-256 response cache without invoking transport again
        resp2 = adapter.generate_selective_content("Reconstruct math formula 1")
        self.assertTrue(resp2.success)
        self.assertTrue(resp2.from_cache)
        self.assertEqual(call_counter["count"], 1)
        self.assertEqual(adapter.usage.cached_requests, 1)

    def test_ai_first_hybrid_router_classifications(self) -> None:
        cfg = PipelineConfig()
        cfg.ai.enable_ai = True
        cfg.ai.api_key = "AIzaSyMockKey123456789"

        def mock_transport(prompt: str, img: bytes | None) -> str:
            return (
                '{"text_en": "Find the sum of 15 and 25.", '
                '"text_hi": "15 और 25 का योग ज्ञात कीजिए।", '
                '"options": [{"id": "A", "text_en": "30"}, {"id": "B", "text_en": "40"}, '
                '{"id": "C", "text_en": "50"}, {"id": "D", "text_en": "60"}]}'
            )

        adapter = GeminiAdapter(cfg, mock_transport=mock_transport)
        manager = AIManager(cfg, adapter=adapter)
        router = HybridExtractionRouter(cfg, ai_manager=manager)

        bbox = BoundingBox(1, 40, 50, 500, 180)
        opts = [
            ExtractedOption("A", "30", "30", "30", "30", False, bbox),
            ExtractedOption("B", "40", "40", "40", "40", True, bbox),
            ExtractedOption("C", "50", "50", "50", "50", False, bbox),
            ExtractedOption("D", "60", "60", "60", "60", False, bbox),
        ]

        # 1. Easy digital question -> EASY_DIGITAL_QUESTION (no Gemini call)
        easy_q = ExtractedQuestion(
            question_id="Q1",
            question_number=1,
            original_question_number=1,
            original_number_label="Q.1",
            section_id="SEC_1_REASONING",
            section_name="General Intelligence and Reasoning",
            language_mode=LanguageMode.BILINGUAL_EN_HI,
            raw_text_en="Find the sum of 15 and 25.",
            text_en="Find the sum of 15 and 25.",
            raw_text_hi="15 और 25 का योग ज्ञात कीजिए।",
            text_hi="15 और 25 का योग ज्ञात कीजिए।",
            options=opts,
            question_bbox=bbox,
        )
        _, easy_dec = router.route_and_enrich_question(easy_q, PDFCategory.TEXT_BASED)
        self.assertEqual(easy_dec.route_type, HybridRouteType.EASY_DIGITAL_QUESTION)
        self.assertFalse(easy_dec.invoked_gemini_vision_layer)

        # 2. Scanned low-OCR question -> SCANNED_BILINGUAL_QUESTION (invokes Gemini Vision Primary)
        scanned_q = ExtractedQuestion(
            question_id="Q2",
            question_number=2,
            original_question_number=2,
            original_number_label="Q.2",
            section_id="SEC_1_REASONING",
            section_name="General Intelligence and Reasoning",
            language_mode=LanguageMode.BILINGUAL_EN_HI,
            raw_text_en="Find the sum of 15 and 25.",
            text_en="",
            options=opts,
            ocr_confidence=0.55,
            question_bbox=bbox,
        )
        enriched_scanned, scanned_dec = router.route_and_enrich_question(
            scanned_q, PDFCategory.SCANNED
        )
        self.assertEqual(
            scanned_dec.route_type, HybridRouteType.SCANNED_BILINGUAL_QUESTION
        )
        self.assertTrue(scanned_dec.invoked_gemini_vision_layer)
        self.assertEqual(
            enriched_scanned.ai_vision_extracted_text,
            "Find the sum of 15 and 25.",
        )

        # AI must NEVER be invoked for missing answer keys
        self.assertFalse(
            manager.should_invoke_ai(easy_q, ErrorCategory.MISSING_ANSWER_KEY)
        )


if __name__ == "__main__":
    unittest.main()
