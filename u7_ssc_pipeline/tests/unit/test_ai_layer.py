"""
Unit Tests for Selective Gemini AI Integration Layer (`tests/unit/test_ai_layer.py`).
Tests:
- ModelCapabilityDetector warning on internal AI Studio codenames (Hydrogen/Neon/Carbon/Argon)
- Masked API key handling (never leaks raw API key)
- Offline/disabled AI mode (`U7_ENABLE_AI=false`)
- Mock transport invocation, token usage tracking, and mandatory `requires_source_verification=True`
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
from models.correction_record import ErrorCategory


class TestAILayer(unittest.TestCase):
    def test_masked_api_key_security(self) -> None:
        cfg = PipelineConfig()
        cfg.ai.api_key = "AIzaSySecretKeyForTesting987654321"
        cfg.ai.enable_ai = True
        self.assertTrue(cfg.ai.is_configured)
        masked = cfg.ai.masked_api_key()
        self.assertEqual(masked, "AIza...4321")
        self.assertNotIn("SecretKeyForTesting", str(cfg.summary_dict()))

    def test_internal_codename_warning(self) -> None:
        cfg = PipelineConfig()
        cfg.ai.model_id = "gemini-4-argon"
        detector = ModelCapabilityDetector(cfg)
        report = detector.inspect_capabilities()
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

    def test_selective_ai_mock_transport_and_token_tracking(self) -> None:
        cfg = PipelineConfig()
        cfg.ai.enable_ai = True
        cfg.ai.api_key = "AIzaSyMockKey123456789"

        def mock_transport(prompt: str, img: bytes | None) -> str:
            return '{"text_en": "x² + y² = 25", "text_hi": "x² + y² = 25"}'

        adapter = GeminiAdapter(cfg, mock_transport=mock_transport)
        manager = AIManager(cfg, adapter=adapter)

        # AI must NEVER be invoked for missing answer keys
        from models.extracted_question import ExtractedQuestion, LanguageMode

        dummy_q = ExtractedQuestion(
            question_id="Q1",
            question_number=1,
            original_number_label="Q.1",
            section_id="SEC_3_QUANT",
            section_name="Quantitative Aptitude",
            language_mode=LanguageMode.BILINGUAL_EN_HI,
            raw_text_en="x^2 + y^2 = 25",
            text_en="x^2 + y^2 = 25",
        )
        self.assertFalse(
            manager.should_invoke_ai(dummy_q, ErrorCategory.MISSING_ANSWER_KEY)
        )
        self.assertTrue(
            manager.should_invoke_ai(dummy_q, ErrorCategory.DETACHED_KATEX_MATH)
        )

        resp = adapter.generate_selective_content("Reconstruct math")
        self.assertTrue(resp.success)
        self.assertTrue(resp.requires_source_verification)
        self.assertEqual(adapter.usage.successful_requests, 1)
        self.assertGreater(adapter.usage.total_tokens, 0)


if __name__ == "__main__":
    unittest.main()
