"""
Selective Vision Processor (`ai/vision_processor.py`)
Compares cropped PDF region images against extracted text/math/diagrams when
deterministic confidence is below threshold.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from ai.gemini_adapter import GeminiAdapter, GeminiResponse
from ai.prompt_templates import (
    PROMPT_MATH_INTERPRETATION,
    PROMPT_OCR_VERIFICATION,
    SYSTEM_INSTRUCTION_ARCHIVIST,
)


class VisionProcessor:
    """
    Processes cropped PNG regions of difficult OCR, detached KaTeX formulas,
    or complex matrix diagrams through `GeminiAdapter`.
    """

    def __init__(self, adapter: GeminiAdapter) -> None:
        self.adapter = adapter

    def verify_difficult_ocr_crop(
        self, crop_png_bytes: bytes, raw_draft: str
    ) -> GeminiResponse:
        prompt = PROMPT_OCR_VERIFICATION.format(raw_draft=raw_draft)
        return self.adapter.generate_selective_content(
            prompt=prompt,
            image_png_bytes=crop_png_bytes,
            system_instruction=SYSTEM_INSTRUCTION_ARCHIVIST,
        )

    def reconstruct_detached_math_crop(
        self, crop_png_bytes: Optional[bytes], raw_spans_summary: str
    ) -> GeminiResponse:
        prompt = PROMPT_MATH_INTERPRETATION.format(raw_spans=raw_spans_summary)
        return self.adapter.generate_selective_content(
            prompt=prompt,
            image_png_bytes=crop_png_bytes,
            system_instruction=SYSTEM_INSTRUCTION_ARCHIVIST,
        )

    @staticmethod
    def parse_json_payload_safely(response_text: str) -> Optional[Dict[str, Any]]:
        """Extract and parse a JSON object from a Gemini response string safely."""
        if not response_text:
            return None
        cleaned = response_text.strip()
        if cleaned.startswith("```"):
            lines = [
                ln
                for ln in cleaned.splitlines()
                if not ln.strip().startswith("```")
            ]
            cleaned = "\n".join(lines).strip()
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
