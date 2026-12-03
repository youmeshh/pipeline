"""
Multimodal Vision Processor (`ai/vision_processor.py`)
Supports both:
1. Primary AI-First visual extraction on scanned Hindi/English questions, math regions, and diagrams.
2. Selective verification and recovery when deterministic extraction encounters low confidence or discrepancy.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from ai.gemini_adapter import GeminiAdapter, GeminiResponse
from ai.prompt_templates import (
    PROMPT_DIAGRAM_VERIFICATION,
    PROMPT_MATH_INTERPRETATION,
    PROMPT_OCR_VERIFICATION,
    PROMPT_VISION_PRIMARY_EXTRACTION,
    SYSTEM_INSTRUCTION_ARCHIVIST,
)


class VisionProcessor:
    """
    Processes cropped PNG regions of scanned questions, difficult OCR, detached KaTeX formulas,
    or complex matrix diagrams through `GeminiAdapter`.
    """

    def __init__(self, adapter: GeminiAdapter) -> None:
        self.adapter = adapter

    def extract_question_primary_vision(
        self,
        crop_png_bytes: Optional[bytes],
        page_number: int,
        hint_text: str = "",
    ) -> GeminiResponse:
        """
        Primary AI-First Vision extraction for scanned/complex bilingual question crops.
        """
        prompt = PROMPT_VISION_PRIMARY_EXTRACTION.format(
            page_number=page_number,
            hint_text=hint_text or "None",
        )
        return self.adapter.generate_selective_content(
            prompt=prompt,
            image_png_bytes=crop_png_bytes,
            system_instruction=SYSTEM_INSTRUCTION_ARCHIVIST,
        )

    def verify_difficult_ocr_crop(
        self, crop_png_bytes: Optional[bytes], raw_draft: str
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

    def verify_visual_diagram_crop(
        self, crop_png_bytes: Optional[bytes], question_text: str
    ) -> GeminiResponse:
        prompt = PROMPT_DIAGRAM_VERIFICATION.format(question_text=question_text)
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
