"""
Selective AI Manager (`ai/ai_manager.py`)
Orchestrates when and how Gemini is invoked.
Enforces the core architectural rules:
- Local Python performs ordinary deterministic extraction and validation.
- Do NOT send every page to Gemini unnecessarily.
- Gemini is used selectively ONLY for the 8 approved scenarios:
  1. Difficult OCR verification
  2. Mathematical expression interpretation
  3. Complex PDF layouts
  4. Diagram interpretation
  5. Ambiguous question boundaries
  6. Comparing extracted text with original page regions
  7. Diagnosing extraction failures
  8. Suggesting correction methods
- AI suggestions NEVER automatically become `VERIFIED` content without passing
  mandatory `SourceVerificationEngine` validation.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from ai.gemini_adapter import GeminiAdapter
from ai.model_capability_detector import ModelCapabilityDetector
from ai.prompt_templates import (
    PROMPT_AMBIGUOUS_BOUNDARY,
    SYSTEM_INSTRUCTION_ARCHIVIST,
)
from ai.vision_processor import VisionProcessor
from config import PipelineConfig
from core.sanitizer_formatter import SanitizerFormatter
from models.correction_record import ErrorCategory
from models.extracted_question import ExtractedQuestion, ExtractionMethod


class SelectiveAITask(str, Enum):
    """The 8 approved selective AI intervention tasks."""

    DIFFICULT_OCR_VERIFICATION = "DIFFICULT_OCR_VERIFICATION"
    MATH_EXPRESSION_INTERPRETATION = "MATH_EXPRESSION_INTERPRETATION"
    COMPLEX_PDF_LAYOUT = "COMPLEX_PDF_LAYOUT"
    DIAGRAM_INTERPRETATION = "DIAGRAM_INTERPRETATION"
    AMBIGUOUS_QUESTION_BOUNDARIES = "AMBIGUOUS_QUESTION_BOUNDARIES"
    SOURCE_REGION_COMPARISON = "SOURCE_REGION_COMPARISON"
    EXTRACTION_FAILURE_DIAGNOSIS = "EXTRACTION_FAILURE_DIAGNOSIS"
    CORRECTION_METHOD_SUGGESTION = "CORRECTION_METHOD_SUGGESTION"


class AIManager:
    """
    Gatekeeper for selective Gemini API invocations.
    If the API is disabled or unconfigured, returns `None` so the pipeline continues
    deterministically and places unresolved items in `NEEDS_REVIEW`.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        adapter: Optional[GeminiAdapter] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.adapter = adapter or GeminiAdapter(self.config)
        self.detector = ModelCapabilityDetector(self.config)
        self.vision = VisionProcessor(self.adapter)
        self.sanitizer = SanitizerFormatter(self.config)

    def should_invoke_ai(
        self, question: ExtractedQuestion, error_category: ErrorCategory
    ) -> bool:
        """
        Decide whether selective AI assistance is warranted for a specific question failure.
        Never invokes AI for missing answer keys (AI is forbidden from guessing answer keys).
        """
        if not self.config.ai.enable_ai:
            return False
        if (
            not self.config.ai.is_configured
            and self.adapter._mock_transport is None
        ):
            return False
        if error_category == ErrorCategory.MISSING_ANSWER_KEY:
            return False
        return error_category in {
            ErrorCategory.DETACHED_KATEX_MATH,
            ErrorCategory.LOW_OCR_CONFIDENCE,
            ErrorCategory.MULTILINE_OPTION_BOUNDARY,
            ErrorCategory.BILINGUAL_SPLIT_FAILURE,
        }

    def assist_question_recovery(
        self,
        question: ExtractedQuestion,
        error_category: ErrorCategory,
        crop_png_bytes: Optional[bytes] = None,
    ) -> Optional[ExtractedQuestion]:
        """
        Callback compatible with `SelfCorrectionEngine.ai_assist_callback`.
        Requests selective recovery from Gemini and applies strict sanitization.
        Note: The returned candidate MUST still pass `SourceVerificationEngine.verify_question`
        before the Self-Correction Engine will accept it.
        """
        if not self.should_invoke_ai(question, error_category):
            return None

        if error_category == ErrorCategory.DETACHED_KATEX_MATH:
            resp = self.vision.reconstruct_detached_math_crop(
                crop_png_bytes=crop_png_bytes,
                raw_spans_summary=question.raw_text_en,
            )
            if resp.success and resp.text:
                question.text_en = resp.text
                question.extraction_method = ExtractionMethod.GEMINI_VISION_ASSISTED
                return self.sanitizer.enforce_question_governance(question)

        elif error_category in (
            ErrorCategory.LOW_OCR_CONFIDENCE,
            ErrorCategory.MULTILINE_OPTION_BOUNDARY,
            ErrorCategory.BILINGUAL_SPLIT_FAILURE,
        ):
            prompt = PROMPT_AMBIGUOUS_BOUNDARY.format(
                raw_block=question.raw_text_en
            )
            resp = self.adapter.generate_selective_content(
                prompt=prompt,
                image_png_bytes=crop_png_bytes,
                system_instruction=SYSTEM_INSTRUCTION_ARCHIVIST,
            )
            if resp.success and resp.text:
                payload = self.vision.parse_json_payload_safely(resp.text)
                if payload and "text_en" in payload:
                    question.text_en = str(payload["text_en"])
                    if payload.get("text_hi"):
                        question.text_hi = str(payload["text_hi"])
                    question.extraction_method = ExtractionMethod.GEMINI_VISION_ASSISTED
                    return self.sanitizer.enforce_question_governance(question)

        return None
