"""
AI-First Hybrid & Selective AI Manager (`ai/ai_manager.py`)
Orchestrates when and how Gemini Vision and Text models are invoked.
Enforces the Section 3 & Section 4 architectural rules:
- Supports AI-First primary multimodal extraction on scanned/Hindi/math/diagram regions.
- Supports selective recovery for the 8 approved error-recovery scenarios:
  1. Difficult OCR verification
  2. Mathematical expression interpretation
  3. Complex PDF layouts
  4. Diagram interpretation
  5. Ambiguous question boundaries
  6. Comparing extracted text with original page regions
  7. Diagnosing extraction failures
  8. Suggesting correction methods
- AI output is stored on `question.ai_vision_extracted_text` for cross-verification against
  native PDF and local OCR channels.
- AI suggestions NEVER automatically become `VERIFIED` content without passing
  mandatory `SourceVerificationEngine` validation.
- AI is strictly forbidden from inventing or guessing missing answer keys.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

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
from models.extracted_question import (
    ExtractedOption,
    ExtractedQuestion,
    ExtractionMethod,
    LanguageMode,
)


class SelectiveAITask(str, Enum):
    """The 8 approved selective AI intervention tasks + Primary Vision Extraction."""

    PRIMARY_VISION_EXTRACTION = "PRIMARY_VISION_EXTRACTION"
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
    Gatekeeper for AI-First Hybrid and selective Gemini API invocations.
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

    @property
    def is_ai_available(self) -> bool:
        if not self.config.ai.enable_ai:
            return False
        return bool(
            self.config.ai.is_configured or self.adapter._mock_transport is not None
        )

    def should_invoke_ai(
        self, question: ExtractedQuestion, error_category: ErrorCategory
    ) -> bool:
        """
        Decide whether selective AI assistance is warranted for a specific question failure.
        Never invokes AI for missing answer keys (AI is forbidden from guessing answer keys).
        """
        if not self.is_ai_available:
            return False
        if error_category == ErrorCategory.MISSING_ANSWER_KEY:
            return False
        return error_category in {
            ErrorCategory.DETACHED_KATEX_MATH,
            ErrorCategory.LATEX_RESIDUE_DETECTED,
            ErrorCategory.LOW_OCR_CONFIDENCE,
            ErrorCategory.MULTILINE_OPTION_BOUNDARY,
            ErrorCategory.BILINGUAL_SPLIT_FAILURE,
            ErrorCategory.RICH_FORMATTING_LOSS,
        }

    def run_primary_vision_extraction(
        self,
        question: ExtractedQuestion,
        crop_png_bytes: Optional[bytes] = None,
    ) -> ExtractedQuestion:
        """
        Execute AI-First primary vision extraction on a scanned, low-OCR, or complex question
        and populate `question.ai_vision_extracted_text` for cross-verification.
        """
        if not self.is_ai_available:
            return question

        resp = self.vision.extract_question_primary_vision(
            crop_png_bytes=crop_png_bytes,
            page_number=question.source_page,
            hint_text=question.raw_text_en,
        )
        if not resp.success or not resp.text:
            return question

        payload = self.vision.parse_json_payload_safely(resp.text)
        if payload and "text_en" in payload:
            extracted_en = str(payload["text_en"]).strip()
            question.ai_vision_extracted_text = extracted_en
            question.ai_vision_confidence = float(payload.get("confidence", 0.94))
            if not question.text_en.strip() or (
                question.ocr_confidence is not None
                and question.ocr_confidence < self.config.quality.min_ocr_confidence
            ):
                question.text_en = extracted_en
                if not question.raw_text_en.strip():
                    question.raw_text_en = extracted_en
                if (
                    payload.get("text_hi")
                    and question.language_mode != LanguageMode.ENGLISH_ONLY
                ):
                    question.text_hi = str(payload["text_hi"]).strip()
                if isinstance(payload.get("options"), list) and payload["options"]:
                    self._apply_parsed_options(question, payload["options"])
                if question.ocr_confidence is not None:
                    question.ocr_confidence = max(
                        question.ocr_confidence, question.ai_vision_confidence
                    )
            question.extraction_method = ExtractionMethod.GEMINI_VISION_PRIMARY
            question = self.sanitizer.enforce_question_governance(question)
        else:
            question.ai_vision_extracted_text = resp.text.strip()
            question.ai_vision_confidence = 0.90

        return question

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

        if error_category in (
            ErrorCategory.DETACHED_KATEX_MATH,
            ErrorCategory.LATEX_RESIDUE_DETECTED,
        ):
            resp = self.vision.reconstruct_detached_math_crop(
                crop_png_bytes=crop_png_bytes,
                raw_spans_summary=question.raw_text_en,
            )
            if resp.success and resp.text:
                payload = self.vision.parse_json_payload_safely(resp.text)
                if payload and "text_en" in payload:
                    recovered_en = str(payload["text_en"]).strip()
                else:
                    # Reject unstructured full-card dumps that leak options, Hindi, or Correct Ans into stem
                    raw_resp = resp.text.strip()
                    if any(
                        bad in raw_resp
                        for bad in ("Correct Ans", "(A)", "(B)", "\n(C)", "\n(D)")
                    ):
                        return None
                    recovered_en = raw_resp
                question.ai_vision_extracted_text = recovered_en
                question.ai_vision_confidence = 0.95
                question.text_en = recovered_en
                question.extraction_method = ExtractionMethod.GEMINI_VISION_ASSISTED
                return self.sanitizer.enforce_question_governance(question)

        elif error_category in (
            ErrorCategory.LOW_OCR_CONFIDENCE,
            ErrorCategory.MULTILINE_OPTION_BOUNDARY,
            ErrorCategory.BILINGUAL_SPLIT_FAILURE,
            ErrorCategory.RICH_FORMATTING_LOSS,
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
                    recovered_en = str(payload["text_en"]).strip()
                    question.ai_vision_extracted_text = recovered_en
                    question.ai_vision_confidence = float(
                        payload.get("confidence", 0.93)
                    )
                    question.text_en = recovered_en
                    if (
                        payload.get("text_hi")
                        and question.language_mode != LanguageMode.ENGLISH_ONLY
                    ):
                        question.text_hi = str(payload["text_hi"]).strip()
                    if isinstance(payload.get("options"), list) and payload["options"]:
                        self._apply_parsed_options(question, payload["options"])
                    if (
                        error_category == ErrorCategory.LOW_OCR_CONFIDENCE
                        and question.ocr_confidence is not None
                    ):
                        question.ocr_confidence = max(
                            question.ocr_confidence,
                            question.ai_vision_confidence,
                        )
                    question.extraction_method = (
                        ExtractionMethod.AI_FIRST_HYBRID_CONSENSUS
                    )
                    return self.sanitizer.enforce_question_governance(question)

        return None

    @staticmethod
    def _apply_parsed_options(
        question: ExtractedQuestion, raw_options: List[dict]
    ) -> None:
        existing_correct = {
            o.option_id: o.is_correct for o in question.options
        }
        existing_bbox = {o.option_id: o.bbox for o in question.options}
        rebuilt: List[ExtractedOption] = []
        for idx, item in enumerate(raw_options):
            if not isinstance(item, dict):
                continue
            oid = str(
                item.get("id")
                or item.get("option_id")
                or ("ABCDEF"[idx] if idx < 6 else str(idx + 1))
            ).strip().upper()
            t_en = str(item.get("text_en") or item.get("text") or "").strip()
            t_hi = item.get("text_hi")
            t_hi_str = str(t_hi).strip() if t_hi is not None else None
            rebuilt.append(
                ExtractedOption(
                    option_id=oid,
                    raw_text_en=t_en,
                    text_en=t_en,
                    raw_text_hi=t_hi_str,
                    text_hi=t_hi_str,
                    is_correct=existing_correct.get(oid, False),
                    bbox=existing_bbox.get(oid, question.question_bbox),
                )
            )
        if rebuilt:
            question.options = rebuilt
            question.expected_option_count = len(rebuilt)
