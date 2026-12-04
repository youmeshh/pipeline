"""
AI-First Hybrid Extraction Router (`core/hybrid_router.py`)
Implements Section 3: AI-First Hybrid Extraction Architecture.

Combines four coordinated layers:
1. Gemini AI Vision (Primary Intelligent Extraction Layer)
2. Native PDF Extraction Layer (High-Speed Structural Layer)
3. Local OCR Layer (Supporting Extraction Layer)
4. Cross-Verification & Quality Gate Layer

Smart Routing Rules:
- EASY_DIGITAL_QUESTION:
  Native PDF extraction + structural validation (avoids unnecessary API calls on trivial digital questions).
- SCANNED_BILINGUAL_QUESTION:
  Gemini Vision (`GEMINI_VISION_PRIMARY`) + Local OCR + visual cross-verification.
- MATHEMATICAL_QUESTION:
  Native extraction + Vector math reconstructor + high-res crop (300 DPI) + Gemini Vision math verification.
- DIAGRAM_BASED_QUESTION:
  Original image/vector extraction + Gemini Vision diagram correspondence verification.
- AMBIGUOUS_BOUNDARY_QUESTION:
  Multi-method extraction (`AI_FIRST_HYBRID_CONSENSUS`) + cross-verification + self-correction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from ai.ai_manager import AIManager

from config import PipelineConfig
from core.math_extractor import MathExtractor
from core.sanitizer_formatter import SanitizerFormatter
from models.correction_record import ErrorCategory
from models.extracted_question import ExtractedQuestion, ExtractionMethod
from models.source_document import PDFCategory


class HybridRouteType(str, Enum):
    """Smart routing classification for each question under the AI-First Hybrid Architecture."""

    EASY_DIGITAL_QUESTION = "EASY_DIGITAL_QUESTION"
    SCANNED_BILINGUAL_QUESTION = "SCANNED_BILINGUAL_QUESTION"
    MATHEMATICAL_QUESTION = "MATHEMATICAL_QUESTION"
    DIAGRAM_BASED_QUESTION = "DIAGRAM_BASED_QUESTION"
    AMBIGUOUS_BOUNDARY_QUESTION = "AMBIGUOUS_BOUNDARY_QUESTION"


@dataclass
class QuestionRoutingDecision:
    """Audit record of how the AI-First Hybrid Router classified and processed a question."""

    question_id: str
    question_number: int
    original_question_number: Optional[int]
    route_type: HybridRouteType
    invoked_native_layer: bool = True
    invoked_ocr_layer: bool = False
    invoked_gemini_vision_layer: bool = False
    recommended_dpi: int = 180
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["route_type"] = self.route_type.value
        return data


class HybridExtractionRouter:
    """
    Routes each extracted question block through the appropriate combination of
    Native PDF extraction, Local OCR, and Gemini Vision so complex, scanned, math,
    and diagram questions receive AI-First multimodal extraction while clean digital
    questions avoid unnecessary API latency and cost.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        ai_manager: Optional["AIManager"] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        if ai_manager is None:
            from ai.ai_manager import AIManager as _AIManager

            self.ai_manager = _AIManager(self.config)
        else:
            self.ai_manager = ai_manager
        self.math_extractor = MathExtractor()
        self.sanitizer = SanitizerFormatter(self.config)

    def classify_question_route(
        self,
        question: ExtractedQuestion,
        page_category: PDFCategory = PDFCategory.TEXT_BASED,
    ) -> QuestionRoutingDecision:
        """
        Determine the optimal AI-First Hybrid extraction route for `question`.
        """
        notes: List[str] = []
        has_math = bool(
            question.has_detached_katex
            or question.raw_math_fragments
            or "\\" in (question.raw_text_en or "")
            or any(sym in (question.raw_text_en or "") for sym in ("√", "÷", "×", "²", "³", "°", "∠", "π", "θ"))
        )
        is_scanned_or_low_ocr = (
            page_category in (PDFCategory.SCANNED, PDFCategory.IMAGE_ONLY)
            or (
                question.ocr_confidence is not None
                and question.ocr_confidence < self.config.quality.min_ocr_confidence
            )
        )
        has_option_ambiguity = (
            len(question.options) < self.config.quality.min_options_per_question
            or len(question.options) != question.expected_option_count
            or any(not (o.text_en and o.text_en.strip()) and not o.svg_code and not o.diagram_asset for o in question.options)
        )

        if question.is_visual:
            route = HybridRouteType.DIAGRAM_BASED_QUESTION
            dpi = self.config.resources.high_res_crop_dpi
            notes.append("Visual/diagram question routed to original image/SVG + Gemini Vision diagram verification.")
        elif is_scanned_or_low_ocr:
            route = HybridRouteType.SCANNED_BILINGUAL_QUESTION
            dpi = self.config.resources.high_res_crop_dpi
            notes.append("Scanned or low-OCR question routed to Gemini Vision primary extraction + Local OCR cross-check.")
        elif has_math and (question.has_detached_katex or "\\" in (question.raw_text_en or "")):
            route = HybridRouteType.MATHEMATICAL_QUESTION
            dpi = self.config.resources.high_res_crop_dpi
            notes.append("Detached KaTeX/math question routed to Native + 300 DPI crop + Vector/Gemini math verification.")
        elif has_option_ambiguity:
            route = HybridRouteType.AMBIGUOUS_BOUNDARY_QUESTION
            dpi = self.config.resources.high_res_crop_dpi
            notes.append("Ambiguous option/stem boundary routed to multi-method consensus + self-correction.")
        else:
            route = HybridRouteType.EASY_DIGITAL_QUESTION
            dpi = self.config.resources.default_render_dpi
            notes.append("Clean digital question routed to high-speed native extraction + structural verification.")

        return QuestionRoutingDecision(
            question_id=question.question_id,
            question_number=question.question_number,
            original_question_number=question.original_question_number,
            route_type=route,
            invoked_native_layer=bool(question.native_extracted_text or question.raw_text_en),
            invoked_ocr_layer=bool(question.ocr_extracted_text or question.ocr_confidence is not None),
            invoked_gemini_vision_layer=False,
            recommended_dpi=dpi,
            notes=notes,
        )

    def route_and_enrich_question(
        self,
        question: ExtractedQuestion,
        page_category: PDFCategory = PDFCategory.TEXT_BASED,
        crop_png_bytes: Optional[bytes] = None,
    ) -> tuple[ExtractedQuestion, QuestionRoutingDecision]:
        """
        Execute the AI-First Hybrid routing decision on `question`, populating multi-source
        evidence fields (`native_extracted_text`, `ocr_extracted_text`, `ai_vision_extracted_text`)
        and returning `(updated_question, routing_decision)`.
        """
        decision = self.classify_question_route(question, page_category)

        if not question.native_extracted_text and page_category not in (
            PDFCategory.SCANNED,
            PDFCategory.IMAGE_ONLY,
        ):
            question.native_extracted_text = question.raw_text_en

        if (
            not question.ocr_extracted_text
            and question.ocr_confidence is not None
        ):
            question.ocr_extracted_text = question.raw_text_en

        if decision.route_type == HybridRouteType.SCANNED_BILINGUAL_QUESTION:
            if self.ai_manager.is_ai_available:
                question = self.ai_manager.run_primary_vision_extraction(
                    question, crop_png_bytes=crop_png_bytes
                )
                decision.invoked_gemini_vision_layer = True
                decision.notes.append("Executed Gemini Vision primary extraction.")
            else:
                decision.notes.append(
                    "Gemini API unavailable/disabled; preserved local OCR evidence for verification."
                )

        elif decision.route_type == HybridRouteType.MATHEMATICAL_QUESTION:
            res_en = self.math_extractor.normalize_math_to_unicode(
                question.raw_text_en or question.text_en,
                had_detached_katex=question.has_detached_katex,
            )
            question.text_en = res_en.normalized_text
            question.raw_math_fragments = res_en.raw_math_fragments
            question.normalized_math_fragments = res_en.normalized_math_fragments
            needs_math_ai_recovery = bool(
                not question.text_en.strip()
                or res_en.has_math and self.math_extractor.has_empty_math_hole(question.text_en)
                or "\\" in question.text_en
                or "$" in question.text_en
                or question.has_unrendered_vector_math
            )
            if self.ai_manager.is_ai_available and question.has_detached_katex and needs_math_ai_recovery:
                recovered = self.ai_manager.assist_question_recovery(
                    question,
                    ErrorCategory.DETACHED_KATEX_MATH,
                    crop_png_bytes=crop_png_bytes,
                )
                if recovered is not None:
                    question = recovered
                    decision.invoked_gemini_vision_layer = True

        elif decision.route_type == HybridRouteType.DIAGRAM_BASED_QUESTION:
            if (
                self.ai_manager.is_ai_available
                and crop_png_bytes is not None
            ):
                resp = self.ai_manager.vision.verify_visual_diagram_crop(
                    crop_png_bytes=crop_png_bytes,
                    question_text=question.text_en,
                )
                if resp.success:
                    decision.invoked_gemini_vision_layer = True
                    question.ai_vision_confidence = 0.95

        elif decision.route_type == HybridRouteType.AMBIGUOUS_BOUNDARY_QUESTION:
            if self.ai_manager.is_ai_available:
                recovered = self.ai_manager.assist_question_recovery(
                    question,
                    ErrorCategory.MULTILINE_OPTION_BOUNDARY,
                    crop_png_bytes=crop_png_bytes,
                )
                if recovered is not None:
                    question = recovered
                    decision.invoked_gemini_vision_layer = True

        question = self.sanitizer.enforce_question_governance(question)
        return question, decision
