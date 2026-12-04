"""
Extracted Question, Option, Passage, Diagram, and Source Traceability Models
(`models/extracted_question.py`)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ExtractionMethod(str, Enum):
    """Identifies the primary or hybrid method used to extract a question or region."""

    PYMUPDF_SPANS = "pymupdf_spans"
    PDFPLUMBER_LAYOUT = "pdfplumber_layout"
    PYPDF_TEXT = "pypdf_text"
    OCR_RAPIDOCR = "ocr_rapidocr"
    OCR_TESSERACT = "ocr_tesseract"
    HYBRID_TEXT_AND_OCR = "hybrid_text_and_ocr"
    VECTOR_MATH_RECONSTRUCTOR = "vector_math_reconstructor"
    GEMINI_VISION_PRIMARY = "gemini_vision_primary"
    GEMINI_VISION_ASSISTED = "gemini_vision_assisted"
    AI_FIRST_HYBRID_CONSENSUS = "ai_first_hybrid_consensus"


class LanguageMode(str, Enum):
    """Language governance mode for a question or section."""

    BILINGUAL_EN_HI = "BILINGUAL_EN_HI"
    ENGLISH_ONLY = "ENGLISH_ONLY"
    HINDI_ONLY = "HINDI_ONLY"


class AnswerSourceType(str, Enum):
    """Authoritative source of an answer key entry."""

    OFFICIAL_PDF_HIGHLIGHT = "OFFICIAL_PDF_HIGHLIGHT"
    OFFICIAL_ANSWER_KEY_TABLE = "OFFICIAL_ANSWER_KEY_TABLE"
    OFFICIAL_CHALLENGE_SHEET = "OFFICIAL_CHALLENGE_SHEET"
    UNRESOLVED = "UNRESOLVED"
    AI_SUGGESTED_UNVERIFIED = "AI_SUGGESTED_UNVERIFIED"


@dataclass
class BoundingBox:
    """Normalized or PDF-point bounding box coordinates on a specific page."""

    page_number: int
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def is_valid(self) -> bool:
        return self.page_number >= 1 and self.x1 > self.x0 and self.y1 > self.y0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_number": self.page_number,
            "x0": round(self.x0, 2),
            "y0": round(self.y0, 2),
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
        }


@dataclass
class RichTextSpan:
    """Represents a text fragment with font styling and positional metadata."""

    text: str
    bbox: BoundingBox
    font_name: str = ""
    font_size: float = 10.0
    is_bold: bool = False
    is_italic: bool = False
    is_underlined: bool = False
    is_strikethrough: bool = False
    is_superscript: bool = False
    is_subscript: bool = False
    ocr_confidence: Optional[float] = None
    color_rgb: Optional[Tuple[int, int, int]] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["bbox"] = self.bbox.to_dict()
        return data


@dataclass
class DiagramAsset:
    """Represents an extracted original image, rendered region crop, or vector SVG."""

    asset_id: str
    question_number: int
    page_number: int
    bbox: BoundingBox
    asset_type: str  # "embedded_raster", "vector_region_crop", "vector_svg"
    file_path: Optional[str] = None
    svg_content: Optional[str] = None
    sha256_hash: Optional[str] = None
    width_px: int = 0
    height_px: int = 0
    target_role: str = "question"  # "question", "option_A", "option_B", "option_C", "option_D"
    is_matrix_diagram: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "question_number": self.question_number,
            "page_number": self.page_number,
            "bbox": self.bbox.to_dict(),
            "asset_type": self.asset_type,
            "file_path": self.file_path,
            "svg_content": self.svg_content,
            "sha256_hash": self.sha256_hash,
            "width_px": self.width_px,
            "height_px": self.height_px,
            "target_role": self.target_role,
            "is_matrix_diagram": self.is_matrix_diagram,
        }


@dataclass
class ExtractedOption:
    """Single option (A, B, C, or D) with bilingual text, SVG/diagram/imageUrl support, and coordinates."""

    option_id: str  # "A", "B", "C", "D"
    raw_text_en: str
    text_en: str
    raw_text_hi: Optional[str] = None
    text_hi: Optional[str] = None
    is_correct: bool = False
    bbox: Optional[BoundingBox] = None
    svg_code: Optional[str] = None
    diagram_asset: Optional[DiagramAsset] = None
    image_url: Optional[str] = None
    ocr_confidence: Optional[float] = None
    has_math: bool = False
    is_multiline: bool = False
    has_unrendered_vector_math: bool = False
    has_stacked_fraction: bool = False
    is_visual_verified: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "option_id": self.option_id,
            "raw_text_en": self.raw_text_en,
            "text_en": self.text_en,
            "raw_text_hi": self.raw_text_hi,
            "text_hi": self.text_hi,
            "is_correct": self.is_correct,
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "svg_code": self.svg_code,
            "diagram_asset": self.diagram_asset.to_dict() if self.diagram_asset else None,
            "image_url": self.image_url or (self.diagram_asset.file_path if self.diagram_asset else None),
            "ocr_confidence": self.ocr_confidence,
            "has_math": self.has_math,
            "is_multiline": self.is_multiline,
            "has_unrendered_vector_math": self.has_unrendered_vector_math,
            "has_stacked_fraction": self.has_stacked_fraction,
            "is_visual_verified": self.is_visual_verified,
        }


@dataclass
class ExtractedPassage:
    """Shared reading comprehension passage, cloze test passage, or data interpretation context."""

    passage_id: str
    raw_text_en: str
    text_en: str
    raw_text_hi: Optional[str] = None
    text_hi: Optional[str] = None
    page_number: int = 1
    bbox: Optional[BoundingBox] = None
    linked_question_numbers: List[int] = field(default_factory=list)
    diagram_assets: List[DiagramAsset] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passage_id": self.passage_id,
            "raw_text_en": self.raw_text_en,
            "text_en": self.text_en,
            "raw_text_hi": self.raw_text_hi,
            "text_hi": self.text_hi,
            "page_number": self.page_number,
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "linked_question_numbers": self.linked_question_numbers,
            "diagram_assets": [d.to_dict() for d in self.diagram_assets],
        }


@dataclass
class AnswerEvidence:
    """Audit trail for how a question's correct answer was determined."""

    question_number: int
    selected_option_ids: List[str]  # Almost always 1 element, e.g., ["B"]
    source_type: AnswerSourceType
    source_reference: str  # e.g., "Page 4 green highlight bbox(120,340,290,360)"
    official_question_id: Optional[str] = None
    official_option_id: Optional[str] = None
    confidence: float = 1.0
    has_conflict: bool = False
    conflict_notes: Optional[str] = None
    change_history: List[str] = field(default_factory=list)

    @property
    def is_verified_source(self) -> bool:
        return (
            self.source_type
            in (
                AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT,
                AnswerSourceType.OFFICIAL_ANSWER_KEY_TABLE,
                AnswerSourceType.OFFICIAL_CHALLENGE_SHEET,
            )
            and len(self.selected_option_ids) >= 1
            and not self.has_conflict
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_number": self.question_number,
            "selected_option_ids": self.selected_option_ids,
            "source_type": self.source_type.value,
            "source_reference": self.source_reference,
            "official_question_id": self.official_question_id,
            "official_option_id": self.official_option_id,
            "confidence": self.confidence,
            "has_conflict": self.has_conflict,
            "conflict_notes": self.conflict_notes,
            "change_history": self.change_history,
            "is_verified_source": self.is_verified_source,
        }


@dataclass
class ExtractedSection:
    """Metadata for an examination section (stored in root `sections[]`, never nesting questions)."""

    section_id: str
    section_number: int
    section_name: str
    language_mode: LanguageMode
    start_question_number: int
    end_question_number: int
    question_count: int
    section_name_hi: Optional[str] = None
    duration_minutes: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sectionId": self.section_id,
            "sectionNumber": self.section_number,
            "sectionName": self.section_name,
            "name": self.section_name,
            "nameHi": self.section_name_hi,
            "order": self.section_number,
            "durationMinutes": self.duration_minutes,
            "totalQuestions": self.question_count,
            "languageMode": self.language_mode.value,
            "startQuestionNumber": self.start_question_number,
            "endQuestionNumber": self.end_question_number,
            "questionCount": self.question_count,
        }


@dataclass
class ExtractedQuestion:
    """
    Canonical representation of an extracted SSC CGL question with complete source
    traceability, raw vs formatted content, multi-source evidence (Native PDF, Local OCR,
    Gemini Vision), original source numbering vs normalized CBT numbering, and visual assets.
    """

    question_id: str
    question_number: int  # Normalized CBT sequential number (1..N)
    original_number_label: str  # Original printed label, e.g., "Q.201", "Q.2105", "Q.1"
    section_id: str
    section_name: str
    language_mode: LanguageMode

    # Raw & Formatted Text
    raw_text_en: str
    text_en: str
    raw_text_hi: Optional[str] = None
    text_hi: Optional[str] = None

    # Original Source Numbering & Reading Order (Never conflated with normalized question_number)
    original_question_number: Optional[int] = None
    reading_order_index: int = 0
    expected_option_count: int = 4

    # Multi-Source Evidence (Section 4 AI-Based Cross-Verification)
    native_extracted_text: Optional[str] = None
    ocr_extracted_text: Optional[str] = None
    ai_vision_extracted_text: Optional[str] = None
    ai_vision_confidence: Optional[float] = None
    raw_source_lines: List[Any] = field(default_factory=list)

    # Passage (if part of RC / Cloze / Data Interpretation)
    passage: Optional[ExtractedPassage] = None

    # Options
    options: List[ExtractedOption] = field(default_factory=list)

    # Visual / Diagram Attributes
    is_visual: bool = False
    image_url: Optional[str] = None
    svg_question: Optional[str] = None
    svg_options: Optional[List[str]] = None
    diagram_assets: List[DiagramAsset] = field(default_factory=list)
    is_visual_verified: bool = False

    # Math & Rich Text Flags
    has_math_expressions: bool = False
    raw_math_fragments: List[str] = field(default_factory=list)
    normalized_math_fragments: List[str] = field(default_factory=list)
    has_detached_katex: bool = False
    has_unrendered_vector_math: bool = False
    vector_radical_count: int = 0
    vector_fraction_bar_count: int = 0
    has_zero_width_math_artifact: bool = False
    rich_formatting_markers: List[str] = field(default_factory=list)

    # Answer Key Evidence
    answer_evidence: Optional[AnswerEvidence] = None
    explanation_en: Optional[str] = None
    explanation_hi: Optional[str] = None

    # Traceability Metadata
    source_filename: str = ""
    source_sha256: str = ""
    source_page: int = 1
    question_bbox: Optional[BoundingBox] = None
    extraction_method: ExtractionMethod = ExtractionMethod.PYMUPDF_SPANS
    ocr_confidence: Optional[float] = None
    extraction_warnings: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.original_question_number is None:
            import re
            m = re.search(r"(\d+)", self.original_number_label or "")
            self.original_question_number = int(m.group(1)) if m else self.question_number
        if self.reading_order_index <= 0:
            self.reading_order_index = self.question_number
        if self.native_extracted_text is None and self.raw_text_en:
            self.native_extracted_text = self.raw_text_en

    def to_dict(self) -> Dict[str, Any]:
        primary_img = self.image_url
        if not primary_img:
            for d in self.diagram_assets:
                if d.target_role == "question" and d.file_path:
                    primary_img = d.file_path
                    break
        return {
            "question_id": self.question_id,
            "question_number": self.question_number,
            "original_question_number": self.original_question_number,
            "original_number_label": self.original_number_label,
            "reading_order_index": self.reading_order_index,
            "expected_option_count": self.expected_option_count,
            "section_id": self.section_id,
            "section_name": self.section_name,
            "language_mode": self.language_mode.value,
            "raw_text_en": self.raw_text_en,
            "text_en": self.text_en,
            "raw_text_hi": self.raw_text_hi,
            "text_hi": self.text_hi,
            "native_extracted_text": self.native_extracted_text,
            "ocr_extracted_text": self.ocr_extracted_text,
            "ai_vision_extracted_text": self.ai_vision_extracted_text,
            "ai_vision_confidence": self.ai_vision_confidence,
            "passage": self.passage.to_dict() if self.passage else None,
            "options": [opt.to_dict() for opt in self.options],
            "is_visual": self.is_visual,
            "image_url": primary_img,
            "is_visual_verified": self.is_visual_verified,
            "svg_question": self.svg_question,
            "svg_options": self.svg_options,
            "diagram_assets": [d.to_dict() for d in self.diagram_assets],
            "has_math_expressions": self.has_math_expressions,
            "raw_math_fragments": self.raw_math_fragments,
            "normalized_math_fragments": self.normalized_math_fragments,
            "has_detached_katex": self.has_detached_katex,
            "has_unrendered_vector_math": self.has_unrendered_vector_math,
            "vector_radical_count": self.vector_radical_count,
            "vector_fraction_bar_count": self.vector_fraction_bar_count,
            "has_zero_width_math_artifact": self.has_zero_width_math_artifact,
            "rich_formatting_markers": self.rich_formatting_markers,
            "answer_evidence": (
                self.answer_evidence.to_dict() if self.answer_evidence else None
            ),
            "explanation_en": self.explanation_en,
            "explanation_hi": self.explanation_hi,
            "source_filename": self.source_filename,
            "source_sha256": self.source_sha256,
            "source_page": self.source_page,
            "question_bbox": (
                self.question_bbox.to_dict() if self.question_bbox else None
            ),
            "extraction_method": self.extraction_method.value,
            "ocr_confidence": self.ocr_confidence,
            "extraction_warnings": self.extraction_warnings,
        }
