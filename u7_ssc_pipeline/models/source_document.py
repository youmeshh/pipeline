"""
Source Document & Page Classification Models (`models/source_document.py`)
Tracks SHA-256 integrity, PDF classification (TEXT_BASED, SCANNED, IMAGE_ONLY, HYBRID),
and per-page layout metrics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class PDFCategory(str, Enum):
    """Classification of a PDF document or individual page (Section 3.4 Intelligent Hybrid Routing)."""

    TEXT_BASED = "TEXT_BASED"
    SCANNED = "SCANNED"
    IMAGE_ONLY = "IMAGE_ONLY"
    HYBRID = "HYBRID"
    CORRUPTED_OR_INCOMPLETE = "CORRUPTED_OR_INCOMPLETE"
    NOTICE_OR_NON_EXAM = "NOTICE_OR_NON_EXAM"
    ANSWER_KEY_ONLY = "ANSWER_KEY_ONLY"
    UNKNOWN = "UNKNOWN"


@dataclass
class PageClassification:
    """Metrics and classification for a single PDF page."""

    page_number: int  # 1-indexed
    category: PDFCategory
    width: float
    height: float
    char_count: int = 0
    word_count: int = 0
    image_count: int = 0
    vector_drawing_count: int = 0
    image_coverage_ratio: float = 0.0
    has_katex_or_math_fonts: bool = False
    has_devanagari_unicode: bool = False
    has_corrupted_cmap: bool = False
    detected_fonts: List[str] = field(default_factory=list)
    recommended_method: str = "pymupdf_spans"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["category"] = self.category.value
        return data


@dataclass
class SourceDocumentMetadata:
    """Complete source traceability record for an input SSC CGL examination PDF."""

    filename: str
    file_path: str
    sha256_hash: str
    file_size_bytes: int
    total_pages: int
    overall_category: PDFCategory
    exam_name: str = "SSC CGL"
    exam_date: Optional[str] = None
    tier: Optional[str] = None
    shift: Optional[str] = None
    page_classifications: List[PageClassification] = field(default_factory=list)
    is_encrypted: bool = False
    pdf_producer: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "file_path": self.file_path,
            "sha256_hash": self.sha256_hash,
            "file_size_bytes": self.file_size_bytes,
            "total_pages": self.total_pages,
            "overall_category": self.overall_category.value,
            "exam_name": self.exam_name,
            "exam_date": self.exam_date,
            "tier": self.tier,
            "shift": self.shift,
            "is_encrypted": self.is_encrypted,
            "pdf_producer": self.pdf_producer,
            "page_classifications": [p.to_dict() for p in self.page_classifications],
        }
