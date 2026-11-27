"""
Self-Correction & Error Learning Models (`models/correction_record.py`)
Tracks every autonomous retry, before-and-after comparison, evidence validation,
and reusable learning records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class ErrorCategory(str, Enum):
    """Taxonomy of extraction and verification failures encountered in SSC CGL PDFs."""

    DETACHED_KATEX_MATH = "DETACHED_KATEX_MATH"
    MATRIX_DIAGRAM_MISSING = "MATRIX_DIAGRAM_MISSING"
    OPTION_CROP_TRUNCATED = "OPTION_CROP_TRUNCATED"
    MULTILINE_OPTION_BOUNDARY = "MULTILINE_OPTION_BOUNDARY"
    RICH_FORMATTING_LOSS = "RICH_FORMATTING_LOSS"
    LOW_OCR_CONFIDENCE = "LOW_OCR_CONFIDENCE"
    BILINGUAL_SPLIT_FAILURE = "BILINGUAL_SPLIT_FAILURE"
    HINDI_NULL_RULE_VIOLATION = "HINDI_NULL_RULE_VIOLATION"
    MISSING_ANSWER_KEY = "MISSING_ANSWER_KEY"
    LATEX_RESIDUE_DETECTED = "LATEX_RESIDUE_DETECTED"
    HTML_TAG_RESIDUE_DETECTED = "HTML_TAG_RESIDUE_DETECTED"
    MISSING_DIAGRAM_ASSET = "MISSING_DIAGRAM_ASSET"


@dataclass
class CorrectionAttempt:
    """Single bounded attempt by the Self-Correction Engine."""

    attempt_number: int
    error_category: ErrorCategory
    previous_method: str
    selected_method: str
    used_gemini_ai: bool
    before_snapshot: Dict[str, Any]
    after_snapshot: Dict[str, Any]
    evidence_verified: bool
    resulting_status: str
    confidence: float
    notes: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt_number": self.attempt_number,
            "error_category": self.error_category.value,
            "previous_method": self.previous_method,
            "selected_method": self.selected_method,
            "used_gemini_ai": self.used_gemini_ai,
            "before_snapshot": self.before_snapshot,
            "after_snapshot": self.after_snapshot,
            "evidence_verified": self.evidence_verified,
            "resulting_status": self.resulting_status,
            "confidence": round(self.confidence, 4),
            "notes": self.notes,
            "timestamp": self.timestamp,
        }


@dataclass
class CorrectionRecord:
    """Complete audit trail of self-correction for a specific question and source PDF."""

    record_id: str
    source_filename: str
    source_sha256: str
    question_number: int
    page_number: int
    pdf_category: str
    initial_status: str
    final_status: str
    attempts: List[CorrectionAttempt] = field(default_factory=list)
    accepted_correction: bool = False
    root_cause: Optional[str] = None
    reusable_rule_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "source_filename": self.source_filename,
            "source_sha256": self.source_sha256,
            "question_number": self.question_number,
            "page_number": self.page_number,
            "pdf_category": self.pdf_category,
            "initial_status": self.initial_status,
            "final_status": self.final_status,
            "attempts": [a.to_dict() for a in self.attempts],
            "accepted_correction": self.accepted_correction,
            "root_cause": self.root_cause,
            "reusable_rule_id": self.reusable_rule_id,
        }
