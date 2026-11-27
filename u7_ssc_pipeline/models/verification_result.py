"""
Verification Status & 9-Layer Quality Control Models (`models/verification_result.py`)
Implements the strict Zero-Tolerance statuses:
VERIFIED, MISMATCH, NEEDS_REVIEW, MISSING, DUPLICATE, FAILED.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class VerificationStatus(str, Enum):
    """Allowed Zero-Tolerance Quality Control statuses per question."""

    VERIFIED = "VERIFIED"
    MISMATCH = "MISMATCH"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    MISSING = "MISSING"
    DUPLICATE = "DUPLICATE"
    FAILED = "FAILED"


@dataclass
class FieldComparison:
    """Side-by-side comparison between original PDF source evidence and extracted CBT content."""

    field_name: str  # e.g. "question_text", "options", "passage", "math", "diagram", "formatting", "numbering"
    original_value: str
    extracted_value: str
    matches: bool
    similarity_score: float = 1.0
    discrepancy_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_name": self.field_name,
            "original_value": self.original_value,
            "extracted_value": self.extracted_value,
            "matches": self.matches,
            "similarity_score": round(self.similarity_score, 4),
            "discrepancy_reason": self.discrepancy_reason,
        }


@dataclass
class LayerValidationResult:
    """Validation outcome for one of the 9 Zero-Tolerance Quality Control layers."""

    layer_number: int
    layer_name: str
    passed: bool
    status: VerificationStatus
    issues: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_number": self.layer_number,
            "layer_name": self.layer_name,
            "passed": self.passed,
            "status": self.status.value,
            "issues": self.issues,
            "metrics": self.metrics,
        }


@dataclass
class QuestionVerificationResult:
    """Comprehensive source verification report for a single extracted question."""

    question_id: str
    question_number: int
    source_filename: str
    source_sha256: str
    source_page: int
    extraction_method: str
    status: VerificationStatus
    comparisons: List[FieldComparison] = field(default_factory=list)
    layer_results: List[LayerValidationResult] = field(default_factory=list)
    blocking_errors: List[str] = field(default_factory=list)
    review_warnings: List[str] = field(default_factory=list)
    correction_attempts_count: int = 0
    was_self_corrected: bool = False

    @property
    def is_verified(self) -> bool:
        return (
            self.status == VerificationStatus.VERIFIED
            and len(self.blocking_errors) == 0
            and all(layer.passed for layer in self.layer_results)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question_number": self.question_number,
            "source_filename": self.source_filename,
            "source_sha256": self.source_sha256,
            "source_page": self.source_page,
            "extraction_method": self.extraction_method,
            "status": self.status.value,
            "is_verified": self.is_verified,
            "comparisons": [c.to_dict() for c in self.comparisons],
            "layer_results": [lr.to_dict() for lr in self.layer_results],
            "blocking_errors": self.blocking_errors,
            "review_warnings": self.review_warnings,
            "correction_attempts_count": self.correction_attempts_count,
            "was_self_corrected": self.was_self_corrected,
        }
