"""
Pipeline Job Status, Checkpointing, and Final Shift Publishing Gate Models
(`models/pipeline_status.py`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from .verification_result import LayerValidationResult, VerificationStatus


class ShiftPublishStatus(str, Enum):
    """Final Zero-Tolerance Quality Gate publishing decision for an entire shift."""

    READY = "READY"
    BLOCKED = "BLOCKED"


class PipelineJobStatus(str, Enum):
    """Execution lifecycle state for a PDF conversion job."""

    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    CHECKPOINTED = "CHECKPOINTED"
    COMPLETED_READY = "COMPLETED_READY"
    COMPLETED_BLOCKED = "COMPLETED_BLOCKED"
    ABORTED_ERROR = "ABORTED_ERROR"


@dataclass
class CheckpointState:
    """Resumable page-by-page checkpoint state stored on disk."""

    job_id: str
    source_filename: str
    source_sha256: str
    total_pages: int
    last_completed_page: int
    extracted_question_count: int
    status: PipelineJobStatus
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "source_filename": self.source_filename,
            "source_sha256": self.source_sha256,
            "total_pages": self.total_pages,
            "last_completed_page": self.last_completed_page,
            "extracted_question_count": self.extracted_question_count,
            "status": self.status.value,
            "updated_at": self.updated_at,
        }


@dataclass
class ShiftQualityReport:
    """
    Aggregated 9-Layer Zero-Tolerance Quality Report for an entire examination shift.
    A shift reaches READY if and only if 100% of questions are VERIFIED and 0 blocking
    issues exist across all 9 layers.
    """

    source_filename: str
    source_sha256: str
    expected_total_questions: int
    extracted_total_questions: int
    publish_status: ShiftPublishStatus
    status_counts: Dict[str, int] = field(default_factory=dict)
    shift_layer_results: List[LayerValidationResult] = field(default_factory=list)
    blocking_reasons: List[str] = field(default_factory=list)
    unresolved_question_numbers: List[int] = field(default_factory=list)
    self_corrected_question_numbers: List[int] = field(default_factory=list)
    source_coverage_percent: float = 0.0
    traceability_percent: float = 0.0
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def is_ready_for_publish(self) -> bool:
        return (
            self.publish_status == ShiftPublishStatus.READY
            and len(self.blocking_reasons) == 0
            and len(self.unresolved_question_numbers) == 0
            and self.extracted_total_questions == self.expected_total_questions
            and self.status_counts.get(VerificationStatus.VERIFIED.value, 0)
            == self.expected_total_questions
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_filename": self.source_filename,
            "source_sha256": self.source_sha256,
            "expected_total_questions": self.expected_total_questions,
            "extracted_total_questions": self.extracted_total_questions,
            "publish_status": self.publish_status.value,
            "is_ready_for_publish": self.is_ready_for_publish,
            "status_counts": self.status_counts,
            "shift_layer_results": [lr.to_dict() for lr in self.shift_layer_results],
            "blocking_reasons": self.blocking_reasons,
            "unresolved_question_numbers": self.unresolved_question_numbers,
            "self_corrected_question_numbers": self.self_corrected_question_numbers,
            "source_coverage_percent": round(self.source_coverage_percent, 2),
            "traceability_percent": round(self.traceability_percent, 2),
            "generated_at": self.generated_at,
        }
