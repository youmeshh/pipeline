"""
Independent Answer Key Verification Module (`core/answer_key_verifier.py`)
Requirements enforced:
- Preserve original answer-key references.
- Track source of every answer (`OFFICIAL_PDF_HIGHLIGHT`, `OFFICIAL_ANSWER_KEY_TABLE`,
  `OFFICIAL_CHALLENGE_SHEET`, `UNRESOLVED`, `AI_SUGGESTED_UNVERIFIED`).
- Support variable option sets (`A`..`F`) and validate selected IDs against actual extracted options.
- Detect missing answers and route to `NEEDS_REVIEW` rather than inventing answers.
- Detect conflicting answer keys.
- Record answer changes.
- Support multiple correct answers when permitted by policy (`allow_multiple_correct_answers`) or source.
- AI-generated answers must NEVER be treated as verified answer keys.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from config import PipelineConfig
from models.extracted_question import (
    AnswerEvidence,
    AnswerSourceType,
    ExtractedQuestion,
)


class AnswerKeyVerifier:
    """
    Cross-verifies extracted question answers against official SSC answer-key tables
    or response-sheet highlights, rejecting AI-guessed or untraceable answers.
    """

    VALID_OPTION_IDS = {"A", "B", "C", "D", "E", "F"}

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()

    def bind_and_verify_answer(
        self,
        question: ExtractedQuestion,
        external_answer_table: Optional[Dict[int, Tuple[List[str], str]]] = None,
        allow_multiple_correct_from_official: Optional[bool] = None,
    ) -> Tuple[bool, List[str]]:
        """
        Verify or bind the answer key for `question`.
        `external_answer_table`, if provided, maps `question_number` (or `original_question_number`)
        -> `(["B"], "Official Answer Key PDF Table Row 12")`.
        Returns `(is_verified, issues)`.
        """
        issues: List[str] = []
        q_num = question.question_number
        orig_num = question.original_question_number or q_num
        evidence = question.answer_evidence
        allow_multi = (
            allow_multiple_correct_from_official
            if allow_multiple_correct_from_official is not None
            else self.config.quality.allow_multiple_correct_answers
        )

        # 1. Merge external authoritative answer table if provided (supports normalized or original question number)
        lookup_key: Optional[int] = None
        if external_answer_table:
            if q_num in external_answer_table:
                lookup_key = q_num
            elif orig_num in external_answer_table:
                lookup_key = orig_num

        if external_answer_table and lookup_key is not None:
            ext_opts, ext_ref = external_answer_table[lookup_key]
            normalized_ext = [
                o.strip().upper()
                for o in ext_opts
                if o.strip().upper() in self.VALID_OPTION_IDS
            ]

            if evidence is None or evidence.source_type == AnswerSourceType.UNRESOLVED:
                evidence = AnswerEvidence(
                    question_number=q_num,
                    selected_option_ids=normalized_ext,
                    source_type=AnswerSourceType.OFFICIAL_ANSWER_KEY_TABLE,
                    source_reference=ext_ref,
                    confidence=1.0,
                )
                question.answer_evidence = evidence
            elif evidence.selected_option_ids != normalized_ext:
                old_sel = ",".join(evidence.selected_option_ids)
                new_sel = ",".join(normalized_ext)
                evidence.has_conflict = True
                evidence.conflict_notes = (
                    f"Conflict between {evidence.source_type.value} ({old_sel}) "
                    f"and OFFICIAL_ANSWER_KEY_TABLE ({new_sel} @ {ext_ref})."
                )
                evidence.change_history.append(
                    f"Detected conflict: existing={old_sel} vs table={new_sel}"
                )

        # 2. Check for missing answer evidence
        if evidence is None:
            marked = [opt.option_id for opt in question.options if opt.is_correct]
            if marked:
                question.answer_evidence = AnswerEvidence(
                    question_number=q_num,
                    selected_option_ids=marked,
                    source_type=AnswerSourceType.UNRESOLVED,
                    source_reference="Missing traceable source reference for marked option",
                    confidence=0.0,
                )
                issues.append(
                    f"Q{q_num}: Option {marked} marked correct without traceable AnswerEvidence."
                )
                return False, issues

            issues.append(f"Q{q_num}: Missing answer key (no traceable evidence found).")
            return False, issues

        # 3. Reject AI-suggested answers as verified keys
        if evidence.source_type == AnswerSourceType.AI_SUGGESTED_UNVERIFIED:
            issues.append(
                f"Q{q_num}: Answer came from AI_SUGGESTED_UNVERIFIED; AI answers are strictly forbidden from passing verification."
            )
            return False, issues

        if evidence.source_type == AnswerSourceType.UNRESOLVED:
            issues.append(
                f"Q{q_num}: Answer source is UNRESOLVED ({evidence.source_reference})."
            )
            return False, issues

        # 4. Check for conflicts
        if evidence.has_conflict:
            issues.append(
                f"Q{q_num}: Conflicting answer keys detected: {evidence.conflict_notes}"
            )
            return False, issues

        # 5. Validate selected option IDs against both VALID_OPTION_IDS and actual question options
        selected = [o.strip().upper() for o in evidence.selected_option_ids if o.strip()]
        if not selected:
            issues.append(f"Q{q_num}: AnswerEvidence has empty selected_option_ids.")
            return False, issues

        invalid_ids = [o for o in selected if o not in self.VALID_OPTION_IDS]
        if invalid_ids:
            issues.append(
                f"Q{q_num}: Invalid answer option IDs {invalid_ids}; must be in A..F."
            )
            return False, issues

        present_opt_ids = {opt.option_id for opt in question.options}
        if present_opt_ids:
            missing_from_question = [o for o in selected if o not in present_opt_ids]
            if missing_from_question:
                issues.append(
                    f"Q{q_num}: Answer refers to option(s) {missing_from_question} not present in extracted options {sorted(present_opt_ids)}."
                )
                return False, issues

        if len(selected) > 1 and not allow_multi:
            issues.append(
                f"Q{q_num}: Multiple correct options {selected} found, but multiple-correct policy is not enabled for this shift."
            )
            return False, issues

        if not evidence.source_reference or not evidence.source_reference.strip():
            issues.append(f"Q{q_num}: AnswerEvidence is missing source_reference.")
            return False, issues

        # Synchronize option `is_correct` flags with verified AnswerEvidence
        for opt in question.options:
            opt.is_correct = opt.option_id in selected

        return True, issues
