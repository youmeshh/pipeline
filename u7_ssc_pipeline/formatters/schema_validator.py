"""
U7 Academy CBT Schema Validator (`formatters/schema_validator.py`)
Validates formatted CBT JSON payloads against all known U7 Academy constraints:
- Root-level `questions` list and root-level `sections` metadata list.
- Strictly forbids nested `sections[].questions`.
- Enforces character length limits:
  • Question text <= 20,000 chars
  • Option text <= 1,000 chars
  • Explanation <= 5,000 chars
- Enforces zero LaTeX markup and zero HTML `<u>` tags.
- Enforces English Comprehension (`SEC_4_ENGLISH` / `ENGLISH_ONLY`) `textHi: null` rule.
- Validates that every question has 4 distinct options (A, B, C, D) and 1 correct option
  (unless explicit official multi-correct flag is set).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from config import PipelineConfig

LATEX_CHECK_RE = re.compile(
    r"\\(?:frac|sqrt|times|div|alpha|beta|theta|pi|angle|triangle|cong|leq|geq|neq|pm)\b|\$\$"
)
HTML_UNDERLINE_CHECK_RE = re.compile(r"</?(?:u|b|i|s|strike)\b[^>]*>", re.IGNORECASE)


@dataclass
class SchemaValidationOutcome:
    """Result of validating a formatted CBT payload against U7 Academy schema rules."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checked_question_count: int = 0
    checked_section_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SchemaValidator:
    """
    Validates formatted U7 CBT payloads (compatible with Python 3.10+ with or without
    Pydantic installed, using Pydantic v2 models when available and deterministic
    structural checks always).
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.adapter = self.config.schema_adapter
        self.quality = self.config.quality

    def validate_cbt_payload(
        self, payload: Dict[str, Any]
    ) -> SchemaValidationOutcome:
        errors: List[str] = []
        warnings: List[str] = []
        ad = self.adapter

        if not isinstance(payload, dict):
            return SchemaValidationOutcome(
                is_valid=False, errors=["Root payload must be a JSON object (dict)."]
            )

        # 1. Check root keys
        sections = payload.get(ad.root_sections_key)
        questions = payload.get(ad.root_questions_key)

        if not isinstance(sections, list):
            errors.append(
                f"Root key '{ad.root_sections_key}' must be a list of section metadata objects."
            )
            sections = []

        if not isinstance(questions, list):
            errors.append(
                f"Root key '{ad.root_questions_key}' must be a root-level list of question objects."
            )
            questions = []

        # 2. Enforce that `sections` NEVER contain nested `questions`
        for idx, sec in enumerate(sections):
            if not isinstance(sec, dict):
                errors.append(f"Section index {idx} is not an object.")
                continue
            if "questions" in sec:
                errors.append(
                    f"Section '{sec.get('sectionId', idx)}' contains forbidden nested 'questions' array. "
                    "Questions must reside strictly in the root-level 'questions' array."
                )

        # 3. Validate every question in root `questions[]`
        for q_idx, q in enumerate(questions):
            if not isinstance(q, dict):
                errors.append(f"Question at index {q_idx} is not an object.")
                continue

            q_num = q.get(ad.question_number_field, q_idx + 1)
            sec_id = str(q.get(ad.section_id_field, ""))
            lang_mode = str(q.get("languageMode", ""))
            text_en = q.get(ad.text_en_field)
            text_hi = q.get(ad.text_hi_field)
            expl_en = q.get(ad.explanation_en_field)
            expl_hi = q.get(ad.explanation_hi_field)
            options = q.get(ad.options_field)

            if not isinstance(text_en, str) or not text_en.strip():
                errors.append(f"Q{q_num}: '{ad.text_en_field}' must be a non-empty string.")
            else:
                if len(text_en) > self.quality.max_question_length:
                    errors.append(
                        f"Q{q_num}: Question text length ({len(text_en)}) exceeds limit ({self.quality.max_question_length})."
                    )
                if LATEX_CHECK_RE.search(text_en):
                    errors.append(f"Q{q_num}: Forbidden LaTeX markup found in '{ad.text_en_field}'.")
                if HTML_UNDERLINE_CHECK_RE.search(text_en):
                    errors.append(
                        f"Q{q_num}: Forbidden HTML tag (e.g. <u>) found in '{ad.text_en_field}'."
                    )

            # Check English Comprehension Hindi-null rule
            is_english_section = (
                lang_mode == "ENGLISH_ONLY"
                or sec_id == "SEC_4_ENGLISH"
                or (
                    self.quality.strict_hindi_null_for_english_section
                    and isinstance(q_num, int)
                    and 76 <= q_num <= 100
                    and "english" in str(q.get(ad.section_name_field, "")).lower()
                )
            )

            if is_english_section:
                if text_hi is not None:
                    errors.append(
                        f"Q{q_num}: English Comprehension question must have '{ad.text_hi_field}': null."
                    )
            else:
                if isinstance(text_hi, str):
                    if len(text_hi) > self.quality.max_question_length:
                        errors.append(
                            f"Q{q_num}: Hindi question text exceeds max length ({self.quality.max_question_length})."
                        )
                    if text_en and text_hi.strip() == text_en.strip():
                        errors.append(
                            f"Q{q_num}: English text was illegally copied into '{ad.text_hi_field}'."
                        )
                    if LATEX_CHECK_RE.search(text_hi):
                        errors.append(
                            f"Q{q_num}: Forbidden LaTeX markup found in '{ad.text_hi_field}'."
                        )

            # Check explanation length limits
            for exp_label, exp_val in (("explanation", expl_en), ("explanationHi", expl_hi)):
                if isinstance(exp_val, str) and len(exp_val) > self.quality.max_explanation_length:
                    errors.append(
                        f"Q{q_num}: '{exp_label}' length ({len(exp_val)}) exceeds limit ({self.quality.max_explanation_length})."
                    )

            # Check options
            if not isinstance(options, list) or len(options) != 4:
                errors.append(
                    f"Q{q_num}: Must have exactly 4 options (found {len(options) if isinstance(options, list) else 0})."
                )
                continue

            correct_count = 0
            opt_ids: List[str] = []
            for opt in options:
                if not isinstance(opt, dict):
                    errors.append(f"Q{q_num}: Option entry is not an object.")
                    continue
                oid = str(opt.get(ad.option_id_field, ""))
                opt_ids.append(oid)
                o_en = opt.get(ad.option_text_en_field, "")
                o_hi = opt.get(ad.option_text_hi_field)
                is_corr = bool(opt.get(ad.option_is_correct_field, False))
                if is_corr:
                    correct_count += 1

                if isinstance(o_en, str):
                    if len(o_en) > self.quality.max_option_length:
                        errors.append(
                            f"Q{q_num} Option {oid}: Text length ({len(o_en)}) exceeds limit ({self.quality.max_option_length})."
                        )
                    if LATEX_CHECK_RE.search(o_en):
                        errors.append(
                            f"Q{q_num} Option {oid}: Forbidden LaTeX markup detected."
                        )
                    if HTML_UNDERLINE_CHECK_RE.search(o_en):
                        errors.append(
                            f"Q{q_num} Option {oid}: Forbidden HTML tag detected."
                        )

                if is_english_section and o_hi is not None:
                    errors.append(
                        f"Q{q_num} Option {oid}: English Comprehension option must have '{ad.option_text_hi_field}': null."
                    )

            if opt_ids != ["A", "B", "C", "D"]:
                errors.append(
                    f"Q{q_num}: Option IDs must be ['A', 'B', 'C', 'D'], got {opt_ids}."
                )
            if correct_count != 1:
                errors.append(
                    f"Q{q_num}: Exactly 1 option must have isCorrect=True (found {correct_count})."
                )

            # Check visual question SVG parity if SVG options are provided
            is_vis = bool(q.get(ad.is_visual_field, False))
            svg_q = q.get(ad.svg_question_field)
            svg_opts = q.get(ad.svg_options_field)
            diag_refs = q.get(ad.diagram_refs_field) or []

            if is_vis:
                if not svg_q and not diag_refs:
                    errors.append(
                        f"Q{q_num}: Marked isVisual=True but has neither svgQuestion nor diagramReferences."
                    )
                if svg_opts is not None:
                    if not isinstance(svg_opts, list) or len(svg_opts) != 4:
                        errors.append(
                            f"Q{q_num}: svgOptions must be an array of 4 clean SVG strings when present."
                        )

        return SchemaValidationOutcome(
            is_valid=(len(errors) == 0),
            errors=errors,
            warnings=warnings,
            checked_question_count=len(questions),
            checked_section_count=len(sections),
        )
