"""
U7 Academy CBT Formatter (`formatters/u7_cbt_formatter.py`)
Upgraded to address Defect C, Defect D, and Defect H:
- Questions are stored in the root-level `questions` array.
- `sections` contain metadata only; NEVER create nested `sections[].questions`.
- Preserves both `questionNumber` (`1..N`) and `originalQuestionNumber` / `originalNumberLabel` (`Q201..Q300`, `Q2101..Q2200`).
- Question text maximum: 20,000 characters.
- Option text maximum: 1,000 characters.
- Explanation maximum: 5,000 characters.
- Use Unicode; do NOT use LaTeX markup.
- English Comprehension section (`SEC_4_ENGLISH` / `ENGLISH_ONLY`) must follow the Hindi-field null rule regardless of question numbering.
- Do not silently copy English text into Hindi fields.
- Do not assume every shift has 100 questions or every section has 25 questions.
- Configurable Flutter formatting compatibility (`flutter_format_style`: `BRACKET_TAG` or `SYMBOL_DELIMITED`)
  with zero HTML underline tags (`<u>`).
- Explicitly records `backendSchemaIntegrationStatus` (`"VERIFIED"` vs `"PENDING_LOCAL_INTEGRATION"`)
  so Antigravity knows whether `FullTest.js` and Flutter `FormattedText` have been locally bound.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional

from config import PipelineConfig
from models.extracted_question import (
    ExtractedQuestion,
    ExtractedSection,
    LanguageMode,
)
from models.source_document import SourceDocumentMetadata
from models.verification_result import (
    QuestionVerificationResult,
    VerificationStatus,
)


class U7CBTFormatter:
    """
    Formats verified `ExtractedQuestion` objects into the U7 Academy CBT JSON payload
    via a configurable `SchemaAdapterConfig`.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.adapter = self.config.schema_adapter

    def derive_sections_metadata(
        self, questions: List[ExtractedQuestion]
    ) -> List[ExtractedSection]:
        """
        Dynamically derive metadata-only section records from the actual extracted questions
        without assuming every shift has 100 questions or every section has 25 questions.
        """
        grouped: "OrderedDict[str, List[ExtractedQuestion]]" = OrderedDict()
        for q in questions:
            grouped.setdefault(q.section_id, []).append(q)

        sections: List[ExtractedSection] = []
        for idx, (sec_id, sec_questions) in enumerate(grouped.items(), start=1):
            q_nums = [q.question_number for q in sec_questions]
            first_q = sec_questions[0]
            sections.append(
                ExtractedSection(
                    section_id=sec_id,
                    section_number=idx,
                    section_name=first_q.section_name,
                    language_mode=first_q.language_mode,
                    start_question_number=min(q_nums),
                    end_question_number=max(q_nums),
                    question_count=len(sec_questions),
                )
            )
        return sections

    def format_question_dict(
        self,
        question: ExtractedQuestion,
        verification: Optional[QuestionVerificationResult] = None,
    ) -> Dict[str, Any]:
        """Format a single `ExtractedQuestion` according to `SchemaAdapterConfig`."""
        ad = self.adapter
        is_en_only = question.language_mode == LanguageMode.ENGLISH_ONLY

        formatted_options: List[Dict[str, Any]] = []
        for idx, opt in enumerate(question.options):
            opt_svg = None
            if question.svg_options and idx < len(question.svg_options):
                opt_svg = question.svg_options[idx]
            elif opt.svg_code:
                opt_svg = opt.svg_code

            formatted_options.append(
                {
                    ad.option_id_field: opt.option_id,
                    ad.option_text_en_field: opt.text_en,
                    ad.option_text_hi_field: None if is_en_only else opt.text_hi,
                    ad.option_is_correct_field: bool(opt.is_correct),
                    "svgCode": opt_svg,
                    "bbox": opt.bbox.to_dict() if opt.bbox else None,
                }
            )

        status_val = (
            verification.status.value
            if verification is not None
            else VerificationStatus.NEEDS_REVIEW.value
        )

        payload: Dict[str, Any] = {
            ad.question_id_field: question.question_id,
            ad.question_number_field: question.question_number,
            ad.original_number_field: (
                question.original_question_number or question.question_number
            ),
            ad.original_label_field: question.original_number_label,
            ad.section_id_field: question.section_id,
            ad.section_name_field: question.section_name,
            "languageMode": question.language_mode.value,
            ad.text_en_field: question.text_en,
            ad.text_hi_field: None if is_en_only else question.text_hi,
            ad.passage_en_field: (
                question.passage.text_en if question.passage else None
            ),
            ad.passage_hi_field: (
                None
                if is_en_only
                else (question.passage.text_hi if question.passage else None)
            ),
            ad.options_field: formatted_options,
            ad.is_visual_field: question.is_visual,
            ad.svg_question_field: question.svg_question,
            ad.svg_options_field: question.svg_options,
            ad.diagram_refs_field: [d.to_dict() for d in question.diagram_assets],
            ad.explanation_en_field: question.explanation_en,
            ad.explanation_hi_field: (
                None if is_en_only else question.explanation_hi
            ),
            ad.verification_status_field: status_val,
            ad.traceability_field: {
                "sourceFilename": question.source_filename,
                "sourceSha256": question.source_sha256,
                "sourcePage": question.source_page,
                "readingOrderIndex": question.reading_order_index,
                "questionBbox": (
                    question.question_bbox.to_dict()
                    if question.question_bbox
                    else None
                ),
                "extractionMethod": question.extraction_method.value,
                "answerEvidence": (
                    question.answer_evidence.to_dict()
                    if question.answer_evidence
                    else None
                ),
            },
        }
        return payload

    def format_shift_cbt_payload(
        self,
        doc_metadata: SourceDocumentMetadata,
        questions: List[ExtractedQuestion],
        verifications: Optional[List[QuestionVerificationResult]] = None,
        publish_status: str = "BLOCKED",
    ) -> Dict[str, Any]:
        """
        Build the complete root-level U7 Academy CBT payload.
        Guarantees:
        - `sections[]` contains ONLY section metadata (no nested `questions` key).
        - `questions[]` resides at the root level.
        """
        ad = self.adapter
        ver_map: Dict[int, QuestionVerificationResult] = {}
        if verifications:
            for v in verifications:
                ver_map[v.question_number] = v

        sections = self.derive_sections_metadata(questions)
        formatted_sections = [s.to_dict() for s in sections]
        formatted_questions = [
            self.format_question_dict(q, ver_map.get(q.question_number))
            for q in questions
        ]

        integration_status = (
            "VERIFIED"
            if ad.backend_schema_verified
            else "PENDING_LOCAL_INTEGRATION"
        )

        return {
            ad.root_metadata_key: {
                "examName": doc_metadata.exam_name,
                "examDate": doc_metadata.exam_date,
                "tier": doc_metadata.tier,
                "shift": doc_metadata.shift,
                "sourceFilename": doc_metadata.filename,
                "sourceSha256": doc_metadata.sha256_hash,
                "totalPages": doc_metadata.total_pages,
                "pdfCategory": doc_metadata.overall_category.value,
                "totalQuestions": len(formatted_questions),
                "totalSections": len(formatted_sections),
                "publishStatus": publish_status,
                "flutterFormatStyle": ad.flutter_format_style,
                "backendSchemaVerified": ad.backend_schema_verified,
                "backendSchemaIntegrationStatus": integration_status,
                "schemaAdapterNote": (
                    "Configurable U7 CBT Schema Adapter v2.0 (AI-First Hybrid). "
                    "Final FullTest.js field bindings and Flutter FormattedText parser compatibility "
                    "must be verified by Antigravity against the local backend."
                ),
            },
            ad.root_sections_key: formatted_sections,
            ad.root_questions_key: formatted_questions,
        }
