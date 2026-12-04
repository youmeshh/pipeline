"""
U7 Academy CBT Formatter (`formatters/u7_cbt_formatter.py`)
Upgraded to address Defect C, Defect D, Defect H, and Bug #8 (Authoritative U7 Backend `FullTest.js` Schema & Flutter `FormattedText`):
- Questions are stored in the root-level `questions` array.
- `sections` contain metadata only; NEVER create nested `sections[].questions`.
  Authoritative `FullTest.js` section metadata:
  `{ name, nameHi, order, durationMinutes, totalQuestions }` (plus backwards-compatible `sectionId`, `sectionNumber`, `sectionName`, `questionCount`).
- Authoritative `FullTest.js` question fields:
  `{ _id, text (max 20000), textHi (max 20000, default null), imageUrl, section, sectionHi, type ('single'|'multiple'), options, explanation (max 5000), explanationHi (max 5000, default null), explanationImageUrl, order }`
- Authoritative `FullTest.js` option fields:
  `{ _id, text (max 1000), textHi (max 1000, default null), imageUrl (default null), isCorrect }`
- Preserves both `order` / `questionNumber` (`1..N`) and `originalQuestionNumber` / `originalNumberLabel` (`Q201..Q300`, `Q2101..Q2200`).
- Use Unicode; do NOT use LaTeX markup.
- English Comprehension section (`SEC_4_ENGLISH` / `ENGLISH_ONLY`) must follow the Hindi-field null rule regardless of question numbering.
- Default Flutter `FormattedText` (`lib/widget/formatted_text.dart`) formatting: `SYMBOL_DELIMITED` (`**bold**`, `__underline__`, `~~strike~~`) with zero HTML `<u>` tags.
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

SECTION_HINDI_NAMES: Dict[str, Optional[str]] = {
    "SEC_1_REASONING": "सामान्य बुद्धिमत्ता और तर्कशक्ति",
    "SEC_2_GA": "सामान्य जागरूकता",
    "SEC_3_QUANT": "मात्रात्मक अभिरुचि",
    "SEC_4_ENGLISH": None,
    "SEC_5_COMPUTER": "कंप्यूटर ज्ञान मॉड्यूल",
    "SEC_6_STATISTICS": "सांख्यिकी",
    "SEC_7_FINANCE_ECON": "वित्त और अर्थशास्त्र",
    "SEC_4_MIXED": "अंग्रेजी और सामान्य जागरूकता",
}


class U7CBTFormatter:
    """
    Formats verified `ExtractedQuestion` objects into the U7 Academy CBT JSON payload
    matching the authoritative `FullTest.js` schema and Flutter `FormattedText` rules.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.adapter = self.config.schema_adapter

    @staticmethod
    def resolve_section_name_hi(section_id: str, section_name: str, is_en_only: bool) -> Optional[str]:
        if is_en_only or section_id == "SEC_4_ENGLISH" or section_name.strip().lower().startswith("english"):
            return None
        if section_id in SECTION_HINDI_NAMES:
            return SECTION_HINDI_NAMES[section_id]
        low = section_name.lower()
        if "reasoning" in low or "intelligence" in low:
            return SECTION_HINDI_NAMES["SEC_1_REASONING"]
        if "awareness" in low:
            return SECTION_HINDI_NAMES["SEC_2_GA"]
        if "quant" in low or "aptitude" in low or "mathematical" in low:
            return SECTION_HINDI_NAMES["SEC_3_QUANT"]
        if "computer" in low:
            return SECTION_HINDI_NAMES["SEC_5_COMPUTER"]
        if "statistic" in low:
            return SECTION_HINDI_NAMES["SEC_6_STATISTICS"]
        if "finance" in low or "econom" in low:
            return SECTION_HINDI_NAMES["SEC_7_FINANCE_ECON"]
        return None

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
            is_en = first_q.language_mode == LanguageMode.ENGLISH_ONLY
            sec_hi = self.resolve_section_name_hi(sec_id, first_q.section_name, is_en)
            sections.append(
                ExtractedSection(
                    section_id=sec_id,
                    section_number=idx,
                    section_name=first_q.section_name,
                    section_name_hi=sec_hi,
                    duration_minutes=15,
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
        """
        Format a single `ExtractedQuestion` according to `FullTest.js` and `SchemaAdapterConfig`.
        Includes exact `FullTest.js` keys (`_id`, `order`, `section`, `sectionHi`, `type`, `imageUrl`,
        `explanationImageUrl`, `options[]._id`, `options[].imageUrl`) alongside traceability fields.
        """
        ad = self.adapter
        is_en_only = question.language_mode == LanguageMode.ENGLISH_ONLY
        sec_hi = self.resolve_section_name_hi(
            question.section_id, question.section_name, is_en_only
        )

        # Determine primary question diagram/math imageUrl if `question.image_url` or a question-level DiagramAsset exists
        question_image_url: Optional[str] = question.image_url
        if not question_image_url:
            for asset in question.diagram_assets:
                if asset.target_role == "question" and asset.file_path:
                    question_image_url = asset.file_path
                    break

        formatted_options: List[Dict[str, Any]] = []
        correct_count = 0
        for idx, opt in enumerate(question.options):
            opt_svg = None
            if question.svg_options and idx < len(question.svg_options):
                opt_svg = question.svg_options[idx]
            elif opt.svg_code:
                opt_svg = opt.svg_code

            opt_img_url = opt.image_url or (
                opt.diagram_asset.file_path if opt.diagram_asset else None
            )
            if not opt_img_url:
                for asset in question.diagram_assets:
                    if asset.target_role == f"option_{opt.option_id}" and asset.file_path:
                        opt_img_url = asset.file_path
                        break

            if opt.is_correct:
                correct_count += 1

            formatted_options.append(
                {
                    "_id": f"{question.question_id}_OPT_{opt.option_id}",
                    ad.option_id_field: opt.option_id,
                    ad.option_text_en_field: opt.text_en,
                    ad.option_text_hi_field: None if is_en_only else opt.text_hi,
                    ad.option_image_url_field: opt_img_url,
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
        q_type = "multiple" if correct_count > 1 else "single"

        payload: Dict[str, Any] = {
            "_id": question.question_id,
            ad.question_id_field: question.question_id,
            "order": question.question_number,
            ad.question_number_field: question.question_number,
            ad.original_number_field: (
                question.original_question_number or question.question_number
            ),
            ad.original_label_field: question.original_number_label,
            "section": question.section_name,
            "sectionHi": sec_hi,
            ad.section_id_field: question.section_id,
            ad.section_name_field: question.section_name,
            "type": q_type,
            "languageMode": question.language_mode.value,
            ad.text_en_field: question.text_en,
            ad.text_hi_field: None if is_en_only else question.text_hi,
            "imageUrl": question_image_url,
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
            ad.explanation_image_url_field: None,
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
        Build the complete root-level U7 Academy CBT payload matching `FullTest.js`.
        Guarantees:
        - `sections[]` contains ONLY section metadata (`name`, `nameHi`, `order`, `durationMinutes`, `totalQuestions`) with NO nested `questions` key.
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
                    "Authoritative U7 FullTest.js + Flutter FormattedText (**bold**, __underline__, ~~strike~~) Schema Adapter v2.1."
                ),
            },
            ad.root_sections_key: formatted_sections,
            ad.root_questions_key: formatted_questions,
        }
