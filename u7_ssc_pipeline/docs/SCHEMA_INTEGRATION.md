# U7 Academy CBT Schema & Flutter Integration Guide

## 1. Known Authoritative Schema Constraints

Based on the U7 Academy architecture audit, `formatters/u7_cbt_formatter.py` and `formatters/schema_validator.py` enforce the following invariants:

1. **Flat Root-Level Questions Array**:
   - All questions are stored in the root `questions` array (`payload["questions"]`).
   - Sections are stored in the root `sections` array (`payload["sections"]`) and contain **metadata only** (`sectionId`, `sectionNumber`, `sectionName`, `languageMode`, `startQuestionNumber`, `endQuestionNumber`, `questionCount`).
   - **Never** create nested `sections[].questions`. `SchemaValidator` explicitly fails any payload containing `sections[i].questions`.
2. **Character Length Limits**:
   - Question text (`text`, `textHi`): maximum **20,000 characters**.
   - Option text (`options[i].text`, `options[i].textHi`): maximum **1,000 characters**.
   - Explanation (`explanation`, `explanationHi`): maximum **5,000 characters**.
3. **Unicode & Zero-LaTeX Rule**:
   - All math symbols are encoded in standard Unicode (`√`, `÷`, `×`, `+`, `−`, `=`, `²`, `³`, `⁴`, `°`, `∠`, `≅`, `π`, `θ`, `α`, `β`, `%`).
4. **Language Governance (`textHi: null` Rule)**:
   - Sections 1, 2, 3 (`BILINGUAL_EN_HI`): Both `text` and `textHi` are populated from authentic source text. English prose is never copied into `textHi`.
   - Section 4 (`ENGLISH_ONLY`, Q76–Q100 in standard 100-question Tier-1 papers): `textHi`, `passageTextHi`, `explanationHi`, and all `options[i].textHi` are strictly `null`.
5. **Dynamic Shift & Section Sizing**:
   - `U7CBTFormatter.derive_sections_metadata()` derives section boundaries and counts dynamically from the extracted questions rather than hardcoding 4 sections of 25 questions.
6. **Flutter Formatting Compatibility**:
   - Bold: `[bold:...]` (configurable via `flutter_bold_marker`)
   - Underline: `[underline:...]` (configurable via `flutter_underline_marker`)
   - Strike-through: `/strike/`
   - Never emits HTML `<u>...</u>` tags.

---

## 2. Configurable Schema Adapter (`SchemaAdapterConfig` in `config.py`)

Because the live `FullTest.js` backend model and Flutter frontend reside on the user's local system / repository, `config.py` defines `SchemaAdapterConfig` so Antigravity can map exact field keys in one place without modifying extraction or verification code:

```python
@dataclass
class SchemaAdapterConfig:
    root_questions_key: str = "questions"
    root_sections_key: str = "sections"
    root_metadata_key: str = "examMetadata"
    question_id_field: str = "questionId"
    question_number_field: str = "questionNumber"
    section_id_field: str = "sectionId"
    section_name_field: str = "sectionName"
    text_en_field: str = "text"
    text_hi_field: str = "textHi"
    passage_en_field: str = "passageText"
    passage_hi_field: str = "passageTextHi"
    options_field: str = "options"
    option_id_field: str = "optionId"
    option_text_en_field: str = "text"
    option_text_hi_field: str = "textHi"
    option_is_correct_field: str = "isCorrect"
    is_visual_field: str = "isVisual"
    svg_question_field: str = "svgQuestion"
    svg_options_field: str = "svgOptions"
    diagram_refs_field: str = "diagramReferences"
    explanation_en_field: str = "explanation"
    explanation_hi_field: str = "explanationHi"
    traceability_field: str = "sourceTrace"
    verification_status_field: str = "verificationStatus"
```

### Pending Antigravity Integration Step
Before running full production conversion on the 796 PDFs, Antigravity must inspect the local `FullTest.js` schema and Flutter parser, verify whether any field key or formatting token differs from the defaults above, and update `SchemaAdapterConfig` in `config.py` accordingly.
