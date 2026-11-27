# Zero-Tolerance Quality Control Policy (`core/quality_gate.py`)

## 1. Policy Mandate

In competitive SSC CGL examination preparation, a single corrupted mathematical symbol, truncated option, wrong diagram crop, or inaccurate answer key directly harms students. Therefore, `u7_ssc_pipeline` enforces a **Zero-Tolerance Quality Control Policy**:

- **100% Source Coverage Requirement**: Every expected question in a shift must be accounted for.
- **100% Traceability Requirement**: Every question must record `source_filename`, `source_sha256`, `source_page`, `question_bbox`, `extraction_method`, and `answer_evidence`.
- **100% Mandatory Validation Requirement**: Every question must pass all applicable verification checks.
- **Zero Unresolved Errors for `READY`**: If even 1 question out of 100 has status `MISMATCH`, `NEEDS_REVIEW`, `MISSING`, `DUPLICATE`, or `FAILED`, the entire shift is marked **`BLOCKED`**.

---

## 2. The 9 Independent Validation Layers

| Layer | Name | Responsibility | Blocking Condition |
| :---: | :--- | :--- | :--- |
| **Layer 1** | **Extraction Completeness** | Verifies total extracted question count matches expected count and checks sequence `1..N` for gaps. | Any missing question number -> `MISSING` (`BLOCKED`). |
| **Layer 2** | **Text & Option Verification** | Compares raw vs. extracted stem, validates 4 distinct non-empty options (`A, B, C, D`), and enforces Section 4 `textHi: null`. | Empty stem/option, duplicate option text, or non-null Hindi in English section -> `MISMATCH` (`BLOCKED`). |
| **Layer 3** | **Mathematical Verification** | Checks for residual LaTeX markup (`$`, `\frac`, `\sqrt`, `\times`) and unmapped Private Use Area (PUA) glyphs (`\uE000-\uF8FF`). | Any LaTeX token or PUA glyph -> `MISMATCH` (`BLOCKED`). |
| **Layer 4** | **Diagram Verification** | Ensures questions flagged `is_visual=True` have linked `diagram_assets` or valid `svg_question`. | Missing visual asset on a visual question -> `NEEDS_REVIEW` (`BLOCKED`). |
| **Layer 5** | **Rich-Text Verification** | Ensures bold, underline, strike-through, and blanks use U7 Flutter markers with zero HTML `<u>`, `<b>`, `<s>` tags. | Any raw HTML formatting tag -> `MISMATCH` (`BLOCKED`). |
| **Layer 6** | **Answer-Key Verification** | Verifies traceable `AnswerEvidence` (`OFFICIAL_PDF_HIGHLIGHT`, `OFFICIAL_ANSWER_KEY_TABLE`, `OFFICIAL_CHALLENGE_SHEET`) and checks for conflicts. | Missing answer, conflicting keys, or `AI_SUGGESTED_UNVERIFIED` -> `NEEDS_REVIEW` (`BLOCKED`). |
| **Layer 7** | **Schema Verification** | Enforces root `questions[]`, metadata-only `sections[]`, and character limits (`20,000` question, `1,000` option, `5,000` explanation). | Any schema violation -> `FAILED` (`BLOCKED`). |
| **Layer 8** | **Duplicate & Sequence Verification** | Detects duplicate question numbers or duplicate normalized stem texts within a shift. | Any duplicate question -> `DUPLICATE` (`BLOCKED`). |
| **Layer 9** | **Final Publishing Gate** | Aggregates Layers 1–8 and per-question verification statuses. | Passes (`READY`) **only** if Layers 1–8 pass and 100% of questions are `VERIFIED`. |
