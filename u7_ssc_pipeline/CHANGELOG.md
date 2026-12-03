# Changelog — U7 Academy SSC CGL PDF-to-CBT Automation Pipeline

All notable changes to this codebase are documented in this file.

## [2.0.0] - 2026-11-27

### Fixed & Upgraded (Complete Audit & Defect Resolution A–I)
- **Defect A — Dashboard Simulation Eliminated (`server.ts`, `src/App.tsx`, `pipeline.py`)**:
  - Replaced hardcoded client-side status arrays with a real Express + Python backend bridge (`server.ts`) executing `python3 u7_ssc_pipeline/pipeline.py` via `/api/pipeline/*`.
- **Defect B — Multi-Source Cross-Verification (`core/source_verification_engine.py`)**:
  - Upgraded from basic `SequenceMatcher` similarity to a 12-dimension cross-verification engine validating coordinate bounding boxes, numeric token preservation, Native PDF vs Local OCR vs Gemini Vision consensus, option count/order/completeness, passage completeness, math symbols, visual diagram parity, rich formatting markers, original vs CBT numbering, and traceable answer keys.
- **Defect C — Dynamic Question Count & Original Numbering (`core/layout_analyzer.py`, `core/quality_gate.py`, `core/sanitizer_formatter.py`, `formatters/u7_cbt_formatter.py`)**:
  - Removed fixed 100-question and 25-question-per-section assumptions. Added support for non-1-indexed original PDF numbering (`Q201–Q300`, `Q2101–Q2200`) with sequence gap detection and distinct `originalQuestionNumber` / `questionNumber` fields.
- **Defect D — Configurable Option Counts & Multi-Correct Answers (`core/option_parser.py`, `core/answer_key_verifier.py`, `formatters/schema_validator.py`, `src/utils/pipelineRules.ts`)**:
  - Removed hardcoded 4-option (`A..D`) and 1-correct-option assumptions. Added configurable option count bounds (`2..6`, `A..F`) and `allow_multiple_correct_answers`.
- **Defect E — Gemini Integration Caching, Cost Tracking & Fallback (`ai/gemini_adapter.py`, `ai/model_capability_detector.py`, `ai/vision_processor.py`, `ai/ai_manager.py`)**:
  - Added SHA-256 request/response caching, USD cost estimation, automatic `fallback_model_id` retry, and primary multimodal crop extraction (`extract_question_primary_vision`).
- **Defect F — Genuine Re-Extraction in Self-Correction (`core/self_correction_engine.py`)**:
  - Upgraded retries to genuinely re-parse `raw_source_lines` with `OptionParser.split_question_and_options`, recover collapsed inline options, re-extract detached KaTeX math, or invoke Gemini Vision recovery.
- **Defect G — Tamper-Proof 9-Layer Quality Gate (`core/quality_gate.py`)**:
  - Added dynamic expected question count inference (`infer_expected_question_sequence`) and mandatory fresh re-verification of every question so altered status labels or AI confidence scores cannot bypass the gate.
- **Defect H — Configurable Flutter Styles & Pending Schema Flag (`core/rich_text_detector.py`, `formatters/u7_cbt_formatter.py`)**:
  - Added support for both `BRACKET_TAG` (`[bold:...]`, `[underline:...]`) and `SYMBOL_DELIMITED` (`**...**`, `__...__`) Flutter markers without HTML `<u>` tags, and explicit `backendSchemaIntegrationStatus: "PENDING_LOCAL_INTEGRATION"`.
- **AI-First Hybrid Extraction Router (`core/hybrid_router.py`)**:
  - Created `HybridExtractionRouter` classifying and routing questions across `EASY_DIGITAL_QUESTION`, `SCANNED_BILINGUAL_QUESTION`, `MATHEMATICAL_QUESTION`, `DIAGRAM_BASED_QUESTION`, and `AMBIGUOUS_BOUNDARY_QUESTION`.

## [1.0.0] - 2026-11-27

### Added
- Initial modular Python 3.10+ PDF-to-CBT automation pipeline (`core/`, `ai/`, `models/`, `formatters/`, `database/`, `reporting/`, `scripts/`, `tests/`, `docs/`).
