# Changelog — U7 Academy SSC CGL PDF-to-CBT Automation Pipeline

All notable changes to this codebase are documented in this file.

## [1.0.0] - 2026-11-27

### Added
- **Core Pipeline Architecture (`pipeline.py`, `config.py`)**:
  - CPU-friendly, memory-guarded (`7.8 GB RAM` / `4 CPU cores` budget) page-by-page execution engine with deterministic SHA-256 checkpointing and safe resume.
- **Universal PDF Extraction Engine (`core/`)**:
  - `pdf_classifier.py`: Classifies pages and documents into `TEXT_BASED`, `SCANNED`, `IMAGE_ONLY`, or `HYBRID` by inspecting text streams, font spans, vector drawing counts, and image coverage ratios.
  - `pdf_loader.py`: Resource-safe context manager wrapping PyMuPDF (`fitz`), `pdfplumber`, `pypdf`, and `pypdfium2` with per-page garbage collection and SHA-256 file hashing.
  - `text_extractor.py`: Extracts text spans with bounding boxes, font flags, superscript/subscript offsets, and bilingual Hindi/English preservation.
  - `ocr_engine.py`: Modular OCR adapter with automatic runtime capability detection for RapidOCR (`rapidocr_onnxruntime`), Tesseract (`pytesseract`), or graceful fallback when no OCR engine is installed.
  - `layout_analyzer.py`: Reconstructs reading order, multi-column shifts, section headers, and question/option/passage bounding territories.
  - `math_extractor.py`: Converts detached KaTeX/vector math glyphs, superscripts, fractions, radicals, and Greek/geometry symbols into strict Unicode (zero LaTeX markup), flagging ambiguous regions for review or selective AI inspection.
  - `diagram_extractor.py`: Extracts embedded raster images and renders vector drawing clusters (including matrix grids, Venn diagrams, figure series) with strict question-to-diagram coordinate linking.
  - `rich_text_detector.py`: Detects bold, underline, strike-through, and fill-in-the-blank spans and converts them into U7 Flutter-compatible markers (`bold`, `underline`, `/strike/`, `_____`) without HTML `<u>` tags.
  - `question_parser.py`, `option_parser.py`, `passage_parser.py`: Parses bilingual and English Comprehension questions, multi-line options (A/B/C/D or 1/2/3/4), and shared reading passages/tables.
  - `sanitizer_formatter.py`: Purges all LaTeX commands (`$`, `\frac`, `\sqrt`, `\times`), normalizes Unicode symbols (`√`, `÷`, `×`, `−`, `²`, `³`, `°`, `∠`, `≅`, `π`, `θ`), and enforces the English Comprehension (`Q76–Q100`) Hindi-null governance rule.
- **Selective Google Gemini API Layer (`ai/`)**:
  - `gemini_adapter.py`, `ai_manager.py`, `vision_processor.py`, `model_capability_detector.py`, and `prompt_templates/`: Configurable model ID via environment variables, rate-limit backoff, token usage tracking, offline/disabled AI mode, and strict rule that AI outputs require source verification before becoming `VERIFIED`.
- **Verification, Self-Correction & Zero-Tolerance Quality Gate (`core/`)**:
  - `source_verification_engine.py`: Compares extracted questions, options, passages, math, diagrams, formatting, and numbering against original PDF evidence and coordinates.
  - `self_correction_engine.py`: Bounded autonomous retry loop switching extraction strategies (e.g., `pymupdf_spans` -> `pdfplumber_layout` -> `crop_ocr` -> `gemini_vision_assist`) with full before/after audit records.
  - `answer_key_verifier.py`: Independent answer key parser and cross-verifier that rejects untraceable or AI-guessed answers.
  - `quality_gate.py`: 9-layer Zero-Tolerance Quality Control engine enforcing `READY` vs `BLOCKED` shift status.
- **U7 Academy CBT Formatter & Schema Validator (`formatters/`)**:
  - `u7_cbt_formatter.py` & `schema_validator.py`: Produces flat root-level `questions[]` and metadata-only `sections[]`, enforcing character limits (`20,000` question, `1,000` option, `5,000` explanation) and configurable field mapping for `FullTest.js`.
- **Error Learning Database & Reporting (`database/`, `reporting/`)**:
  - SQLite + JSON storage (`error_database.json`, `pdf_compatibility.json`, `correction_history.json`, `extraction_methods.json`) and side-by-side HTML, JSON, and CSV verification reports.
- **Comprehensive Test Suite (`tests/`)**:
  - Unit, integration, quality-gate, and regression tests covering the `01 October 2026 Tier-1 Shift 1` pilot findings (`76 VERIFIED`, `15 MISMATCH`, `9 NEEDS_REVIEW`).
