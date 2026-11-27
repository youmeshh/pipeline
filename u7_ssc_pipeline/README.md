# U7 Academy — Universal SSC CGL PDF-to-CBT Automation Pipeline

Production-grade Python 3.10+ engineering codebase designed to convert the **796 SSC CGL Previous Year Question (PYQ) PDF collection (~3.28 GB)** into the authoritative **U7 Academy CBT format** under a strict **Zero-Tolerance Quality Control Policy**.

---

## 1. Guiding Principles & Non-Negotiable Laws

1. **NO SYNTHETIC QUESTIONS**: Every output question is extracted directly from a verifiable source PDF and carries full SHA-256 and bounding-box traceability.
2. **NO SILENT OMISSIONS**: Every shift is evaluated for 100% source coverage. Any missing question blocks the entire shift (`BLOCKED`).
3. **NO UNVERIFIED ANSWERS**: AI-suggested answers (`AI_SUGGESTED_UNVERIFIED`) are strictly rejected by `core/answer_key_verifier.py`. Only answers backed by official PDF highlights, official answer tables, or challenge sheets pass Layer 6.
4. **NO INCORRECT DIAGRAMS**: Embedded raster images and clustered vector diagrams (including Reasoning matrix grids) are preserved with 6.0 pt safety padding on option crops (`core/diagram_extractor.py`).
5. **NO UNVERIFIED FORMATTING / ZERO LATEX**: Mathematical notation uses clean Unicode symbols (`√`, `÷`, `×`, `+`, `−`, `=`, `²`, `³`, `⁴`, `°`, `∠`, `≅`, `π`, `θ`, `α`, `β`, `%`). LaTeX tags (`$`, `\frac`, `\sqrt`, `\times`) and HTML underline tags (`<u>`) are strictly forbidden.
6. **SECTION-SPECIFIC LANGUAGE GOVERNANCE**:
   - Sections 1, 2, 3 (Reasoning, General Awareness, Quantitative Aptitude): Bilingual (`text` and `textHi`). Never silently copies English prose into Hindi fields.
   - Section 4 (English Comprehension, Q76–Q100): Strictly English-only (`textHi: null` on question, passage, and all options).
7. **9-LAYER ZERO-TOLERANCE QUALITY GATE**: A shift reaches `READY` if and only if 100% of questions reach `VERIFIED` and all 9 independent validation layers pass with zero unresolved errors.

---

## 2. Target Hardware & Environment Specification

This codebase is engineered and tuned for the audited Windows 10 target machine:
- **OS**: Windows 10 64-bit
- **Python**: Python 3.10.11 (64-bit)
- **CPU**: 4 CPU cores (`U7_MAX_WORKERS=2` default to reserve headroom)
- **RAM**: ~7.8 GB total (`U7_MAX_MEMORY_MB=5500` budget with per-page `gc.collect()`)
- **GPU**: None (100% CPU-based execution; no PyTorch/CUDA dependencies)
- **Storage**: ~35.7 GB free on `D:` drive (`D:\SSC_PYQ_PDFs\SSC_CGL\`)

---

## 3. Complete Directory Architecture

```text
u7_ssc_pipeline/
├── pipeline.py                         # Master CLI & programmatic orchestrator
├── config.py                           # Environment-driven configuration & hardware caps
├── requirements.txt                    # CPU-only Python 3.10 dependency manifest
├── pyproject.toml                      # Build & pytest configuration
├── CHANGELOG.md                        # Release history
├── .env.example                        # Safe environment variable template
├── .gitignore                          # Excludes .env, PDFs, SQLite DBs, and temp files
├── core/
│   ├── pdf_classifier.py               # TEXT_BASED, SCANNED, IMAGE_ONLY, HYBRID classifier
│   ├── pdf_loader.py                   # Memory-guarded PyMuPDF/pdfplumber/pypdf/pypdfium2 loader
│   ├── text_extractor.py               # Span baseline ordering, bilingual splitter, IoU deduplicator
│   ├── ocr_engine.py                   # Modular OCR adapter (RapidOCR / Tesseract / capability probe)
│   ├── layout_analyzer.py              # Section header, passage, and question territory segmenter
│   ├── math_extractor.py               # Detached KaTeX reconstructor & strict Unicode math normalizer
│   ├── diagram_extractor.py            # Matrix vector clustering & 6pt padded option crops
│   ├── rich_text_detector.py           # Vector underline intersection & Flutter formatting markers
│   ├── question_parser.py              # End-to-end question block parser
│   ├── option_parser.py                # Stateful multi-line option & official highlight parser
│   ├── passage_parser.py               # Reading Comprehension & Cloze passage linker
│   ├── sanitizer_formatter.py          # Zero-LaTeX, Zero-HTML, and Q76-Q100 Hindi-null enforcer
│   ├── source_verification_engine.py   # Side-by-side source evidence comparator
│   ├── self_correction_engine.py       # Bounded autonomous retry & strategy switcher
│   ├── answer_key_verifier.py          # Traceable answer key & conflict verifier
│   ├── quality_gate.py                 # 9-Layer Zero-Tolerance Quality Gate (READY vs BLOCKED)
│   └── report_generator.py             # Coordinates HTML, JSON, and CSV verification reports
├── ai/
│   ├── ai_manager.py                   # Selective AI gatekeeper (8 approved tasks only)
│   ├── gemini_adapter.py               # Official google-genai SDK adapter with RPM & retry logic
│   ├── vision_processor.py             # Cropped region OCR & math recovery processor
│   ├── model_capability_detector.py    # SDK & public model ID capability verifier
│   └── prompt_templates/               # Deterministic zero-LaTeX archivist prompts
├── models/
│   ├── source_document.py              # PDFCategory, PageClassification, SourceDocumentMetadata
│   ├── extracted_question.py           # ExtractedQuestion, ExtractedOption, DiagramAsset, AnswerEvidence
│   ├── verification_result.py          # VerificationStatus, FieldComparison, LayerValidationResult
│   ├── correction_record.py            # ErrorCategory, CorrectionAttempt, CorrectionRecord
│   └── pipeline_status.py              # CheckpointState, ShiftPublishStatus, ShiftQualityReport
├── formatters/
│   ├── u7_cbt_formatter.py             # Configurable FullTest.js CBT formatter (root questions[])
│   └── schema_validator.py             # Character limit, structure, and language rule validator
├── database/
│   ├── local_database.py               # SQLite checkpointing + error learning store
│   ├── error_database.json             # Seeded from 01 Oct 2026 Tier-1 Shift 1 pilot audit
│   ├── pdf_compatibility.json          # SSC PDF producer layout profiles
│   ├── correction_history.json         # Historical self-correction evidence records
│   └── extraction_methods.json         # Extraction strategy priority registry
├── reporting/
│   ├── html_report.py                  # Side-by-side Source vs CBT HTML verification report
│   ├── json_report.py                  # Full machine-readable quality audit JSON
│   └── csv_report.py                   # Tabular question verification summary CSV
├── scripts/
│   ├── verify_environment.py           # Pre-flight Windows 10 capability checker for Antigravity
│   ├── run_batch.py                    # Resumable batch runner for D:\SSC_PYQ_PDFs\SSC_CGL\
│   └── export_portable_zip.py          # Portable ZIP archive creator
├── tests/
│   ├── unit/                           # Unit tests for extractors, math, rich text, and AI layer
│   ├── integration/                    # End-to-end pipeline, SQLite checkpoint, and report tests
│   ├── regression/                     # 01 Oct 2026 Tier-1 Shift 1 pilot regression suite
│   └── quality/                        # 9-Layer Zero-Tolerance Gate & Schema Validator tests
└── docs/
    ├── ARCHITECTURE.md
    ├── EXTRACTION_METHODS.md
    ├── AI_INTEGRATION.md
    ├── QUALITY_POLICY.md
    ├── SCHEMA_INTEGRATION.md
    └── TROUBLESHOOTING.md
```

---

## 4. Exact Setup, Installation & Execution Instructions (For Antigravity on Windows 10)

### Step 1: Create and Activate Python 3.10.11 Virtual Environment
Open PowerShell on the target Windows 10 computer inside `u7_ssc_pipeline\`:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

### Step 2: Install Core Dependencies
```powershell
pip install -r requirements.txt
```
*(Optional)* If processing scanned PDFs locally with RapidOCR (CPU ONNXRuntime, no GPU required):
```powershell
pip install rapidocr-onnxruntime>=1.3.16
```

### Step 3: Configure Environment Variables
```powershell
Copy-Item .env.example .env
```
Edit `.env` to set:
- `GEMINI_API_KEY`: Your public Google Gemini API key (or set `U7_ENABLE_AI="false"` for 100% offline deterministic mode).
- `U7_SOURCE_PDF_DIR="D:\SSC_PYQ_PDFs\SSC_CGL"`
- `U7_WORKING_DIR="D:\U7_Pipeline_Workspace"`

### Step 4: Run Pre-Flight Environment Diagnostic
```powershell
python scripts/verify_environment.py
# Or via the main pipeline CLI:
python pipeline.py --check-env
```

### Step 5: Run Unit, Integration, Regression & Quality Gate Tests
```powershell
# Using pytest:
pytest -v

# Or using Python's built-in unittest runner (zero external test packages required):
python -m unittest discover -s tests -p "test_*.py" -v
```

### Step 6: Execute Single-Shift Conversion & Verification
```powershell
python pipeline.py --pdf "D:\SSC_PYQ_PDFs\SSC_CGL\SSC_CGL_01_Oct_2026_Tier1_Shift1.pdf" --expected-questions 100
```

### Step 7: Execute Controlled Resumable Batch Run
```powershell
python scripts/run_batch.py --source-dir "D:\SSC_PYQ_PDFs\SSC_CGL" --limit 5
```

---

## 5. Test Execution Audit & Pending Local Integration Boundaries

| Verification Category | Status in Development Container | Notes for Antigravity Handoff |
| :--- | :--- | :--- |
| **Python 3.10+ Syntax & Import Verification** | **EXECUTED & PASSED** (`python3 -m compileall u7_ssc_pipeline`) | All 35+ Python modules compile with zero syntax or import errors. |
| **Core Unit Tests (`tests/unit/`)** | **EXECUTED & PASSED** | Verified `PDFClassifier`, `MathExtractor` (Unicode + detached KaTeX), `RichTextDetector` (vector underlines + Flutter markers), and `AIManager` security masking. |
| **01 Oct 2026 Pilot Regression Tests (`tests/regression/`)** | **EXECUTED & PASSED** | Verified multi-line option boundaries, 16+ vector path matrix clustering, 6pt padded option crops, and the `76 VERIFIED / 15 MISMATCH / 9 NEEDS_REVIEW` self-correction workflow. |
| **9-Layer Zero-Tolerance Gate Tests (`tests/quality/`)** | **EXECUTED & PASSED** | Verified `READY` vs `BLOCKED` enforcement, root `questions[]` schema check, Section 4 `textHi: null` rule, and rejection of AI-suggested answers. |
| **End-to-End Integration & SQLite Checkpoint Tests (`tests/integration/`)** | **EXECUTED & PASSED** | Verified full pipeline flow, SQLite checkpoint persistence, and HTML/JSON/CSV report writing. |
| **Local Windows `D:\SSC_PYQ_PDFs\SSC_CGL\` Execution** | **PENDING ANTIGRAVITY LOCAL RUN** | This environment does not have access to the user's Windows `D:` drive or the 796 PDF files. |
| **Live `FullTest.js` Backend & Flutter Schema Binding** | **PENDING ANTIGRAVITY INSPECTION** | `config.py` (`SchemaAdapterConfig`) and `formatters/u7_cbt_formatter.py` expose all field names as configurable attributes ready for Antigravity to verify against `FullTest.js`. |
| **Live External Gemini API Network Calls** | **TESTED VIA MOCK TRANSPORT / PENDING USER API KEY** | Live network calls require the user's `GEMINI_API_KEY` in `.env` on Windows. |
