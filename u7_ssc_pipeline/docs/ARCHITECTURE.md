# System Architecture — U7 Academy SSC CGL PDF-to-CBT Pipeline

## 1. Architectural Overview

The U7 Academy PDF-to-CBT Automation Pipeline is a modular, deterministic-first Python 3.10+ processing engine designed to run reliably on constrained CPU hardware (**Windows 10 64-bit, 4 CPU cores, ~7.8 GB RAM, no NVIDIA GPU**).

### End-to-End Data Flow

```text
[Input SSC CGL PDF File]
        │
        ▼
1. PDFLoader & SHA-256 Hasher (core/pdf_loader.py)
   • Validates %PDF- header, computes streaming SHA-256 hash
   • Opens pages one at a time with per-page garbage collection
        │
        ▼
2. PDFClassifier (core/pdf_classifier.py)
   • Inspects character count, image coverage, vector drawing density, KaTeX fonts, and Devanagari script
   • Classifies each page into TEXT_BASED, SCANNED, IMAGE_ONLY, or HYBRID
   • Consults LocalPipelineDatabase (database/local_database.json) for optimal initial method
        │
        ▼
3. Page-Level Extraction Layer
   ├── TextExtractor (core/text_extractor.py): Spans, bounding boxes, baseline grouping, bilingual split
   ├── ModularOCREngine (core/ocr_engine.py): Runtime probe for RapidOCR / Tesseract + IoU deduplication
   ├── MathExtractor (core/math_extractor.py): Detached KaTeX span offset reconstruction + Unicode math
   ├── DiagramExtractor (core/diagram_extractor.py): Embedded images, 16+ vector matrix clusters, 6pt padded crops
   └── RichTextDetector (core/rich_text_detector.py): Vector underline intersection + Flutter markers
        │
        ▼
4. Structural Segmentation & Parsing
   ├── LayoutAnalyzer (core/layout_analyzer.py): Section headers, shared passages, question blocks
   ├── PassageParser (core/passage_parser.py): Cloze & RC passage range binding
   ├── OptionParser (core/option_parser.py): Multi-line options (A-D / 1-4) & official response ticks
   ├── QuestionParser (core/question_parser.py): Assembles ExtractedQuestion objects
   └── SanitizerFormatter (core/sanitizer_formatter.py): Zero-LaTeX, Zero-HTML, Q76-Q100 textHi=null
        │
        ▼
5. Answer Key & Source Verification
   ├── AnswerKeyVerifier (core/answer_key_verifier.py): Validates traceable official answer evidence
   └── SourceVerificationEngine (core/source_verification_engine.py): Side-by-side field comparator
        │
        ▼
6. Autonomous Self-Correction Loop (core/self_correction_engine.py)
   • Bounded retry loop (max_correction_attempts=3)
   • Switches deterministic extraction methods or invokes selective AIManager (ai/ai_manager.py)
   • Re-verifies candidate against SourceVerificationEngine; records full before/after audit trail
        │
        ▼
7. U7 CBT Formatter & 9-Layer Zero-Tolerance Quality Gate
   ├── U7CBTFormatter (formatters/u7_cbt_formatter.py): Flat root questions[], metadata-only sections[]
   ├── SchemaValidator (formatters/schema_validator.py): Length caps, null rules, option uniqueness
   └── ZeroToleranceQualityGate (core/quality_gate.py): Evaluates Layers 1–9 -> READY or BLOCKED
        │
        ▼
8. Reporting & Persistence (reporting/, database/)
   • Side-by-side HTML Verification Report, JSON Quality Audit, CSV Summary, SQLite Checkpoint
```

---

## 2. Resource & Memory Governance (4 Cores / 7.8 GB RAM)

- **Page-by-Page Streaming**: `PDFLoader.iter_pages_pymupdf()` yields a single page at a time and calls `gc.collect()` every 5 pages so peak RSS memory stays well below the `5,500 MB` budget.
- **Controlled DPI Rendering**: Page and crop rendering defaults to `200 DPI` (`alpha=False`), reducing bitmap allocation by 55% compared to 300 DPI RGBA while preserving crisp OCR and math legibility.
- **Resumable SQLite Checkpoints**: `LocalPipelineDatabase.save_checkpoint()` commits progress after every page and completed PDF so interrupted batch jobs resume cleanly without repeating verified work.
