# U7 Academy — Universal SSC CGL PDF-to-CBT Automation Pipeline (v2.0.0 AI-First Hybrid)

Production-grade Python 3.10+ engineering codebase designed to convert the **796 SSC CGL Previous Year Question (PYQ) PDF collection (~3.28 GB, 2019–2026)** into the authoritative **U7 Academy CBT format** under a strict **Zero-Tolerance Quality Control Policy**.

- **GitHub Repository Reference**: `https://github.com/youmeshh/pipeline`
- **Final Local Windows 10 Integration Destination**: `D:\SSC_PYQ_PDFs\pyq_pipeline\`
- **Original PDF Corpus (DO NOT PROCESS DURING DEVELOPMENT)**: `D:\SSC_PYQ_PDFs\SSC_CGL\`

---

## 1. AI-First Hybrid Extraction Architecture & Guiding Laws

The pipeline combines four coordinated layers orchestrated by `core/hybrid_router.py`:
1. **Gemini AI Vision (Primary Intelligent Extraction Layer)**: Primary visual reader for scanned questions, degraded Hindi/Devanagari regions, detached KaTeX formulas, diagrams, and ambiguous multi-line boundaries (`ai/vision_processor.py`, `ai/ai_manager.py`).
2. **Native PDF Extraction Layer (High-Speed Structural Layer)**: Extracts embedded text streams, bounding-box geometry, font flags, and vector drawing paths (`core/pdf_loader.py`, `core/text_extractor.py`).
3. **Local OCR Layer (Supporting Extraction Layer)**: CPU-friendly modular OCR adapter (`RapidOCR` / `Tesseract`) providing supporting text and coordinate cross-checks (`core/ocr_engine.py`).
4. **12-Dimension Multi-Source Cross-Verification & 9-Layer Quality Gate**: Cross-verifies Native PDF, Local OCR, and Gemini Vision outputs along with numeric token preservation, variable option counts (`2..6`, `A..F`), passage parity, Unicode math, diagram correspondence, Flutter rich-text markers, original vs CBT numbering (`Q201–Q300`, `Q2101–Q2200`), and traceable answer keys (`core/source_verification_engine.py`, `core/quality_gate.py`).

### Non-Negotiable Quality Laws
- **No Similarity-Only or AI-Confidence Shortcuts**: Neither text similarity nor `ai_vision_confidence` alone can produce `VERIFIED`. Every structural, coordinate, numeric, option, math, formatting, diagram, and answer-key check must pass.
- **Dynamic Question & Section Counts**: Never assumes every PDF has 100 questions or 25 questions per section. Preserves both `originalQuestionNumber` / `originalNumberLabel` (e.g., `Q.201`, `Q.2101`) and normalized sequential CBT `questionNumber` (`1..N`).
- **Configurable Option & Answer Rules**: Supports `2..6` options (`A..F`) and configurable multi-correct answers (`U7_ALLOW_MULTIPLE_CORRECT`). Never invents missing answers; untraceable or `AI_SUGGESTED_UNVERIFIED` answers are routed to `NEEDS_REVIEW`.
- **Zero LaTeX & Zero HTML Underline Tags**: Mathematical notation uses clean Unicode symbols (`√`, `÷`, `×`, `+`, `−`, `=`, `²`, `³`, `⁴`, `°`, `∠`, `≅`, `π`, `θ`, `α`, `β`, `%`). Rich formatting uses configurable Flutter markers (`[bold:...]`, `[underline:...]`, `/strike/` or `**...**`, `__...__`) with zero HTML `<u>` tags.
- **English Comprehension Hindi-Null Governance**: Any question in `SEC_4_ENGLISH` / `ENGLISH_ONLY` must strictly have `textHi: null` and all options `textHi: null` regardless of question number.

---

## 2. Target Hardware & Environment Specification

- **OS**: Windows 10 64-bit
- **Python**: Python 3.10.11 (64-bit)
- **CPU**: 4 CPU cores (`U7_MAX_WORKERS=2` default)
- **RAM**: ~7.8 GB total (`U7_MAX_MEMORY_MB=5500` budget with per-page `gc.collect()`)
- **GPU**: None (100% CPU-based execution; no PyTorch/CUDA dependencies)
- **Local Pipeline Destination**: `D:\SSC_PYQ_PDFs\pyq_pipeline\`

---

## 3. Exact Setup, Installation & Execution Instructions (For Antigravity on Windows 10)

### Step 1: Extract or Clone into `D:\SSC_PYQ_PDFs\pyq_pipeline\`
```powershell
cd D:\SSC_PYQ_PDFs\pyq_pipeline\u7_ssc_pipeline
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

### Step 2: Install Core Dependencies
```powershell
pip install -r requirements.txt
pip install rapidocr-onnxruntime>=1.3.16
```

### Step 3: Configure Environment Variables
```powershell
Copy-Item .env.example .env
```

### Step 4: Run Pre-Flight Environment Diagnostic
```powershell
python pipeline.py --check-env
python scripts/verify_environment.py
```

### Step 5: Run the Automated Test Suite (21 Tests)
```powershell
pytest -v
# Or via Python's built-in unittest runner:
python -m unittest discover -s tests -p "test_*.py" -v
```

### Step 6: Convert & Verify a Single Pilot Shift
```powershell
python pipeline.py --pdf "D:\SSC_PYQ_PDFs\SSC_CGL\SSC_CGL_01_Oct_2026_Tier1_Shift1.pdf"
```
