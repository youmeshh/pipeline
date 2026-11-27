# Troubleshooting & Operations Guide

## 1. Common Operational Scenarios on Windows 10

### Scenario A: `active_engine: "none"` in OCR Capabilities
- **Cause**: Neither `rapidocr-onnxruntime` nor `pytesseract` (with the `tesseract.exe` binary on `PATH`) is installed in the active Python virtual environment.
- **Impact**: Text-based PDFs process normally. Scanned or hybrid image regions that require OCR cannot be OCR'd locally and will be placed in `NEEDS_REVIEW` (or routed to selective Gemini Vision if `GEMINI_API_KEY` is configured).
- **Resolution**: Install the lightweight CPU ONNX OCR engine:
  ```powershell
  pip install rapidocr-onnxruntime>=1.3.16
  ```

### Scenario B: Shift Status Remains `BLOCKED` After Self-Correction
- **Cause**: Under the Zero-Tolerance Quality Policy, if even a single question has low OCR confidence (`< 0.82`), an unverified/missing answer key, or an unresolved visual diagram, Layer 9 blocks the shift from automatic publishing.
- **Resolution**:
  1. Open the generated side-by-side HTML report in `workspace/reports/<shift>_verification_report.html`.
  2. Filter or scroll to the questions listed in `unresolved_question_numbers` inside `<shift>_quality_audit.json`.
  3. Inspect the exact `blocking_errors` and `source_page` bounding-box coordinates.

### Scenario C: Memory Pressure on 7.8 GB RAM System
- **Cause**: Running multiple concurrent processes or setting `U7_RENDER_DPI` above 250 while other desktop applications are open.
- **Resolution**:
  - Keep `U7_MAX_WORKERS="2"` (or set `U7_MAX_WORKERS="1"` when running alongside heavy desktop apps).
  - Keep `U7_RENDER_DPI="200"` and `enable_gc_per_page=True`.

### Scenario D: Gemini API Rate Limit (`429 RESOURCE_EXHAUSTED`)
- **Cause**: Free or standard tier Google AI Studio API keys have strict Requests-Per-Minute (RPM) quotas.
- **Resolution**:
  - `GeminiAdapter` automatically throttles requests to `U7_AI_RATE_LIMIT_RPM` (default `15`) and retries with exponential backoff.
  - Lower `U7_AI_RATE_LIMIT_RPM="10"` in `.env` if rate-limit warnings appear in the logs, or run with `--disable-ai` for 100% deterministic local extraction.
