# Google Gemini API Integration Guide (`ai/`)

## 1. Critical Distinction: Google AI Studio UI vs. Standalone Python API

The model selected inside the interactive Google AI Studio workspace (for example, internal preview codenames such as *Gemini 4 Hydrogen, Neon, Carbon, or Argon*) is **not** automatically exposed as a public endpoint for standalone Python scripts running on a local Windows PC.

When Antigravity runs `u7_ssc_pipeline` on the user's Windows 10 computer:
1. It uses the official **`google-genai` Python SDK** (`from google import genai`).
2. It authenticates via the `GEMINI_API_KEY` environment variable stored in `.env`.
3. It calls a public, supported Gemini API model configured via `U7_GEMINI_MODEL` (default: `gemini-2.5-flash`, or `gemini-2.5-pro`).
4. `ModelCapabilityDetector` (`ai/model_capability_detector.py`) automatically checks if an internal codename (`hydrogen`, `neon`, `carbon`, `argon`) was accidentally set in `U7_GEMINI_MODEL` and emits a clear configuration warning.

---

## 2. Selective AI Usage Policy

To respect API rate limits, control costs, and maintain deterministic reliability:
- **Ordinary extraction and validation are 100% local Python.**
- The pipeline **never** sends every page to Gemini.
- `AIManager` (`ai/ai_manager.py`) invokes Gemini selectively **only** when deterministic extraction fails verification on one of the 8 approved tasks:
  1. Difficult OCR verification (`DIFFICULT_OCR_VERIFICATION`)
  2. Detached mathematical expression interpretation (`MATH_EXPRESSION_INTERPRETATION`)
  3. Complex PDF layouts (`COMPLEX_PDF_LAYOUT`)
  4. Diagram interpretation (`DIAGRAM_INTERPRETATION`)
  5. Ambiguous multi-line question/option boundaries (`AMBIGUOUS_QUESTION_BOUNDARIES`)
  6. Comparing extracted text with original cropped page regions (`SOURCE_REGION_COMPARISON`)
  7. Diagnosing extraction failures (`EXTRACTION_FAILURE_DIAGNOSIS`)
  8. Suggesting correction methods (`CORRECTION_METHOD_SUGGESTION`)

---

## 3. Mandatory Verification Gate on AI Output

1. Every `GeminiResponse` carries `requires_source_verification = True`.
2. In `SelfCorrectionEngine.attempt_self_correction()`, any candidate repaired with selective AI assistance is immediately passed through `SourceVerificationEngine.verify_question()`.
3. **AI is strictly prohibited from generating or guessing missing answer keys.** `AIManager.should_invoke_ai()` returns `False` for `ErrorCategory.MISSING_ANSWER_KEY`, and `AnswerKeyVerifier` rejects `AnswerSourceType.AI_SUGGESTED_UNVERIFIED`.
4. **Offline / Disabled Mode**: If `U7_ENABLE_AI="false"` or `GEMINI_API_KEY` is omitted, the pipeline runs in 100% deterministic local mode and places unresolved ambiguous items in `NEEDS_REVIEW`.
