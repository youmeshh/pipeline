"""
Prompt Templates for Selective & AI-First Hybrid Gemini Operations (`ai/prompt_templates/__init__.py`)
Strictly constrains Gemini to transcribe visible source evidence in clean Unicode
without inventing questions, guessing answers, or emitting LaTeX markup.
"""

from __future__ import annotations

SYSTEM_INSTRUCTION_ARCHIVIST = (
    "You are a deterministic SSC CGL PDF source extraction and verification engine. "
    "Transcribe ONLY what is visibly present in the provided PDF crop or text snippet. "
    "Never guess missing answers, never translate text yourself, and never output LaTeX "
    "commands ($, \\frac, \\sqrt, \\times). Use clean Unicode symbols only (√, ÷, ×, +, −, =, ², ³, ⁴, °, ∠, ≅, π, θ, α, β, %)."
)

PROMPT_OCR_VERIFICATION = """Verify and transcribe the exact bilingual text from this cropped SSC CGL question region.
Rules:
1. Preserve exact wording in English and Hindi as printed.
2. Do not translate or paraphrase.
3. Convert any mathematical symbols strictly to Unicode (√, ÷, ×, −, ², ³, °, ∠, π, θ).
4. Extract all options visibly present in sequential order (A, B, C, D, etc.).
5. Return JSON with keys: "text_en", "text_hi", "options" (array of objects with "id", "text_en", "text_hi").
Raw deterministic draft for comparison:
{raw_draft}
"""

PROMPT_VISION_PRIMARY_EXTRACTION = """Perform primary AI-First visual extraction on this SSC CGL question image crop (Page {page_number}).
Rules:
1. Extract the exact original question number label (e.g. "Q.1", "Q.205", "Q.2101").
2. Extract English question text ("text_en") and Hindi question text ("text_hi", or null if English Comprehension section).
3. Extract all visible options in exact order with their option IDs ("A", "B", "C", "D", etc.).
4. Use clean Unicode mathematical symbols only (√, ÷, ×, +, −, =, ², ³, ⁴, °, ∠, ≅, π, θ, α, β, %). Never output LaTeX.
5. Preserve bold, underline, and strikethrough markers using [bold:text], [underline:text], and /text/.
6. Never guess an answer key unless an official highlight badge is visibly printed on the crop.
Supporting text hint (if any):
{hint_text}
"""

PROMPT_MATH_INTERPRETATION = """Reconstruct ONLY the English question stem (with clean Unicode mathematical symbols) from the following PDF span dump and region image.
Rules:
1. Return strict JSON with key: "text_en" (ONLY the English question stem; omit question number, Hindi translation, options (A)-(D), and Correct Ans).
2. Do NOT use LaTeX ($ or \\frac or \\sqrt).
3. Do NOT simplify or evaluate the expression.
4. Use exact Unicode symbols: √, ÷, ×, +, −, =, ², ³, ⁴, °, ∠, ≅, π, θ, α, β, %.
Raw span sequence:
{raw_spans}
"""

PROMPT_DIAGRAM_VERIFICATION = """Inspect this cropped diagram/figure region for the following SSC CGL visual question:
Question stem: {question_text}
Rules:
1. Verify whether the question figure and option figures (if any) are complete, unclipped, and legible.
2. Return JSON with keys: "diagram_present" (bool), "is_complete" (bool), "detected_elements" (string summary), "option_figures_count" (int).
"""

PROMPT_AMBIGUOUS_BOUNDARY = """Analyze this multi-line SSC CGL question and option block where deterministic option boundary parsing detected ambiguity.
Separate the question stem from all options present (A, B, C, D, etc.) without altering a single character of the source text.
Return JSON with keys: "text_en", "text_hi", "options" (array of objects with "id", "text_en", "text_hi").
Input block:
{raw_block}
"""

__all__ = [
    "PROMPT_AMBIGUOUS_BOUNDARY",
    "PROMPT_DIAGRAM_VERIFICATION",
    "PROMPT_MATH_INTERPRETATION",
    "PROMPT_OCR_VERIFICATION",
    "PROMPT_VISION_PRIMARY_EXTRACTION",
    "SYSTEM_INSTRUCTION_ARCHIVIST",
]
