"""
Prompt Templates for Selective Gemini AI Operations (`ai/prompt_templates/__init__.py`)
Strictly constrains Gemini to transcribe visible source evidence in clean Unicode
without inventing questions, guessing answers, or emitting LaTeX markup.
"""

from __future__ import annotations

SYSTEM_INSTRUCTION_ARCHIVIST = (
    "You are a deterministic SSC CGL PDF source verification assistant. "
    "Transcribe ONLY what is visibly present in the provided PDF crop or text snippet. "
    "Never guess missing answers, never translate text yourself, and never output LaTeX "
    "commands ($, \\frac, \\sqrt, \\times). Use clean Unicode symbols only (√, ÷, ×, +, −, =, ², ³, ⁴, °, ∠, ≅, π, θ, α, β, %)."
)

PROMPT_OCR_VERIFICATION = """Verify and transcribe the exact bilingual text from this cropped SSC CGL question region.
Rules:
1. Preserve exact wording in English and Hindi as printed.
2. Do not translate or paraphrase.
3. Convert any mathematical symbols strictly to Unicode (√, ÷, ×, −, ², ³, °, ∠, π, θ).
4. Return JSON with keys: "text_en", "text_hi", "options" (array of 4 objects with "id", "text_en", "text_hi").
Raw deterministic draft for comparison:
{raw_draft}
"""

PROMPT_MATH_INTERPRETATION = """Reconstruct the detached KaTeX/vector mathematical expression from the following PDF span dump and region image.
Rules:
1. Do NOT use LaTeX ($ or \\frac or \\sqrt).
2. Do NOT simplify or evaluate the expression.
3. Use exact Unicode symbols: √, ÷, ×, +, −, =, ², ³, ⁴, °, ∠, ≅, π, θ, α, β, %.
Raw span sequence:
{raw_spans}
"""

PROMPT_AMBIGUOUS_BOUNDARY = """Analyze this multi-line SSC CGL question and option block where deterministic option boundary parsing detected ambiguity.
Separate the question stem from the 4 options (A, B, C, D) without altering a single character of the source text.
Input block:
{raw_block}
"""

__all__ = [
    "PROMPT_AMBIGUOUS_BOUNDARY",
    "PROMPT_MATH_INTERPRETATION",
    "PROMPT_OCR_VERIFICATION",
    "SYSTEM_INSTRUCTION_ARCHIVIST",
]
