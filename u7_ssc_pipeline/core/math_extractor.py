"""
Mathematical Expression Extractor & Detached KaTeX Reconstructor (`core/math_extractor.py`)
Addresses the known 01 Oct 2026 Tier-1 Shift 1 regression issue:
"Detached KaTeX/vector mathematical expressions".

Rules enforced:
- Preserve fractions, square roots, powers, exponents, inequalities, equations, matrices,
  geometry symbols, Greek symbols, units, and variables.
- Convert strictly to clean standard Unicode symbols:
  √, ÷, ×, +, −, =, ², ³, ⁴, °, ∠, ≅, π, θ, α, β, %
- NEVER emit LaTeX markup ($, \\frac, \\sqrt, \\times, etc.).
- NEVER silently simplify mathematical expressions or replace uncertain expressions with guesses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

from models.extracted_question import RichTextSpan

SUPERSCRIPT_MAP = str.maketrans(
    {
        "0": "⁰",
        "1": "¹",
        "2": "²",
        "3": "³",
        "4": "⁴",
        "5": "⁵",
        "6": "⁶",
        "7": "⁷",
        "8": "⁸",
        "9": "⁹",
        "+": "⁺",
        "-": "⁻",
        "−": "⁻",
        "=": "⁼",
        "(": "⁽",
        ")": "⁾",
        "n": "ⁿ",
        "x": "ˣ",
        "y": "ʸ",
    }
)

SUBSCRIPT_MAP = str.maketrans(
    {
        "0": "₀",
        "1": "₁",
        "2": "₂",
        "3": "₃",
        "4": "₄",
        "5": "₅",
        "6": "₆",
        "7": "₇",
        "8": "₈",
        "9": "₉",
        "+": "₊",
        "-": "₋",
        "−": "₋",
        "=": "₌",
        "(": "₍",
        ")": "₎",
    }
)

# Private Use Area (PUA) or broken glyph codes commonly emitted by detached KaTeX/math fonts
PUA_CHAR_RE = re.compile(r"[\uE000-\uF8FF\uFFFD]")

# Explicit LaTeX pattern conversion into clean Unicode
LATEX_FRAC_RE = re.compile(r"\\frac\s*\{\s*([^{}]+?)\s*\}\s*\{\s*([^{}]+?)\s*\}")
LATEX_SQRT_N_RE = re.compile(r"\\sqrt\s*\[\s*([^\[\]]+?)\s*\]\s*\{\s*([^{}]+?)\s*\}")
LATEX_SQRT_RE = re.compile(r"\\sqrt\s*\{\s*([^{}]+?)\s*\}")
LATEX_SUP_BRACE_RE = re.compile(r"\^\s*\{\s*([0-9+\-nxy]+)\s*\}")
LATEX_SUP_SINGLE_RE = re.compile(r"\^\s*([0-9])(?![0-9])")
LATEX_SUB_BRACE_RE = re.compile(r"_\s*\{\s*([0-9+\-]+)\s*\}")
LATEX_SUB_SINGLE_RE = re.compile(r"_\s*([0-9])(?![0-9])")

LATEX_SYMBOL_REPLACEMENTS: List[Tuple[str, str]] = [
    (r"^\circ", "°"),
    (r"\circ", "°"),
    (r"\times", "×"),
    (r"\div", "÷"),
    (r"\pm", "±"),
    (r"\mp", "∓"),
    (r"\cdot", "·"),
    (r"\leq", "≤"),
    (r"\le", "≤"),
    (r"\geq", "≥"),
    (r"\ge", "≥"),
    (r"\neq", "≠"),
    (r"\ne", "≠"),
    (r"\approx", "≈"),
    (r"\cong", "≅"),
    (r"\sim", "∼"),
    (r"\propto", "∝"),
    (r"\infty", "∞"),
    (r"\angle ", "∠"),
    (r"\angle", "∠"),
    (r"\triangle ", "Δ"),
    (r"\triangle", "Δ"),
    (r"\Delta", "Δ"),
    (r"\sin", "sin"),
    (r"\cos", "cos"),
    (r"\tan", "tan"),
    (r"\cot", "cot"),
    (r"\sec", "sec"),
    (r"\cosec", "cosec"),
    (r"\csc", "csc"),
    (r"\log", "log"),
    (r"\pi", "π"),
    (r"\theta", "θ"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\lambda", "λ"),
    (r"\mu", "μ"),
    (r"\sigma", "σ"),
    (r"\omega", "ω"),
    (r"\phi", "φ"),
    (r"\perp", "⊥"),
    (r"\parallel", "∥"),
    (r"\rightarrow", "→"),
    (r"\Rightarrow", "⇒"),
    (r"\left(", "("),
    (r"\right)", ")"),
    (r"\left[", "["),
    (r"\right]", "]"),
]

MATH_DETECTION_RE = re.compile(
    r"[√÷×−²³⁴⁵⁶⁷⁸⁹⁰¹±≤≥≠≈≅∠Δπθαβ]|"
    r"\b(?:sin|cos|tan|cot|sec|cosec|csc|log)\b|"
    r"\b[xyzab]\s*[=+\-−×÷]\s*[0-9xyzab]",
    re.IGNORECASE,
)

# Detects missing detached KaTeX expression holes (e.g. "loss of \n .", "value of \n is:", "Simplify:\n .")
EMPTY_MATH_HOLE_RE = re.compile(
    r"(?:\b(?:loss|gain|profit|value|equal|ratio|rate|simplify|evaluate|find|if)\s*(?:of|to|:)?\s*\n\s*(?:is\b|are\b|[\.\?:,]))|"
    r"(?:\b(?:of|by|at|is)\s{2,}[\.\?\:])",
    re.IGNORECASE,
)


@dataclass
class MathExtractionResult:
    """Output of mathematical normalization and detached-KaTeX reconstruction."""

    normalized_text: str
    has_math: bool
    had_detached_katex: bool
    has_unresolved_glyphs: bool
    raw_math_fragments: List[str] = field(default_factory=list)
    normalized_math_fragments: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class MathExtractor:
    """
    Reconstructs detached KaTeX/vector math spans (vertical fractions, superscript offsets,
    radical bars) and normalizes mathematical expressions into strict Unicode without
    ever simplifying or altering mathematical semantics.
    """

    @staticmethod
    def has_empty_math_hole(text: str) -> bool:
        """
        Return True if `text` exhibits an empty detached-KaTeX math hole such as
        `"loss of \\n ."`, `"value of \\n is:"`, or `"Simplify:\\n ."`.
        """
        if not text:
            return False
        return bool(EMPTY_MATH_HOLE_RE.search(text))

    @staticmethod
    def filter_katex_spans_for_question_band(
        spans: List[RichTextSpan],
        q_y0: float,
        next_q_y0: Optional[float] = None,
        numerator_top_offset: float = 8.5,
    ) -> List[RichTextSpan]:
        """
        Group KaTeX / math spans belonging to a question vertical band using:
        `q_y0 - 8.5 <= y < next_q_y0 - 8.5`
        so fraction numerators sitting ~6-8pt above anchor `y0` are captured and never
        bleed across adjacent questions.
        """
        lower_bound = q_y0 - numerator_top_offset
        upper_bound = (
            (next_q_y0 - numerator_top_offset)
            if next_q_y0 is not None
            else float("inf")
        )
        return [
            sp
            for sp in spans
            if lower_bound <= sp.bbox.y0 < upper_bound
        ]

    def reconstruct_spans_with_math(
        self, spans: List[RichTextSpan]
    ) -> Tuple[str, bool]:
        """
        Reconstruct a line or block of `RichTextSpan` objects, converting spans marked
        as `is_superscript` or `is_subscript` (or vertically offset KaTeX exponents)
        into exact Unicode superscript/subscript characters.
        Returns `(reconstructed_text, had_detached_katex)`.
        """
        if not spans:
            return "", False

        had_detached_katex = False
        output_chunks: List[str] = []

        # Determine dominant baseline font size
        font_sizes = sorted(s.font_size for s in spans if s.text.strip())
        median_size = font_sizes[len(font_sizes) // 2] if font_sizes else 10.0

        prev_span: RichTextSpan | None = None
        for sp in spans:
            raw_t = sp.text
            if not raw_t:
                continue

            is_katex_font = any(
                kw in sp.font_name.lower()
                for kw in ("katex", "cmmi", "cmsy", "cmex", "math")
            )
            if is_katex_font:
                had_detached_katex = True

            # Detect spatial superscript / subscript relative to previous normal span
            is_spatial_super = False
            is_spatial_sub = False
            if (
                prev_span is not None
                and sp.font_size <= median_size * 0.82
                and abs(sp.bbox.x0 - prev_span.bbox.x1) <= 6.0
            ):
                prev_mid_y = (prev_span.bbox.y0 + prev_span.bbox.y1) / 2.0
                curr_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
                if (prev_mid_y - curr_mid_y) >= 1.8:
                    is_spatial_super = True
                    had_detached_katex = True
                elif (curr_mid_y - prev_mid_y) >= 1.8:
                    is_spatial_sub = True
                    had_detached_katex = True

            if sp.is_superscript or is_spatial_super:
                stripped = raw_t.strip()
                if stripped in ("o", "O", "0") and prev_span and prev_span.text.strip()[-1:].isdigit():
                    # Detached degree symbol rendered as superscript '0' or 'o'
                    output_chunks.append("°")
                else:
                    output_chunks.append(stripped.translate(SUPERSCRIPT_MAP))
            elif sp.is_subscript or is_spatial_sub:
                output_chunks.append(raw_t.strip().translate(SUBSCRIPT_MAP))
            else:
                if (
                    prev_span is not None
                    and (sp.bbox.x0 - prev_span.bbox.x1) > 2.0
                    and output_chunks
                    and not output_chunks[-1].endswith(" ")
                    and not raw_t.startswith(" ")
                ):
                    output_chunks.append(" ")
                output_chunks.append(raw_t)
                prev_span = sp

        return "".join(output_chunks), had_detached_katex

    def normalize_math_to_unicode(
        self, text: str, had_detached_katex: bool = False
    ) -> MathExtractionResult:
        """
        Convert any LaTeX math sequences or detached operator characters into strict
        Unicode notation while keeping all algebraic expressions un-simplified.
        """
        if not text:
            return MathExtractionResult(
                normalized_text="",
                has_math=False,
                had_detached_katex=had_detached_katex,
                has_unresolved_glyphs=False,
            )

        raw_fragments: List[str] = []
        norm_fragments: List[str] = []
        warnings: List[str] = []
        working = text

        # 1. Check for unmapped Private Use Area (PUA) or replacement glyphs or empty math holes
        has_unresolved = bool(PUA_CHAR_RE.search(working))
        if has_unresolved:
            warnings.append(
                "Unmapped Private Use Area (PUA) or broken glyph detected in mathematical text."
            )
        if self.has_empty_math_hole(working):
            had_detached_katex = True
            warnings.append(
                "Detected empty detached-KaTeX expression hole in question stem or option."
            )

        # 2. Strip inline/display math dollar wrappers ($...$ or $$...$$) without changing inner expression
        if "$" in working:
            raw_fragments.append(working)
            working = re.sub(r"\$\$(.+?)\$\$", r"\1", working)
            working = re.sub(r"\$([^$]+?)\$", r"\1", working)

        # 3. Convert LaTeX symbol macros and superscripts/subscripts first so inner terms are clean Unicode
        for latex_cmd, uni_sym in LATEX_SYMBOL_REPLACEMENTS:
            if latex_cmd in working:
                raw_fragments.append(latex_cmd)
                norm_fragments.append(uni_sym)
                working = working.replace(latex_cmd, uni_sym)

        working = LATEX_SUP_BRACE_RE.sub(
            lambda m: m.group(1).translate(SUPERSCRIPT_MAP), working
        )
        working = LATEX_SUP_SINGLE_RE.sub(
            lambda m: m.group(1).translate(SUPERSCRIPT_MAP), working
        )
        working = LATEX_SUB_BRACE_RE.sub(
            lambda m: m.group(1).translate(SUBSCRIPT_MAP), working
        )
        working = LATEX_SUB_SINGLE_RE.sub(
            lambda m: m.group(1).translate(SUBSCRIPT_MAP), working
        )

        # 4. Convert \sqrt[n]{x} and \sqrt{x} -> ⁿ√(x) and √(x) or √x
        while True:
            m_n = LATEX_SQRT_N_RE.search(working)
            if not m_n:
                break
            deg = m_n.group(1).strip().translate(SUPERSCRIPT_MAP)
            rad = m_n.group(2).strip()
            rad_str = f"({rad})" if len(rad) > 2 else rad
            rep = f"{deg}√{rad_str}"
            raw_fragments.append(m_n.group(0))
            norm_fragments.append(rep)
            working = working[: m_n.start()] + rep + working[m_n.end() :]

        while True:
            m_sq = LATEX_SQRT_RE.search(working)
            if not m_sq:
                break
            rad = m_sq.group(1).strip()
            rad_str = f"({rad})" if any(op in rad for op in ("+", "-", "−", " ")) else rad
            rep = f"√{rad_str}"
            raw_fragments.append(m_sq.group(0))
            norm_fragments.append(rep)
            working = working[: m_sq.start()] + rep + working[m_sq.end() :]

        # 5. Convert \frac{a}{b} -> (a)/(b) or a/b depending on whether a or b contains binary operators
        while True:
            m = LATEX_FRAC_RE.search(working)
            if not m:
                break
            num, den = m.group(1).strip(), m.group(2).strip()
            num_needs_parens = any(op in num for op in ("+", "-", "−", " "))
            den_needs_parens = any(op in den for op in ("+", "-", "−", " "))
            num_str = f"({num})" if num_needs_parens else num
            den_str = f"({den})" if den_needs_parens else den
            replacement = f"{num_str}/{den_str}"
            raw_fragments.append(m.group(0))
            norm_fragments.append(replacement)
            working = working[: m.start()] + replacement + working[m.end() :]

        # 6. Standardize binary minus between numbers/variables to Unicode minus (−) when appropriate
        working = re.sub(r"(?<=[0-9a-zA-Z⁰¹²³⁴⁵⁶⁷⁸⁹\)])\s+-\s+(?=[0-9a-zA-Z√\(])", " − ", working)

        has_math = bool(MATH_DETECTION_RE.search(working)) or bool(raw_fragments)

        return MathExtractionResult(
            normalized_text=working,
            has_math=has_math,
            had_detached_katex=had_detached_katex,
            has_unresolved_glyphs=has_unresolved,
            raw_math_fragments=raw_fragments,
            normalized_math_fragments=norm_fragments,
            warnings=warnings,
        )
