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
from typing import Any, Dict, List, Optional, Tuple

from core.pdf_loader import PDFLoader
from models.extracted_question import BoundingBox, RichTextSpan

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
ZERO_WIDTH_ARTIFACT_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")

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
    r"(?:\b(?:loss|gain|profit|value|values|equal|ratio|rate|simplify|evaluate|find|if)\s*(?:of|to|:)?\s*\n\s*(?:is\b|are\b|[\.\?:,]))|"
    r"(?:\b(?:of|by|at|is)\s{2,}[\.\?\:])|"
    r"(?:\bvalues?\s+of\s*\?)|"
    r"(?:\bradius\s*,)|"
    r"(?:\bcent(?:er|re)s\s+is\s*\.)|"
    r"(?:\bTake\s*(?:\)|=))",
    re.IGNORECASE,
)

# Detects displaced single-letter Latin variables attached to or trailing Devanagari clause words
# e.g. Q74: 'तो के संभावित मान क्या हैंk ?' or 'हैं k ?' or 'तो के संभावित'
# e.g. Q75: 'त्रिज्या हैr ,' or 'है r ,' or 'बीचd की दूरी'
DISPLACED_HI_VARIABLE_PATTERNS = [
    re.compile(r"हैं\s*[a-zA-Z]\s*\?"),
    re.compile(r"है\s*[a-zA-Z]\s*[,।\?]"),
    re.compile(r"बीच[a-zA-Z]\s+की"),
    re.compile(r"(?:\bतो\s+के|\bऔर\s+के\s+संभावित)"),
]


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
    def strip_zero_width_artifacts(text: str) -> str:
        """Remove zero-width space (\\u200b) and related invisible KaTeX artifacts."""
        if not text:
            return ""
        return ZERO_WIDTH_ARTIFACT_RE.sub("", text)

    @staticmethod
    def detect_math_or_variable_corruption(text: str) -> List[str]:
        """
        Inspect extracted text (EN or HI) for P0 mathematical or inline-variable corruption:
        - Residual zero-width space `\\u200b`
        - Empty detached-KaTeX math holes (`EMPTY_MATH_HOLE_RE`)
        - Displaced single-letter variables next to Devanagari/English sentence punctuation
          (e.g. `हैंk ?`, `हैr ,`, `बीचd की`, `values of ?`, `radius ,`, `centers is .`, `Take =`).
        """
        if not text:
            return []
        issues: List[str] = []
        if "\u200b" in text or ZERO_WIDTH_ARTIFACT_RE.search(text):
            issues.append("Zero-width math artifact (\\u200b) present in text.")
        if EMPTY_MATH_HOLE_RE.search(text):
            issues.append("Empty detached-KaTeX expression hole or missing math operand detected.")
        for pat in DISPLACED_HI_VARIABLE_PATTERNS:
            m = pat.search(text)
            if m:
                issues.append(
                    f"Displaced inline variable next to Devanagari boundary ('{m.group(0)}')."
                )
                break
        return issues

    @staticmethod
    def _classify_grid_border_strokes(
        page_number: int,
        drawings: List[Dict[str, Any]],
        page_width: float = 595.9,
        page_height: float = 842.0,
    ) -> Tuple[List[BoundingBox], List[BoundingBox]]:
        """
        Classify vector strokes on `page_number` into:
        - `v_strokes`: Vertical thin strokes (`0.2 <= w <= 2.5 and h >= 6.0`)
        - `grid_h_boxes`: Horizontal thin strokes (`0.2 <= h <= 2.5 and 3.5 <= w < 180.0`)
          that either intersect/touch a vertical stroke (`within 3.0pt`) or form part of
          colinear horizontally abutting table/matrix rows (`abs(dy0) <= 1.5`, `gap <= 2.0pt`).
        """
        v_strokes: List[BoundingBox] = []
        h_candidates: List[BoundingBox] = []

        for d in drawings or []:
            rect = d.get("rect")
            if not rect or len(rect) < 4:
                continue
            raw_x0, raw_y0, raw_x1, raw_y1 = (
                float(rect[0]),
                float(rect[1]),
                float(rect[2]),
                float(rect[3]),
            )
            items = d.get("items") or []
            ops = [
                str(it[0])
                for it in items
                if isinstance(it, (tuple, list)) and len(it) >= 1
            ]
            if "l" in ops and "re" not in ops:
                if abs(raw_y1 - raw_y0) < 0.2:
                    raw_y1 = raw_y0 + 0.6
                elif abs(raw_x1 - raw_x0) < 0.2:
                    raw_x1 = raw_x0 + 0.6

            clipped = PDFLoader.clip_bbox_to_page(
                (raw_x0, raw_y0, raw_x1, raw_y1),
                page_width=page_width,
                page_height=page_height,
                page_number=page_number,
            )
            if clipped is None:
                continue

            if ("re" in ops or "l" in ops) and (0.2 <= clipped.width <= 2.5) and (clipped.height >= 6.0):
                v_strokes.append(clipped)
            elif ("re" in ops or "l" in ops) and (0.2 <= clipped.height <= 2.5) and (3.5 <= clipped.width < 180.0):
                h_candidates.append(clipped)

        grid_h_boxes: List[BoundingBox] = []
        for h in h_candidates:
            h_mid_y = (h.y0 + h.y1) / 2.0
            touches_vertical = any(
                (h.x0 - 3.0) <= ((v.x0 + v.x1) / 2.0) <= (h.x1 + 3.0)
                and (v.y0 - 3.0) <= h_mid_y <= (v.y1 + 3.0)
                for v in v_strokes
            )
            is_colinear_abutting = any(
                other is not h
                and abs(h.y0 - other.y0) <= 1.5
                and (abs(h.x1 - other.x0) <= 2.0 or abs(other.x1 - h.x0) <= 2.0)
                for other in h_candidates
            )
            if touches_vertical or is_colinear_abutting:
                grid_h_boxes.append(h)

        return v_strokes, grid_h_boxes

    @staticmethod
    def detect_grid_border_boxes(
        page_number: int,
        drawings: List[Dict[str, Any]],
        page_width: float = 595.9,
        page_height: float = 842.0,
    ) -> List[BoundingBox]:
        """
        Detect horizontal and vertical table/matrix grid border strokes on `page_number`.
        Used both to keep matrix cell borders intact inside `cluster_vector_drawings` (`Q13`),
        reject them from `fraction_bar_boxes`, and exclude them from vector underline detection.
        """
        v_strokes, grid_h_boxes = MathExtractor._classify_grid_border_strokes(
            page_number=page_number,
            drawings=drawings,
            page_width=page_width,
            page_height=page_height,
        )
        return v_strokes + grid_h_boxes

    @staticmethod
    def extract_vector_math_primitives(
        page_number: int,
        drawings: List[Dict[str, Any]],
        page_width: float = 595.9,
        page_height: float = 842.0,
        exclude_boxes: Optional[List[BoundingBox]] = None,
    ) -> Tuple[List[BoundingBox], List[BoundingBox]]:
        """
        Extract clipped vector mathematical primitives from `page.get_drawings()`:
        - `radical_boxes`: Bezier `'c'` radical symbols (`5.0 <= clipped.height <= 45.0`,
          excluding large geometry diagrams `clipped.width >= 80 and clipped.height >= 50`).
          Never discards `'c'` paths when raw unclipped `rect.x1 > page_width` (`Q60`).
        - `fraction_bar_boxes`: Horizontal `'re'` (or thin `'l'`) fraction bars
          (`0.2 <= clipped.height <= 2.5` and `3.5 <= clipped.width < 180.0`), excluding
          any horizontal stroke identified as a table/matrix grid border (`Q13`).
        Skips any drawing intersecting `exclude_boxes` (e.g. matrix/table grids).
        """
        radical_boxes: List[BoundingBox] = []
        raw_h_candidates: List[BoundingBox] = []
        ex_list = exclude_boxes or []
        _, grid_h_boxes = MathExtractor._classify_grid_border_strokes(
            page_number=page_number,
            drawings=drawings,
            page_width=page_width,
            page_height=page_height,
        )

        def _overlaps_excluded(box: BoundingBox, margin: float = 2.0) -> bool:
            for ex in ex_list:
                if ex.page_number != box.page_number:
                    continue
                if not (
                    (box.x1 + margin) < ex.x0
                    or (ex.x1 + margin) < box.x0
                    or (box.y1 + margin) < ex.y0
                    or (ex.y1 + margin) < box.y0
                ):
                    return True
            return False

        for d in drawings or []:
            rect = d.get("rect")
            if not rect or len(rect) < 4:
                continue
            raw_x0, raw_y0, raw_x1, raw_y1 = (
                float(rect[0]),
                float(rect[1]),
                float(rect[2]),
                float(rect[3]),
            )
            items = d.get("items") or []
            ops = [
                str(it[0])
                for it in items
                if isinstance(it, (tuple, list)) and len(it) >= 1
            ]

            # Handle thin horizontal or vertical 'l' line with 0 raw height/width
            if "l" in ops and "re" not in ops:
                if abs(raw_y1 - raw_y0) < 0.2:
                    raw_y1 = raw_y0 + 0.6
                elif abs(raw_x1 - raw_x0) < 0.2:
                    raw_x1 = raw_x0 + 0.6

            clipped = PDFLoader.clip_bbox_to_page(
                (raw_x0, raw_y0, raw_x1, raw_y1),
                page_width=page_width,
                page_height=page_height,
                page_number=page_number,
            )
            if clipped is None or _overlaps_excluded(clipped):
                continue

            # 1. Check for Bezier 'c' radical symbol
            if "c" in ops:
                if clipped.width >= 80.0 and clipped.height >= 50.0:
                    continue
                if 5.0 <= clipped.height <= 45.0:
                    eff_x1 = clipped.x1
                    if raw_x1 > page_width:
                        eff_x1 = min(
                            clipped.x1,
                            clipped.x0 + max(18.0, clipped.height * 2.5),
                        )
                    radical_boxes.append(
                        BoundingBox(
                            page_number=page_number,
                            x0=clipped.x0,
                            y0=clipped.y0,
                            x1=max(clipped.x0 + 4.0, eff_x1),
                            y1=clipped.y1,
                        )
                    )
                    continue

            # 2. Check for horizontal fraction bar candidate ('re' or thin horizontal 'l')
            if ("re" in ops or "l" in ops) and (0.2 <= clipped.height <= 2.5) and (3.5 <= clipped.width < 180.0):
                raw_h_candidates.append(clipped)

        fraction_bar_boxes = [
            h
            for h in raw_h_candidates
            if not any(
                abs(h.x0 - gh.x0) <= 0.1
                and abs(h.y0 - gh.y0) <= 0.1
                and abs(h.x1 - gh.x1) <= 0.1
                and abs(h.y1 - gh.y1) <= 0.1
                for gh in grid_h_boxes
            )
        ]

        return radical_boxes, fraction_bar_boxes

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
        self,
        spans: List[RichTextSpan],
        baseline_size: Optional[float] = None,
    ) -> Tuple[str, bool]:
        """
        Reconstruct a line or block of `RichTextSpan` objects, converting spans marked
        as `is_superscript` or `is_subscript` (or vertically offset KaTeX exponents)
        into exact Unicode superscript/subscript characters.
        Uses explicit `baseline_size` (or max full-size span font size) so 6.6pt superscripts
        inside short numerator/denominator groups (`d²`, `4r²`, `cosec² θ`) are never missed
        due to a skewed 50% median.
        Returns `(reconstructed_text, had_detached_katex)`.
        """
        if not spans:
            return "", False

        had_detached_katex = False
        output_chunks: List[str] = []

        # Determine dominant baseline font size without letting 6.6pt script spans skew the reference size
        non_script_sizes = [
            s.font_size
            for s in spans
            if self.strip_zero_width_artifacts(s.text).strip()
            and s.font_size > 0
            and not s.is_superscript
            and not s.is_subscript
        ]
        if baseline_size is not None and baseline_size > 0:
            ref_size = baseline_size
        elif non_script_sizes:
            max_sz = max(non_script_sizes)
            ref_size = max_sz if max_sz >= 8.5 else 9.5
        else:
            ref_size = 9.5

        prev_span: RichTextSpan | None = None
        last_was_script = False

        for sp in spans:
            raw_t = self.strip_zero_width_artifacts(sp.text)
            if not raw_t:
                if "\u200b" in sp.text:
                    had_detached_katex = True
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
                and abs(sp.bbox.x0 - prev_span.bbox.x1) <= 6.5
            ):
                prev_mid_y = (prev_span.bbox.y0 + prev_span.bbox.y1) / 2.0
                curr_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
                dy = prev_mid_y - curr_mid_y
                is_smaller = (
                    (0 < sp.font_size <= ref_size * 0.82)
                    or (prev_span.font_size > 0 and 0 < sp.font_size <= prev_span.font_size * 0.86)
                )
                if is_smaller and dy >= 1.2:
                    is_spatial_super = True
                    had_detached_katex = True
                elif (
                    dy >= 1.8
                    and sp.font_size <= max(ref_size * 0.88, prev_span.font_size)
                    and re.fullmatch(r"[0-9+\-nxy]+", raw_t.strip())
                ):
                    is_spatial_super = True
                    had_detached_katex = True
                elif is_smaller and (-dy) >= 1.4:
                    is_spatial_sub = True
                    had_detached_katex = True

            if sp.is_superscript or is_spatial_super:
                stripped = raw_t.strip()
                if stripped in ("o", "O", "0") and prev_span and prev_span.text.strip()[-1:].isdigit():
                    output_chunks.append("°")
                else:
                    output_chunks.append(stripped.translate(SUPERSCRIPT_MAP))
                last_was_script = True
            elif sp.is_subscript or is_spatial_sub:
                output_chunks.append(raw_t.strip().translate(SUBSCRIPT_MAP))
                last_was_script = True
            else:
                if prev_span is not None and output_chunks:
                    gap = sp.bbox.x0 - prev_span.bbox.x1
                    needs_sp = gap > 2.0
                    # If a superscript just preceded an angle/variable on a trig function (e.g. cosec² θ),
                    # ensure space before θ when θ sits after the superscript
                    if (
                        last_was_script
                        and re.match(r"^[θαβγA-Za-z]", raw_t.strip())
                        and re.search(r"(?:sin|cos|tan|cot|sec|cosec|csc)[²³⁴⁵⁶⁷⁸⁹⁰¹]+$", "".join(output_chunks), re.IGNORECASE)
                    ):
                        needs_sp = True
                    if (
                        needs_sp
                        and not output_chunks[-1].endswith(" ")
                        and not raw_t.startswith(" ")
                    ):
                        output_chunks.append(" ")
                output_chunks.append(raw_t)
                prev_span = sp
                last_was_script = False

        return "".join(output_chunks), had_detached_katex

    @staticmethod
    def _needs_fraction_parens(part: str) -> bool:
        """
        Return True if `part` is a multi-token / operator expression (`+`, `−`, `-`, `×`, `÷`, `/`)
        that requires outer parentheses when formatted as a linear `num / den` fraction.
        Leaves simple tokens (`2`, `3`, `√2`, `d²`, `4r²`, `-2`) unparenthesized.
        """
        s = part.strip()
        if not s:
            return False
        # Already wrapped in balanced outer parentheses
        if s.startswith("(") and s.endswith(")"):
            depth = 0
            balanced_outer = True
            for idx, ch in enumerate(s):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and idx < len(s) - 1:
                        balanced_outer = False
                        break
            if balanced_outer and depth == 0:
                return False
        # Simple negative number (e.g. -2 or −3) does not need parens
        if re.fullmatch(r"[\-−]?\d+(?:\.\d+)?", s):
            return False
        return any(op in s for op in ("+", "−", "-", "×", "÷", "/"))

    def collapse_2d_math_spans(
        self,
        page_number: int,
        spans: List[RichTextSpan],
        radical_boxes: Optional[List[BoundingBox]] = None,
        fraction_bars: Optional[List[BoundingBox]] = None,
    ) -> Tuple[List[RichTextSpan], Dict[str, Any]]:
        """
        ADR-002 Revision 2: Deterministic Geometric Math-to-Unicode Reconstructor.
        Collapses 2D vector fraction bars (`'re'`) and Bezier square-root radicals (`'c'`)
        directly into baseline Pure Unicode `RichTextSpan` objects before line clustering:
        - Stage 1: Inline single-line `'c'` radicals (`√0.09`, `√3`, `6 + 2√2`, `√2`)
        - Stage 2: Inner-to-outer `'re'` fraction bars with closest-bar ownership, single-tier
          coherence, mixed-fraction integer prefix (`11 2/3`, `14 3/5`), unary minus (`−3/2`),
          and operator parenthesization (`(0.05 × ...) / (...)`, `(cosec² θ + sec² θ) / (...)`)
        - Stage 3: Tall fraction-wrapping `'c'` radicals (`√(d² / 4r²)`)
        Returns `(updated_spans, {"unconsumed_bars": [...], "unconsumed_rads": [...], "ambiguous_boxes": [...]})`.
        """
        rads = [r for r in (radical_boxes or []) if r.page_number == page_number]
        bars = [b for b in (fraction_bars or []) if b.page_number == page_number]
        if not spans or (not rads and not bars):
            return list(spans), {
                "unconsumed_bars": list(bars),
                "unconsumed_rads": list(rads),
                "ambiguous_boxes": [],
            }

        # Pre-process spans: strip zero-width placeholders near vector math primitives and
        # split synthetic combined option-mixed-fraction spans (e.g. "(B) \u200b12 days" straddling a fraction bar)
        working_spans: List[RichTextSpan] = []
        synth_opt_frac_re = re.compile(
            r"^\s*(?P<marker>\([A-Fa-f]\)\s*)?\u200b?(?P<whole>\d+)\s+(?P<rest>[A-Za-z].*)$"
        )
        for sp in spans:
            if sp.bbox.page_number != page_number:
                working_spans.append(sp)
                continue

            sp_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
            # Check if a single synthetic span straddles a fraction bar (e.g. test_2 "(B) \u200b12 days")
            straddled_bar: Optional[BoundingBox] = None
            for b in bars:
                b_mid_y = (b.y0 + b.y1) / 2.0
                if (
                    abs(sp_mid_y - b_mid_y) <= 6.5
                    and sp.bbox.x0 < (b.x0 - 2.0)
                    and sp.bbox.x1 > (b.x1 + 2.0)
                ):
                    straddled_bar = b
                    break

            if straddled_bar is not None:
                m_synth = synth_opt_frac_re.match(sp.text)
                if m_synth:
                    mk_txt = (m_synth.group("marker") or "").strip()
                    whole_txt = m_synth.group("whole").strip()
                    rest_txt = m_synth.group("rest").strip()
                    cur_x0 = sp.bbox.x0
                    if mk_txt:
                        working_spans.append(
                            RichTextSpan(
                                text=mk_txt,
                                bbox=BoundingBox(page_number, cur_x0, sp.bbox.y0, cur_x0 + 14.0, sp.bbox.y1),
                                font_name=sp.font_name,
                                font_size=sp.font_size,
                                is_bold=sp.is_bold,
                            )
                        )
                        cur_x0 += 16.0
                    working_spans.append(
                        RichTextSpan(
                            text=whole_txt,
                            bbox=BoundingBox(
                                page_number,
                                min(cur_x0, straddled_bar.x0 - 8.0),
                                sp.bbox.y0,
                                max(min(cur_x0, straddled_bar.x0 - 8.0) + 2.0, straddled_bar.x0 - 1.0),
                                sp.bbox.y1,
                            ),
                            font_name=sp.font_name,
                            font_size=sp.font_size,
                            is_bold=sp.is_bold,
                        )
                    )
                    working_spans.append(
                        RichTextSpan(
                            text=rest_txt,
                            bbox=BoundingBox(
                                page_number,
                                straddled_bar.x1 + 2.0,
                                sp.bbox.y0,
                                max(straddled_bar.x1 + 18.0, sp.bbox.x1),
                                sp.bbox.y1,
                            ),
                            font_name=sp.font_name,
                            font_size=sp.font_size,
                            is_bold=sp.is_bold,
                        )
                    )
                    continue

            if "\u200b" in sp.text:
                near_primitive = any(
                    abs(sp_mid_y - ((p.y0 + p.y1) / 2.0)) <= 16.0
                    and not (sp.bbox.x1 < p.x0 - 16.0 or sp.bbox.x0 > p.x1 + 16.0)
                    for p in (bars + rads)
                )
                if near_primitive:
                    cleaned_t = self.strip_zero_width_artifacts(sp.text)
                    if not cleaned_t.strip() and cleaned_t != " ":
                        continue
                    sp = RichTextSpan(
                        text=cleaned_t,
                        bbox=sp.bbox,
                        font_name=sp.font_name,
                        font_size=sp.font_size,
                        is_bold=sp.is_bold,
                        is_italic=sp.is_italic,
                        is_underlined=sp.is_underlined,
                        is_strikethrough=sp.is_strikethrough,
                        is_superscript=sp.is_superscript,
                        is_subscript=sp.is_subscript,
                    )
            working_spans.append(sp)

        # Compute dominant normal baseline font size on this page
        normal_sizes = sorted(
            s.font_size
            for s in working_spans
            if s.bbox.page_number == page_number
            and self.strip_zero_width_artifacts(s.text).strip()
            and s.font_size >= 8.5
            and not s.is_superscript
            and not s.is_subscript
        )
        page_baseline_size = (
            normal_sizes[len(normal_sizes) // 2] if normal_sizes else 9.5
        )

        # Identify protected option-marker spans (including split Prepp Type3 ['(', 'A'..'F', ')'])
        protected_ids: set[int] = set()
        page_sp_sorted = sorted(
            [s for s in working_spans if s.bbox.page_number == page_number and s.text.strip()],
            key=lambda s: (round(s.bbox.y0 / 3.0), s.bbox.x0),
        )
        for idx, s in enumerate(page_sp_sorted):
            st = s.text.strip()
            if re.match(r"^\s*(?:\(\s*[A-Fa-f]\s*\)|[A-Fa-f][\.\)])\s*$", st):
                protected_ids.add(id(s))
            if st == "(" and (idx + 2) < len(page_sp_sorted):
                s1 = page_sp_sorted[idx + 1]
                s2 = page_sp_sorted[idx + 2]
                if (
                    abs(s1.bbox.y0 - s.bbox.y0) <= 3.0
                    and abs(s2.bbox.y0 - s.bbox.y0) <= 3.0
                    and s1.text.strip().upper() in ("A", "B", "C", "D", "E", "F")
                    and s2.text.strip() == ")"
                    and (s2.bbox.x1 - s.bbox.x0) <= 24.0
                ):
                    protected_ids.add(id(s))
                    protected_ids.add(id(s1))
                    protected_ids.add(id(s2))

        allowed_math_words = {"sin", "cos", "tan", "cot", "sec", "csc", "cosec", "log"}

        def _is_protected_span(sp: RichTextSpan) -> bool:
            if id(sp) in protected_ids:
                return True
            st = self.strip_zero_width_artifacts(sp.text).strip()
            if not st:
                return True
            if sp.bbox.x0 < 72.0 and re.match(r"^\s*(?:Q\.?\s*)?\d{1,4}[\.\)]\s*$", st, re.IGNORECASE):
                return True
            if re.search(r"Correct\s*Ans", st, re.IGNORECASE):
                return True
            if re.search(r"[\u0900-\u097F]", st):
                return True
            if "✓" in st or "✔" in st:
                return True
            is_katex_sp = any(
                kw in sp.font_name.lower()
                for kw in ("katex", "cmmi", "cmsy", "cmex", "math")
            )
            if not is_katex_sp:
                words_2plus = re.findall(r"[A-Za-z]{2,}", st)
                if any(w.lower() not in allowed_math_words for w in words_2plus):
                    return True
            else:
                words_3plus = re.findall(r"[A-Za-z]{3,}", st)
                if any(w.lower() not in allowed_math_words for w in words_3plus):
                    return True
            return False

        consumed_span_ids: set[int] = set()
        consumed_rad_ids: set[int] = set()
        consumed_bar_ids: set[int] = set()
        ambiguous_boxes: List[BoundingBox] = []

        # -----------------------------------------------------------------
        # Stage 1: Resolve Inline Single-Line Bezier 'c' Radicals (h < 14.0 or no fraction bar inside)
        # -----------------------------------------------------------------
        deferred_tall_rads: List[BoundingBox] = []
        for r in sorted(rads, key=lambda box: (box.y0, box.x0)):
            r_mid_y = (r.y0 + r.y1) / 2.0
            encloses_bar = any(
                (r.y0 - 1.5) <= ((b.y0 + b.y1) / 2.0) <= (r.y1 + 1.5)
                and (r.x0 - 4.0) <= b.x0 <= (r.x1 + 25.0)
                for b in bars
            )
            if encloses_bar and r.height >= 13.5:
                deferred_tall_rads.append(r)
                continue

            # Find radicand span starting inside [r.x0 - 2.0, r.x0 + 14.5] on [r.y0 - 3.5, r.y1 + 3.5]
            candidates: List[RichTextSpan] = []
            for sp in working_spans:
                if sp.bbox.page_number != page_number or id(sp) in consumed_span_ids:
                    continue
                if _is_protected_span(sp):
                    continue
                st = self.strip_zero_width_artifacts(sp.text).strip()
                if not st or st in ("+", "-", "−", "×", "÷", "=", "(", ")", ",", ".", ":", ";", "?"):
                    continue
                sp_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
                if (
                    (r.y0 - 3.5) <= sp_mid_y <= (r.y1 + 3.5)
                    and (r.x0 - 2.0) <= sp.bbox.x0 <= (r.x0 + 14.5)
                    and sp.bbox.x1 > (r.x0 + 1.5)
                ):
                    candidates.append(sp)

            if candidates:
                candidates.sort(key=lambda s: s.bbox.x0)
                target_sp = candidates[0]
                clean_rad = self.strip_zero_width_artifacts(target_sp.text).strip()
                if not clean_rad.startswith("√"):
                    target_sp.text = f"√{clean_rad}"
                target_sp.bbox = BoundingBox(
                    page_number=page_number,
                    x0=min(target_sp.bbox.x0, r.x0),
                    y0=target_sp.bbox.y0,
                    x1=target_sp.bbox.x1,
                    y1=target_sp.bbox.y1,
                )
                consumed_rad_ids.add(id(r))

        # -----------------------------------------------------------------
        # Stage 2: Inner-to-Outer 're' Fraction Bar Collapse
        # -----------------------------------------------------------------
        collapsed_fraction_spans: List[RichTextSpan] = []
        sorted_bars = sorted(bars, key=lambda b: (b.width, b.y0, b.x0))

        for bar in sorted_bars:
            bar_mid_y = (bar.y0 + bar.y1) / 2.0
            # Guard against >= 3 vertically stacked fraction bars in the same column within 26pt
            overlapping_col_bars = [
                other
                for other in bars
                if not (other.x1 < bar.x0 + 1.0 or other.x0 > bar.x1 - 1.0)
                and abs(((other.y0 + other.y1) / 2.0) - bar_mid_y) <= 26.0
            ]
            if len(overlapping_col_bars) >= 3:
                ambiguous_boxes.append(bar)
                continue

            raw_num: List[RichTextSpan] = []
            raw_den: List[RichTextSpan] = []

            for sp in working_spans:
                if sp.bbox.page_number != page_number or id(sp) in consumed_span_ids:
                    continue
                if _is_protected_span(sp):
                    continue
                st = self.strip_zero_width_artifacts(sp.text).strip()
                if not st:
                    continue
                sp_mid_x = (sp.bbox.x0 + sp.bbox.x1) / 2.0
                sp_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0

                # Never absorb baseline punctuation centered on bar_mid_y ('.', ',', '=', ':', ';', '?')
                if st in (".", ",", "=", ":", ";", "?", "!") and abs(sp_mid_y - bar_mid_y) <= 3.5:
                    continue

                if not ((bar.x0 - 2.5) <= sp_mid_x <= (bar.x1 + 2.5)):
                    continue

                # Numerator candidate above bar
                if (bar.y0 - 16.0) <= sp_mid_y <= (bar.y0 - 0.4):
                    # Closest-bar guard: ensure no other bar above sp is closer to sp
                    closer_upper_bar = any(
                        b2 is not bar
                        and not (b2.x1 < sp.bbox.x0 - 2.0 or b2.x0 > sp.bbox.x1 + 2.0)
                        and ((b2.y0 + b2.y1) / 2.0) < sp_mid_y
                        and (sp_mid_y - b2.y1) < (bar.y0 - sp_mid_y)
                        for b2 in bars
                    )
                    if not closer_upper_bar:
                        raw_num.append(sp)

                # Denominator candidate below bar
                elif (bar.y1 + 0.4) <= sp_mid_y <= (bar.y1 + 14.0):
                    # Closest-bar guard: ensure no other bar below sp is closer to sp (e.g. Q59 HI bar below EN denominator)
                    closer_lower_bar = any(
                        b2 is not bar
                        and not (b2.x1 < sp.bbox.x0 - 2.0 or b2.x0 > sp.bbox.x1 + 2.0)
                        and ((b2.y0 + b2.y1) / 2.0) > sp_mid_y
                        and (b2.y0 - sp_mid_y) < (sp_mid_y - bar.y1)
                        for b2 in bars
                    )
                    if not closer_lower_bar:
                        raw_den.append(sp)

            # Enforce single-tier vertical coherence within raw_num and raw_den (<= 5.2pt from closest full-size span)
            def _filter_coherent_tier(cands: List[RichTextSpan], ref_y: float) -> List[RichTextSpan]:
                if not cands:
                    return []
                full_cands = [
                    c for c in cands if c.font_size >= page_baseline_size * 0.80 and not c.is_superscript and not c.is_subscript
                ]
                anchor_pool = full_cands if full_cands else cands
                anchor_sp = min(
                    anchor_pool,
                    key=lambda c: abs(((c.bbox.y0 + c.bbox.y1) / 2.0) - ref_y),
                )
                anchor_mid_y = (anchor_sp.bbox.y0 + anchor_sp.bbox.y1) / 2.0
                return [
                    c
                    for c in cands
                    if abs(((c.bbox.y0 + c.bbox.y1) / 2.0) - anchor_mid_y) <= 5.2
                ]

            num_spans = _filter_coherent_tier(raw_num, bar.y0)
            den_spans = _filter_coherent_tier(raw_den, bar.y1)

            if not num_spans or not den_spans:
                ambiguous_boxes.append(bar)
                continue

            num_raw, _ = self.reconstruct_spans_with_math(
                sorted(num_spans, key=lambda s: s.bbox.x0),
                baseline_size=page_baseline_size,
            )
            den_raw, _ = self.reconstruct_spans_with_math(
                sorted(den_spans, key=lambda s: s.bbox.x0),
                baseline_size=page_baseline_size,
            )
            num_str = self.strip_zero_width_artifacts(
                self.normalize_math_to_unicode(num_raw).normalized_text
            ).strip()
            den_str = self.strip_zero_width_artifacts(
                self.normalize_math_to_unicode(den_raw).normalized_text
            ).strip()

            if not num_str or not den_str:
                ambiguous_boxes.append(bar)
                continue

            # Check for optional mixed-fraction integer prefix (e.g. 11, 14, 16, 13, 18) or unary minus (−, -) left of bar
            prefix_sp: Optional[RichTextSpan] = None
            prefix_candidates: List[RichTextSpan] = []
            for sp in working_spans:
                if (
                    sp.bbox.page_number != page_number
                    or id(sp) in consumed_span_ids
                    or sp in num_spans
                    or sp in den_spans
                ):
                    continue
                if _is_protected_span(sp):
                    continue
                st = self.strip_zero_width_artifacts(sp.text).strip()
                if not st:
                    continue
                sp_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
                if abs(sp_mid_y - bar_mid_y) <= 6.5 and -1.5 <= (bar.x0 - sp.bbox.x1) <= 6.0:
                    if (num_str.isdigit() and den_str.isdigit() and re.fullmatch(r"\d+", st)) or st in ("−", "-"):
                        prefix_candidates.append(sp)

            if prefix_candidates:
                prefix_candidates.sort(key=lambda s: s.bbox.x1)
                prefix_sp = prefix_candidates[-1]

            num_fmt = f"({num_str})" if self._needs_fraction_parens(num_str) else num_str
            den_fmt = f"({den_str})" if self._needs_fraction_parens(den_str) else den_str

            if num_str.isdigit() and den_str.isdigit():
                core_frac = f"{num_fmt}/{den_fmt}"
            else:
                core_frac = f"{num_fmt} / {den_fmt}"

            if prefix_sp is not None:
                p_clean = self.strip_zero_width_artifacts(prefix_sp.text).strip()
                if re.fullmatch(r"\d+", p_clean):
                    frac_text = f"{p_clean} {core_frac}"
                else:
                    frac_text = f"−{core_frac}"
            else:
                frac_text = core_frac

            all_consumed = list(num_spans) + list(den_spans) + ([prefix_sp] if prefix_sp else [])
            syn_x0 = min([bar.x0] + [s.bbox.x0 for s in all_consumed])
            syn_x1 = max([bar.x1] + [s.bbox.x1 for s in all_consumed])

            # Determine baseline y0, y1 for the collapsed fraction span
            if prefix_sp is not None:
                syn_y0, syn_y1 = prefix_sp.bbox.y0, prefix_sp.bbox.y1
            else:
                target_y0 = bar_mid_y - 5.5
                # Prefer an immediately adjacent same-column baseline span within 38pt horizontally
                nearby_same_col = [
                    sp
                    for sp in working_spans
                    if sp.bbox.page_number == page_number
                    and id(sp) not in consumed_span_ids
                    and sp not in all_consumed
                    and abs(sp.bbox.y0 - target_y0) <= 5.5
                    and (
                        abs(sp.bbox.x1 - syn_x0) <= 38.0
                        or abs(sp.bbox.x0 - syn_x1) <= 38.0
                    )
                ]
                if nearby_same_col:
                    closest_nb = min(
                        nearby_same_col,
                        key=lambda s: min(abs(s.bbox.x1 - syn_x0), abs(s.bbox.x0 - syn_x1)),
                    )
                    syn_y0, syn_y1 = closest_nb.bbox.y0, closest_nb.bbox.y1
                else:
                    nearby_baseline = [
                        sp
                        for sp in working_spans
                        if sp.bbox.page_number == page_number
                        and id(sp) not in consumed_span_ids
                        and sp not in all_consumed
                        and abs(sp.bbox.y0 - target_y0) <= 3.5
                        and (
                            abs(sp.bbox.x1 - syn_x0) <= 90.0
                            or abs(sp.bbox.x0 - syn_x1) <= 90.0
                        )
                    ]
                    if nearby_baseline:
                        closest_nb = min(
                            nearby_baseline,
                            key=lambda s: min(abs(s.bbox.x1 - syn_x0), abs(s.bbox.x0 - syn_x1)),
                        )
                        syn_y0, syn_y1 = closest_nb.bbox.y0, closest_nb.bbox.y1
                    else:
                        syn_y0, syn_y1 = target_y0, bar_mid_y + 4.5

            for s in all_consumed:
                consumed_span_ids.add(id(s))
            consumed_bar_ids.add(id(bar))

            syn_span = RichTextSpan(
                text=frac_text,
                bbox=BoundingBox(page_number, syn_x0, syn_y0, max(syn_x0 + 4.0, syn_x1), syn_y1),
                font_name="KaTeX_Main-Regular",
                font_size=page_baseline_size,
            )
            working_spans.append(syn_span)
            collapsed_fraction_spans.append(syn_span)

        # -----------------------------------------------------------------
        # Stage 3: Resolve Tall Fraction-Wrapping Radicals (e.g. Q75 Opt C: √(d² / 4r²))
        # -----------------------------------------------------------------
        for r in deferred_tall_rads:
            if id(r) in consumed_rad_ids:
                continue
            r_mid_y = (r.y0 + r.y1) / 2.0
            matched_frac: Optional[RichTextSpan] = None
            for f_sp in collapsed_fraction_spans:
                if id(f_sp) in consumed_span_ids:
                    continue
                f_mid_y = (f_sp.bbox.y0 + f_sp.bbox.y1) / 2.0
                if (
                    -2.0 <= (f_sp.bbox.x0 - r.x0) <= 18.0
                    and abs(r_mid_y - f_mid_y) <= 9.0
                ):
                    matched_frac = f_sp
                    break

            if matched_frac is not None:
                matched_frac.text = f"√({matched_frac.text})"
                new_x0 = min(matched_frac.bbox.x0, r.x0)
                new_y0 = matched_frac.bbox.y0
                new_y1 = matched_frac.bbox.y1
                # Snap baseline y0 to adjacent option marker / colon on the same column (e.g. Q75 (C) at y=394.40)
                adj_col_spans = [
                    sp
                    for sp in working_spans
                    if sp.bbox.page_number == page_number
                    and sp is not matched_frac
                    and id(sp) not in consumed_span_ids
                    and abs(sp.bbox.y0 - new_y0) <= 8.5
                    and (
                        abs(sp.bbox.x1 - new_x0) <= 28.0
                        or abs(sp.bbox.x0 - matched_frac.bbox.x1) <= 28.0
                    )
                ]
                if adj_col_spans:
                    closest_adj = min(
                        adj_col_spans,
                        key=lambda s: min(abs(s.bbox.x1 - new_x0), abs(s.bbox.x0 - matched_frac.bbox.x1)),
                    )
                    new_y0, new_y1 = closest_adj.bbox.y0, closest_adj.bbox.y1
                matched_frac.bbox = BoundingBox(
                    page_number=page_number,
                    x0=new_x0,
                    y0=new_y0,
                    x1=matched_frac.bbox.x1,
                    y1=new_y1,
                )
                consumed_rad_ids.add(id(r))

        surviving_spans = [
            sp for sp in working_spans if id(sp) not in consumed_span_ids
        ]
        unconsumed_bars = [b for b in bars if id(b) not in consumed_bar_ids]
        unconsumed_rads = [r for r in rads if id(r) not in consumed_rad_ids]

        return surviving_spans, {
            "unconsumed_bars": unconsumed_bars,
            "unconsumed_rads": unconsumed_rads,
            "ambiguous_boxes": ambiguous_boxes,
        }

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

        # 2. Strip paired inline/display math dollar wrappers ($...$ or $$...$$) without altering spaced symbolic '$' (`M $ N`)
        if "$" in working:
            has_latex_dollars = bool(
                re.search(r"\$\$.+?\$\$|\$(?!\s)[^$\n]+?(?<!\s)\$", working)
            )
            if has_latex_dollars:
                raw_fragments.append(working)
                working = re.sub(r"\$\$(.+?)\$\$", r"\1", working)
                working = re.sub(r"\$(?!\s)([^$\n]+?)(?<!\s)\$", r"\1", working)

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

        # 6. Standardize binary minus between numbers/variables to Unicode minus (−) when appropriate,
        # without mutating wrapped hyphenated prose words like "column- wise" (`Q13`).
        working = re.sub(
            r"(?<![A-Za-z][A-Za-z])(?<=[0-9a-zA-Z⁰¹²³⁴⁵⁶⁷⁸⁹θ\)])-\s+(?=[0-9a-zA-Z√\(])",
            " − ",
            working,
        )
        working = re.sub(r"(?<=[0-9a-zA-Z⁰¹²³⁴⁵⁶⁷⁸⁹θ\)])\s+-\s*(?=[0-9a-zA-Z√\(])", " − ", working)
        working = re.sub(r"(?<=\))\s*-\s*(?=\()", " − ", working)

        # 7. Standardize trig-power argument spacing (e.g. cosec²θ -> cosec² θ) and coefficient-radical spacing (2 √2 -> 2√2)
        working = re.sub(
            r"\b(sin|cos|tan|cot|sec|cosec|csc)([²³⁴⁵⁶⁷⁸⁹⁰¹]+)\s*(?=[θαβγA-Za-z])",
            r"\1\2 ",
            working,
        )
        working = re.sub(r"(?<=\d)\s+√", "√", working)
        working = re.sub(r"(?<=[A-Za-z\u0900-\u097F:\+=−])(?=√)", " ", working)
        working = re.sub(r"\(\s+√", "(√", working)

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
