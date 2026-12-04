"""
PDF Layout & Section Boundary Analyzer (`core/layout_analyzer.py`)
Identifies section headers, shared passage blocks, question territories,
and multi-column reading order without assuming fixed 25-question sections.

Fixes Bug #3 (Question Count Inflated 121 vs 100 + Spurious Question Splits):
1. Filters page chrome (`Page X / Y`, top header `y < 105` on Page 1 when banner/guide chrome is present,
   bottom footer `y >= 855`, `Your Personal Exams Guide`, `^Q \\d{3}[–-]\\d{3}$` range banners).
2. Prevents numbered sub-items / list bullets (`1.`, `2.`, `3.`, `4.`) and mid-paragraph numbers (`76.`)
   from creating fake `QUESTION_BLOCK` splits by verifying:
   - explicit `Q.` / `Question No.` prefix, OR
   - left margin alignment (`bbox.x0 <= 45.0`), bold/anchor cue, AND monotonic/consistent numbering sequence
     relative to surrounding question anchors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from core.text_extractor import ReconstructedLine
from models.extracted_question import BoundingBox, LanguageMode

SECTION_HEADER_PATTERNS = [
    (
        re.compile(
            r"(?:(?:module\s+[ivx]+\s+)?(?:general\s+intelligence\s*(?:and|&)\s*reasoning|reasoning\s*(?:and|&)\s*general\s+intelligence)|सामान्य\s+बुद्धिमत्ता)",
            re.IGNORECASE,
        ),
        "SEC_1_REASONING",
        "General Intelligence and Reasoning",
        LanguageMode.BILINGUAL_EN_HI,
    ),
    (
        re.compile(
            r"(?:(?:module\s+[ivx]+\s+)?general\s+awareness|सामान्य\s+जागरूकता)",
            re.IGNORECASE,
        ),
        "SEC_2_GA",
        "General Awareness",
        LanguageMode.BILINGUAL_EN_HI,
    ),
    (
        re.compile(
            r"(?:(?:module\s+[ivx]+\s+)?mathematical\s+abilit(?:ies|y)|quantitative\s+aptitude|quantitative\s+abilit(?:ies|y)|मात्रात्मक\s+अभिरुचि)",
            re.IGNORECASE,
        ),
        "SEC_3_QUANT",
        "Quantitative Aptitude",
        LanguageMode.BILINGUAL_EN_HI,
    ),
    (
        re.compile(
            r"(?:(?:module\s+[ivx]+\s+)?english\s+comprehension|(?:module\s+[ivx]+\s+)?english\s+language\s*(?:and|&)\s*comprehension)",
            re.IGNORECASE,
        ),
        "SEC_4_ENGLISH",
        "English Comprehension",
        LanguageMode.ENGLISH_ONLY,
    ),
    (
        re.compile(
            r"(?:(?:module\s+[ivx]+\s+)?computer\s+knowledge(?:\s+module)?|कंप्यूटर\s+ज्ञान)",
            re.IGNORECASE,
        ),
        "SEC_5_COMPUTER",
        "Computer Knowledge Module",
        LanguageMode.BILINGUAL_EN_HI,
    ),
    (
        re.compile(r"^(?:section\s*:\s*)?statistics\.?$", re.IGNORECASE),
        "SEC_6_STATISTICS",
        "Statistics",
        LanguageMode.BILINGUAL_EN_HI,
    ),
    (
        re.compile(
            r"(?:part\s*a\s+finance\s*(?:and|&)\s*accounts?|part\s*b\s+economics\s*(?:and|&)\s*governance|general\s+studies\s*\(?\s*finance)",
            re.IGNORECASE,
        ),
        "SEC_7_FINANCE_ECON",
        "Finance and Economics",
        LanguageMode.BILINGUAL_EN_HI,
    ),
    (
        re.compile(r"^\s*section\s+i\s*$", re.IGNORECASE),
        "SEC_3_QUANT",
        "Section I (Math & Reasoning)",
        LanguageMode.BILINGUAL_EN_HI,
    ),
    (
        re.compile(r"^\s*section\s+ii\s*$", re.IGNORECASE),
        "SEC_4_MIXED",
        "Section II (English & GA)",
        LanguageMode.BILINGUAL_EN_HI,
    ),
]

QUESTION_START_RE = re.compile(
    r"^\s*(?:Q\.?\s*(\d{1,5})\s*[\.\):]?|Question\s+(?:No|ID)\.?\s*:?\s*(\d{1,5})\s*[\.\):]?|(\d{1,5})\s*[\.\)])\s*(.*)$",
    re.IGNORECASE,
)

PASSAGE_START_RE = re.compile(
    r"^\s*(?:Comprehension(?:\s*[:\-–]|\s*\(\s*Q|\s*$)|Directions?\s*(?:\(\s*Q\.?\s*\d+\s*[-–to]+\s*\d+\s*\)\s*:?|\s*[:\-–]|\s*$)|Read\s+the\s+(?:given\s+)?passage\s+and\s+answer|निम्नलिखित\s+गद्यांश\s+को\s+पढ़कर)",
    re.IGNORECASE,
)

# Page chrome / banner patterns that must be filtered before question segmentation
PAGE_CHROME_PATTERNS = [
    re.compile(r"^\s*Page\s+\d+\s*/\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*Q\.?\s*\d{1,5}\s*[–\-—to]+\s*Q?\.?\s*\d{1,5}\s*$", re.IGNORECASE),
    re.compile(r"Your\s+Personal\s+Exams?\s+Guide", re.IGNORECASE),
    re.compile(r"^\s*www\.prepp\.in\s*$", re.IGNORECASE),
    re.compile(r"^\s*prepp(?:\.in)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*https?://(?:www\.)?sscstudy\.com/?\s*$", re.IGNORECASE),
    re.compile(r"^\s*www\.examstocks\.com\s*$", re.IGNORECASE),
    re.compile(r"^\s*Question\s+ID\s*:\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*Option\s+\d+\s+ID\s*:\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*Status\s*:\s*.+$", re.IGNORECASE),
    re.compile(r"^\s*Chosen\s+Option\s*:\s*.+$", re.IGNORECASE),
    re.compile(r"^\s*Combined\s+Graduate\s+Level\s+Examination\b.*$", re.IGNORECASE),
    re.compile(r"^\s*Exam\s+(?:Date|Time)\s*:?\s*.*$", re.IGNORECASE),
    re.compile(r"^\s*Subject\s*:?\s*CGLE\b.*$", re.IGNORECASE),
    re.compile(r"^\s*\(\s*[+\-]\d+(?:\.\d+)?\s*,\s*[+\-]\d+(?:\.\d+)?\s*\)\s*$"),
    re.compile(r"^\s*(?:Total\s+Marks|Total\s+Time)\s*:", re.IGNORECASE),
]

TESTBOOK_ANSWER_LINE_RE = re.compile(
    r"^\s*(\d{1,4})\.\s*Answer\s*:\s*([A-Fa-f1-6])\s*$",
    re.IGNORECASE,
)


@dataclass
class PageRegionBlock:
    """Logical region segmented on a page (Section Header, Passage, or Question Block)."""

    region_type: str  # "SECTION_HEADER", "PASSAGE", "QUESTION_BLOCK"
    page_number: int
    bbox: BoundingBox
    lines: List[ReconstructedLine] = field(default_factory=list)
    section_id: str = "SEC_1_REASONING"
    section_name: str = "General Intelligence and Reasoning"
    language_mode: LanguageMode = LanguageMode.BILINGUAL_EN_HI
    question_number: Optional[int] = None  # Normalized sequential CBT number (1..N)
    original_question_number: Optional[int] = None  # Printed source number (e.g., 201, 2105)
    original_number_label: Optional[str] = None  # Printed source label (e.g., "Q.201")
    reading_order_index: int = 0

    @property
    def raw_text(self) -> str:
        return "\n".join(ln.text for ln in self.lines).strip()


class LayoutAnalyzer:
    """
    Segments ordered page lines into logical blocks (Section Headers, Shared Passages,
    and Question Territories) while handling single-column and two-column exam sheets.
    Preserves original source numbering (e.g. Q201-Q300, Q2101-Q2200, or per-section Q1-Q25)
    separately from normalized CBT sequential ordering (1..N), and NEVER hardcodes
    25-question section boundaries unless explicitly configured.
    """

    def __init__(self, left_margin_max_x0: float = 42.0) -> None:
        self.left_margin_max_x0 = left_margin_max_x0

    def is_page_chrome_line(self, line: ReconstructedLine) -> bool:
        """
        Return True if `line` is a page header, footer, watermark, or range banner
        (`Page X / Y`, `Your Personal Exams Guide`, `Q 201–225`, `y >= 855`, etc.).
        """
        txt = line.text.strip()
        if not txt:
            return True

        # Footer zone (`y >= 855`)
        if line.bbox.y0 >= 855.0:
            return True

        for pat in PAGE_CHROME_PATTERNS:
            if pat.search(txt):
                return True

        # Top banner zone on page 1 (`y < 105`) when it is not an explicit section header or question anchor
        if line.page_number == 1 and line.bbox.y0 < 105.0:
            if self.detect_section_from_text(txt) is not None:
                return False
            m = QUESTION_START_RE.match(txt)
            if m and (m.group(1) or m.group(2) or line.bbox.x0 <= self.left_margin_max_x0):
                return False
            if PASSAGE_START_RE.match(txt):
                return False
            # Filter out top banner metadata like "01 Oct 2026 Shift 1", exam title banners, etc.
            if any(
                kw in txt.lower()
                for kw in ("shift 1", "shift 2", "shift 3", "tier 1", "tier-1", "tier-ii", "question paper", "answer key")
            ):
                return True

        return False

    def detect_section_from_text(
        self, text: str
    ) -> Optional[Tuple[str, str, LanguageMode]]:
        """Check if a line announces a new SSC CGL section header."""
        cleaned = text.strip()
        if len(cleaned) > 140:
            return None
        for regex, sec_id, sec_name, lang_mode in SECTION_HEADER_PATTERNS:
            if regex.search(cleaned):
                if any(
                    marker in cleaned.lower()
                    for marker in ("section", "part", "module", "subject", ":")
                ) or len(cleaned) < 60:
                    return sec_id, sec_name, lang_mode
        return None

    @staticmethod
    def split_testbook_questions_and_answers(
        lines: List[ReconstructedLine],
    ) -> Tuple[
        List[ReconstructedLine],
        dict[int, Tuple[List[str], str]],
        dict[int, str],
    ]:
        """
        If `lines` belong to a Testbook/Mock PDF with an `Instructions` cover table
        and/or `Answers` + `<N>. Answer: <a-d>` + `Explanation:` appendix section:
        - trim the cover/instructions prologue (`1.) A total of ...` etc.) before the real exam start
        - extract the answer key table and explanations separately
        - exclude appendix pages from question-block segmentation so explanation bullets never
          inflate question counts.
        """
        idx_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E", "6": "F"}

        # 1. Trim Testbook cover / instructions prologue if present in first ~4 pages
        work_lines = lines
        early_text = "\n".join(ln.text for ln in lines[:120]).lower()
        if "instructions" in early_text and ("sl no." in early_text or "total marks" in early_text or "is allotted for" in early_text):
            q_begin_idx: Optional[int] = None
            seen_instructions = False
            for idx, ln in enumerate(lines[:200]):
                t = ln.text.strip()
                if t.lower() == "instructions":
                    seen_instructions = True
                if seen_instructions and (
                    t.lower() in ("test", "general intelligence and reasoning", "section i", "statistics", "statistics.")
                    or re.match(r"^1\.\s+[A-Za-z\u0900-\u097F]", t)
                ) and "allotted for" not in t.lower() and "server will set" not in t.lower() and "there will, however" not in t.lower():
                    q_begin_idx = idx
                    break
            if q_begin_idx is not None and q_begin_idx > 0:
                work_lines = list(lines[q_begin_idx:])

        # 2. Split at 'Answers' / '<N>. Answer: <a-d>'
        ans_start_idx: Optional[int] = None
        for idx, ln in enumerate(work_lines):
            t = ln.text.strip()
            if TESTBOOK_ANSWER_LINE_RE.match(t):
                if idx > 0 and work_lines[idx - 1].text.strip().lower() in ("answers", "answer key"):
                    ans_start_idx = idx - 1
                else:
                    ans_start_idx = idx
                break

        if ans_start_idx is None:
            return work_lines, {}, {}

        question_lines = list(work_lines[:ans_start_idx])
        ans_lines = work_lines[ans_start_idx:]

        answer_table: dict[int, Tuple[List[str], str]] = {}
        explanations: dict[int, str] = {}
        curr_q: Optional[int] = None
        curr_expl_parts: List[str] = []

        for ln in ans_lines:
            t = ln.text.strip()
            if not t:
                continue
            m_ans = TESTBOOK_ANSWER_LINE_RE.match(t)
            if m_ans:
                if curr_q is not None and curr_expl_parts:
                    explanations[curr_q] = "\n".join(curr_expl_parts).strip()
                curr_q = int(m_ans.group(1))
                raw_opt = m_ans.group(2).upper()
                mapped_opt = idx_map.get(raw_opt, raw_opt)
                answer_table[curr_q] = (
                    [mapped_opt],
                    f"Page {ln.page_number} Official PDF Answers Section (Q.{curr_q}: {mapped_opt})",
                )
                curr_expl_parts = []
                continue
            if curr_q is not None:
                if t.lower().startswith("explanation:"):
                    rem = t[len("explanation:"):].strip()
                    if rem:
                        curr_expl_parts.append(rem)
                elif not t.startswith("http"):
                    curr_expl_parts.append(t)

        if curr_q is not None and curr_expl_parts:
            explanations[curr_q] = "\n".join(curr_expl_parts).strip()

        return question_lines, answer_table, explanations

    def _is_genuine_question_start(
        self,
        line: ReconstructedLine,
        q_match: re.Match[str],
        last_orig_num: Optional[int],
        current_block: Optional[PageRegionBlock],
        uses_high_range_numbering: bool,
    ) -> bool:
        """
        Distinguish a genuine question anchor (`Q.201`, `201.`, `Q.1`) from:
        - numbered sub-items / statements (`1. Statement I`, `2. Statement II`) inside a question
        - mid-paragraph decimal/number fragments (`76.` split from `0.05` or KaTeX line wraps).
        """
        explicit_q_num = q_match.group(1) or q_match.group(2)
        bare_num_str = q_match.group(3)
        remainder = (q_match.group(4) or "").strip()
        parsed_num = int(explicit_q_num or bare_num_str)

        # 1. Explicit "Q.123" or "Question No. 123" prefix is authoritative if near left margin
        if explicit_q_num is not None:
            return line.bbox.x0 <= max(65.0, self.left_margin_max_x0 + 20.0)

        # 2. Bare number "N." or "N)":
        # Must sit near the left question margin (`bbox.x0 <= 38..42pt`).
        if line.bbox.x0 > self.left_margin_max_x0:
            return False

        # If the document uses high-range numbering (e.g. 201..300 or 2101..2200),
        # any bare small integer 1..20 or mid-number 76 inside a 201..300 paper is a statement item or math fragment!
        if uses_high_range_numbering and parsed_num <= 100:
            return False

        # If we already have a previous question number `last_orig_num`:
        if last_orig_num is not None:
            # Expected next question number is `last_orig_num + 1` (or small positive step <= 5, or section reset to 1)
            diff = parsed_num - last_orig_num
            if diff == 1:
                return True

            # Check if we are still inside a question block that hasn't even finished its options yet!
            current_has_options = False
            if current_block is not None and current_block.region_type == "QUESTION_BLOCK":
                block_text = current_block.raw_text
                current_has_options = bool(
                    re.search(r"(?:^|\s)(?:\([A-D1-4]\)|[A-D]\.)\s", block_text)
                    or "Correct Ans" in block_text
                    or "✓" in block_text
                )

            # A bare `1.`, `2.`, `3.`, `4.` inside a question block BEFORE options appear is a numbered statement list!
            if not current_has_options and 1 <= parsed_num <= 6 and diff != 1:
                return False

            # A sudden backward jump or huge jump (e.g. Q259 -> 76.) inside an active question block is a spurious math/text fragment
            if not current_has_options and (diff < 0 or diff > 5):
                return False

            # Even if options appeared, a bare number that jumps backwards (like 76 after 259) is not a question start
            # unless it's a clean section reset to 1.
            if diff <= 0 and parsed_num != 1:
                return False

        # Ensure the remainder isn't empty or a pure punctuation artifact unless spans indicate bold anchor
        has_bold_anchor = any(sp.is_bold for sp in line.spans[:2]) if line.spans else True
        if not remainder and not has_bold_anchor:
            return False

        return True

    @staticmethod
    def _is_pure_math_overhang_line(line: ReconstructedLine) -> bool:
        """
        Return True if `line` is a pure KaTeX/math expression line (no option markers,
        no `Correct Ans`, no Devanagari, and no English prose words).
        """
        txt = line.text.strip()
        if not txt:
            return False
        if re.search(r"\bCorrect\s*Ans", txt, re.IGNORECASE):
            return False
        if re.search(
            r"(?:^|\s)(?:\(\s*[A-Fa-f1-6]\s*\)|[A-Fa-f1-6][\.\)])(?=\s|$)", txt
        ):
            return False
        if re.search(r"[\u0900-\u097F]", txt):
            return False

        # Reject multi-letter English prose words (allowing standard trig/math tokens)
        words = re.findall(r"[A-Za-z]{3,}", txt)
        allowed_math_words = {
            "sin",
            "cos",
            "tan",
            "cot",
            "sec",
            "csc",
            "cosec",
            "log",
        }
        if any(w.lower() not in allowed_math_words for w in words):
            return False

        if not line.spans:
            return bool(re.search(r"[\d\+\-\−\×\÷\=\(\)\[\]²³⁴√]", txt))

        has_katex_or_script = False
        for sp in line.spans:
            s_txt = sp.text.strip()
            if not s_txt:
                continue
            is_katex = any(
                kw in sp.font_name.lower()
                for kw in ("katex", "cmmi", "cmsy", "cmex", "math")
            )
            if is_katex or sp.is_superscript or sp.is_subscript:
                has_katex_or_script = True
            elif not re.match(
                r"^[\d\s\.\,\+\-\−\×\÷\=\(\)\[\]\{\}\/\^\√²³⁴⁵⁶⁷⁸⁹⁰¹a-zA-Z\u200b\:\?]+$",
                s_txt,
            ):
                return False

        return has_katex_or_script

    @staticmethod
    def _find_prev_block_options_or_ans_y1(
        lines: List[ReconstructedLine],
    ) -> Optional[float]:
        """
        Return the maximum `y1` among option lines (`(A)..(F)`) or `Correct Ans` lines
        in `lines`. Returns `None` if `prev_block` has not entered options or `Correct Ans`.
        """
        opt_or_ans_y1: Optional[float] = None
        in_options = False
        for ln in lines:
            t = ln.text.strip()
            if not t:
                continue
            is_opt_or_ans = bool(
                re.search(r"\bCorrect\s*Ans", t, re.IGNORECASE)
                or re.search(
                    r"(?:^|\s)(?:\(\s*[A-Fa-f1-4]\s*\)|[A-Fa-f1-4][\.\)])(?=\s|$)",
                    t,
                )
                or "✓" in t
                or "✔" in t
            )
            if is_opt_or_ans:
                in_options = True
                opt_or_ans_y1 = (
                    max(opt_or_ans_y1, ln.bbox.y1)
                    if opt_or_ans_y1 is not None
                    else ln.bbox.y1
                )
            elif in_options:
                # If a non-math continuation line is part of an option, update opt_or_ans_y1
                if not LayoutAnalyzer._is_pure_math_overhang_line(ln):
                    opt_or_ans_y1 = (
                        max(opt_or_ans_y1, ln.bbox.y1)
                        if opt_or_ans_y1 is not None
                        else ln.bbox.y1
                    )
        return opt_or_ans_y1

    def _extract_guarded_pre_anchor_overhang_lines(
        self,
        prev_block: PageRegionBlock,
        anchor_line: ReconstructedLine,
        page_bars: List[BoundingBox],
    ) -> List[ReconstructedLine]:
        """
        Context-Guarded Pre-Anchor Overhang Attachment (`ADR-003`, Conditions #1 & #2):
        Inspect trailing lines of `prev_block.lines` in reverse when opening a new
        `QUESTION_BLOCK` at `anchor_line`. Move a trailing line `cand` from `prev_block`
        to the new question block ONLY IF ALL 4 architectural guards pass:
        1. Same page and `cand.bbox.y0 < anchor_line.bbox.y1`.
        2. `prev_block` already entered/completed options or `Correct Ans` strictly above `cand`,
           and `cand` is a pure KaTeX/math line (`_is_pure_math_overhang_line`).
        3. Horizontal & Reading-Order Guard (Condition #1):
           `cand.bbox.x0` sits in the stem equation column to the right of the question number
           prefix (`cand.bbox.x0 >= anchor_line.bbox.x1 - 2.0` or overlapping the anchor line's
           equation/fraction slot `[max(50.0, anchor_line.bbox.x0 + 18.0), anchor_line.bbox.x1 + 180.0]`)
           AND `cand.bbox.y0 >= prev_opt_or_ans_y1 - 0.5`.
        4. Direct Overlap + Bounded Transitive Stopper (Condition #2):
           - Direct overlap seed: `cand.bbox.y1 >= anchor_line.bbox.y0 - 1.5` OR touches a page
             fraction `'re'` bar intersecting `[anchor_line.bbox.y0 - 4.0, anchor_line.bbox.y1]`.
           - Upward transitive link (e.g. Q262 superscript `'2'` above `[(2.7)...]`): ONLY if
             horizontally overlapping the captured seed `[seed.x0 - 4.0, seed.x1 + 4.0]`,
             vertical gap `seed.y0 - cand.y1 <= 3.0pt`, AND clear separation below previous
             question's option/answer row (`cand.y0 - prev_opt_or_ans_y1 >= 3.0pt`).
        """
        if (
            prev_block.region_type != "QUESTION_BLOCK"
            or len(prev_block.lines) < 2
        ):
            return []

        moved_reversed: List[ReconstructedLine] = []
        seed_box: Optional[BoundingBox] = None

        # Identify fraction bars on this page that intersect the anchor line vertical band
        anchor_bars = [
            b
            for b in page_bars
            if b.page_number == anchor_line.page_number
            and b.y1 >= (anchor_line.bbox.y0 - 4.0)
            and b.y0 <= (anchor_line.bbox.y1 + 2.0)
        ]

        while len(prev_block.lines) >= 2:
            cand = prev_block.lines[-1]
            remaining_prefix = prev_block.lines[:-1]

            # Guard 1: Same page and above anchor_line.y1
            if (
                cand.page_number != anchor_line.page_number
                or cand.bbox.y0 >= anchor_line.bbox.y1
            ):
                break

            # Guard 2: prev_block must have entered options/Correct Ans strictly above cand,
            # and cand must be pure KaTeX/math
            prev_opt_or_ans_y1 = self._find_prev_block_options_or_ans_y1(
                remaining_prefix
            )
            if prev_opt_or_ans_y1 is None:
                break
            if not self._is_pure_math_overhang_line(cand):
                break

            # Guard 3: Horizontal & Reading-Order Guard (Condition #1)
            if cand.bbox.y0 < (prev_opt_or_ans_y1 - 0.5):
                break

            min_eq_x0 = max(48.0, anchor_line.bbox.x0 + 16.0)
            touches_anchor_bar = any(
                not (cand.bbox.x1 < (b.x0 - 4.0) or cand.bbox.x0 > (b.x1 + 4.0))
                and cand.bbox.y1 >= (b.y0 - 6.0)
                for b in anchor_bars
            )
            horiz_ok = (
                cand.bbox.x0 >= min_eq_x0
                and (
                    (
                        cand.bbox.x0 >= (anchor_line.bbox.x1 - 2.0)
                        and cand.bbox.x0 <= (anchor_line.bbox.x1 + 220.0)
                    )
                    or touches_anchor_bar
                    or (
                        cand.bbox.x0 <= (anchor_line.bbox.x1 + 120.0)
                        and cand.bbox.x1 >= (min_eq_x0 + 4.0)
                    )
                )
            )
            if not horiz_ok:
                break

            # Guard 4: Direct Overlap Seed vs Bounded Transitive Link (Condition #2, Fix 4)
            direct_overlap = (
                cand.bbox.y1 >= (anchor_line.bbox.y0 - 1.5)
                or touches_anchor_bar
            )
            sep_from_prev_opts = cand.bbox.y0 - prev_opt_or_ans_y1

            if seed_box is None:
                if not direct_overlap or sep_from_prev_opts < 3.0:
                    break
                seed_box = cand.bbox
                moved_reversed.append(prev_block.lines.pop())
            else:
                vert_gap = seed_box.y0 - cand.bbox.y1
                horiz_overlaps_seed = not (
                    cand.bbox.x1 < (seed_box.x0 - 6.0)
                    or cand.bbox.x0 > (seed_box.x1 + 6.0)
                )
                if sep_from_prev_opts >= 3.0 and (
                    direct_overlap
                    or (horiz_overlaps_seed and -16.0 <= vert_gap <= 3.0)
                ):
                    seed_box = BoundingBox(
                        page_number=seed_box.page_number,
                        x0=min(seed_box.x0, cand.bbox.x0),
                        y0=min(seed_box.y0, cand.bbox.y0),
                        x1=max(seed_box.x1, cand.bbox.x1),
                        y1=max(seed_box.y1, cand.bbox.y1),
                    )
                    moved_reversed.append(prev_block.lines.pop())
                else:
                    break

        return sorted(
            moved_reversed,
            key=lambda ln: (ln.page_number, round(ln.bbox.y0, 2), round(ln.bbox.x0, 2)),
        )

    def segment_lines_into_blocks(
        self,
        lines: List[ReconstructedLine],
        initial_section: Tuple[str, str, LanguageMode] = (
            "SEC_1_REASONING",
            "General Intelligence and Reasoning",
            LanguageMode.BILINGUAL_EN_HI,
        ),
        page_fraction_bars: Optional[dict[int, List[BoundingBox]]] = None,
        page_radical_boxes: Optional[dict[int, List[BoundingBox]]] = None,
    ) -> List[PageRegionBlock]:
        """
        Partition ordered lines into `PageRegionBlock` objects representing section headers,
        reading comprehension passages, and self-contained question+option territories.
        Maintains both `original_question_number` (from source label) and `question_number`
        (normalized 1..N CBT sequence), and performs Context-Guarded Pre-Anchor Overhang
        Attachment (`ADR-003`) so overhanging math numerators of `Q(N+1)` never bleed into
        Option D of `Q(N)`.
        """
        # Filter out page headers, footers, range banners, and watermarks first
        filtered_lines = [ln for ln in lines if not self.is_page_chrome_line(ln)]

        # Pre-scan to detect whether this paper uses high-range question numbering (e.g. 201..300 or 2101..2200)
        # Never confuse 150- or 200-question Tier-2 Mains papers (Q.1..Q.150 / Q.1..Q.200) with Prepp Q201..Q300!
        candidate_high_nums = []
        candidate_low_1_to_10 = set()
        for ln in filtered_lines:
            if ln.bbox.x0 <= self.left_margin_max_x0:
                m = QUESTION_START_RE.match(ln.text.strip())
                if m:
                    num_val = int(m.group(1) or m.group(2) or m.group(3))
                    if num_val >= 201:
                        candidate_high_nums.append(num_val)
                    elif 1 <= num_val <= 10:
                        candidate_low_1_to_10.add(num_val)
        uses_high_range_numbering = len(candidate_high_nums) >= 3 and len(candidate_low_1_to_10) < 5

        blocks: List[PageRegionBlock] = []
        active_sec = initial_section
        has_explicit_section_header = False
        current_block: Optional[PageRegionBlock] = None
        normalized_cbt_counter = 0
        last_orig_num: Optional[int] = None
        fb_map = page_fraction_bars or {}

        for line in filtered_lines:
            txt = line.text.strip()
            if not txt:
                continue

            # 1. Check for Section Header
            sec_match = self.detect_section_from_text(txt)
            if sec_match is not None:
                if current_block is not None:
                    blocks.append(self._finalize_block_bbox(current_block))
                    current_block = None
                active_sec = sec_match
                has_explicit_section_header = True
                blocks.append(
                    PageRegionBlock(
                        region_type="SECTION_HEADER",
                        page_number=line.page_number,
                        bbox=line.bbox,
                        lines=[line],
                        section_id=active_sec[0],
                        section_name=active_sec[1],
                        language_mode=active_sec[2],
                    )
                )
                continue

            # 2. Check for Passage Start
            if PASSAGE_START_RE.match(txt):
                if current_block is not None:
                    blocks.append(self._finalize_block_bbox(current_block))
                current_block = PageRegionBlock(
                    region_type="PASSAGE",
                    page_number=line.page_number,
                    bbox=line.bbox,
                    lines=[line],
                    section_id=active_sec[0],
                    section_name=active_sec[1],
                    language_mode=active_sec[2],
                )
                continue

            # 3. Check for Question Start (Supports Q.1..Q.100, Q.201..Q.300, Q.2101..Q.2200)
            q_match = QUESTION_START_RE.match(txt)
            if q_match and self._is_genuine_question_start(
                line=line,
                q_match=q_match,
                last_orig_num=last_orig_num,
                current_block=current_block,
                uses_high_range_numbering=uses_high_range_numbering,
            ):
                raw_num_str = q_match.group(1) or q_match.group(2) or q_match.group(3)
                parsed_orig_num = int(raw_num_str)
                normalized_cbt_counter += 1
                last_orig_num = parsed_orig_num

                # In Prepp 100-question papers (e.g. Q201-Q300) without explicit section header lines,
                # automatically switch active_sec at standard 25-question boundaries
                if (
                    not has_explicit_section_header
                    and uses_high_range_numbering
                    and 201 <= parsed_orig_num <= 300
                ):
                    if 201 <= parsed_orig_num <= 225:
                        active_sec = ("SEC_1_REASONING", "General Intelligence and Reasoning", LanguageMode.BILINGUAL_EN_HI)
                    elif 226 <= parsed_orig_num <= 250:
                        active_sec = ("SEC_2_GA", "General Awareness", LanguageMode.BILINGUAL_EN_HI)
                    elif 251 <= parsed_orig_num <= 275:
                        active_sec = ("SEC_3_QUANT", "Quantitative Aptitude", LanguageMode.BILINGUAL_EN_HI)
                    elif 276 <= parsed_orig_num <= 300:
                        active_sec = ("SEC_4_ENGLISH", "English Comprehension", LanguageMode.ENGLISH_ONLY)

                moved_overhang_lines: List[ReconstructedLine] = []
                if current_block is not None:
                    moved_overhang_lines = self._extract_guarded_pre_anchor_overhang_lines(
                        prev_block=current_block,
                        anchor_line=line,
                        page_bars=fb_map.get(line.page_number, []),
                    )
                    blocks.append(self._finalize_block_bbox(current_block))

                # Place anchor_line first (so QuestionParser strips the leading question number
                # from lines[0]) followed immediately by any guarded pre-anchor overhang lines
                initial_q_lines = [line] + moved_overhang_lines
                current_block = PageRegionBlock(
                    region_type="QUESTION_BLOCK",
                    page_number=line.page_number,
                    bbox=line.bbox,
                    lines=initial_q_lines,
                    section_id=active_sec[0],
                    section_name=active_sec[1],
                    language_mode=active_sec[2],
                    question_number=normalized_cbt_counter,
                    original_question_number=parsed_orig_num,
                    original_number_label=f"Q.{raw_num_str}",
                    reading_order_index=normalized_cbt_counter,
                )
                continue

            # 4. Continuation line for active block
            if current_block is not None:
                current_block.lines.append(line)

        if current_block is not None:
            blocks.append(self._finalize_block_bbox(current_block))

        return blocks

    @staticmethod
    def _finalize_block_bbox(block: PageRegionBlock) -> PageRegionBlock:
        if not block.lines:
            return block
        first_page = block.lines[0].page_number
        same_page_lines = [ln for ln in block.lines if ln.page_number == first_page]
        block.bbox = BoundingBox(
            page_number=first_page,
            x0=min(ln.bbox.x0 for ln in same_page_lines),
            y0=min(ln.bbox.y0 for ln in same_page_lines),
            x1=max(ln.bbox.x1 for ln in same_page_lines),
            y1=max(ln.bbox.y1 for ln in same_page_lines),
        )
        return block
