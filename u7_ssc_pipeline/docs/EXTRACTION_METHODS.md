# Extraction Methods & Pilot Regression Solutions

This document details how `u7_ssc_pipeline` handles Text-Based, Scanned, Image-Only, and Hybrid SSC CGL PDFs, including the specific engineering fixes for the **01 October 2026 Tier-1 Shift 1** pilot issues.

---

## 1. PDF Classification Matrix (`core/pdf_classifier.py`)

| Category | Detection Rule | Primary Strategy | Fallback Strategy |
| :--- | :--- | :--- | :--- |
| `TEXT_BASED` | `char_count >= 25`, low image coverage, no KaTeX fonts, `< 150` vector paths | `pymupdf_spans` | `pdfplumber_layout` |
| `HYBRID` (KaTeX) | `char_count >= 25` and font names matching `katex`, `cmmi`, `cmsy`, `cmex`, `math` | `vector_math_reconstructor` | `gemini_vision_assisted` |
| `HYBRID` (Visual/Vector) | `char_count >= 25` and (`image_coverage >= 0.20` or `vector_drawing_count >= 150`) | `hybrid_text_and_ocr` | `diagram_extractor_vector_clustering` |
| `SCANNED` | `char_count < 25`, `image_count >= 1`, `image_coverage >= 0.65` | `ocr_auto` | `gemini_vision_assisted` |
| `IMAGE_ONLY` | `char_count < 25` and raster/vector graphics present | `ocr_auto` | `gemini_vision_assisted` |

---

## 2. Engineering Solutions for Known 01 Oct 2026 Pilot Issues

### A. Detached KaTeX / Vector Mathematical Expressions (`core/math_extractor.py`)
- **Problem**: SSC response sheets generated from web views using KaTeX split exponents (`x²`), subscripts, and degree circles (`60°`) into separate micro-spans with smaller font sizes (`<= 0.82 * median_size`) and vertical baseline offsets (`>= 1.8 pt`).
- **Solution**: `MathExtractor.reconstruct_spans_with_math()` inspects the vertical midpoint delta between adjacent spans and converts raised/lowered spans directly into Unicode superscripts (`⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿˣʸ`) and subscripts (`₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎`).
- **Zero-LaTeX Normalization**: `MathExtractor.normalize_math_to_unicode()` converts any `\frac{a}{b}`, `\sqrt{x}`, `\times`, `\div`, `\angle`, `\triangle`, `\pi`, `\theta` into pure Unicode without simplifying algebraic expressions.

### B. Matrix Diagrams (`core/diagram_extractor.py`)
- **Problem**: Reasoning matrix questions are often drawn as 16–30 individual vector rectangles/lines rather than an embedded raster image, causing image-only extractors to miss the matrix grid.
- **Solution**: `DiagramExtractor.cluster_vector_drawings()` clusters adjacent vector paths within a `12.0 pt` margin and flags clusters containing `>= 16` segments with aspect ratio `0.45..2.4` as `is_matrix_diagram=True`, rendering a dedicated region crop linked to the question.

### C. Option Crops (`core/diagram_extractor.py`)
- **Problem**: Tight bounding-box crops around visual options (mirror images, paper folding, embedded figures) clipped outer strokes and arrowheads.
- **Solution**: `DiagramExtractor.pad_option_crop_bbox()` expands every option crop bounding box by `6.0 pt` in all four directions (clamped safely to page dimensions).

### D. Multi-Line Option Boundaries (`core/option_parser.py`)
- **Problem**: Single-line regular expressions truncated options that wrapped across 2–3 lines or stacked English and Hindi lines vertically.
- **Solution**: `OptionParser.split_question_and_options()` uses a stateful option accumulator (`current_opt_id`) that validates sequential transitions (`A -> B -> C -> D`) and appends all intermediate continuation lines to the active option before splitting bilingual text.

### E. Rich Formatting & Vector Underlines (`core/rich_text_detector.py`)
- **Problem**: Underlined words in English Comprehension (e.g., synonym/antonym of an underlined word in a sentence) were drawn as thin vector horizontal lines beneath the text baseline rather than font underline flags.
- **Solution**: `RichTextDetector.detect_vector_underlines_on_spans()` intersects horizontal vector segments with span bottom edges (`y1 ± 4.0 pt`) and emits U7 Flutter-compatible markers (`[underline:word]`, `[bold:word]`, `/strike/`) while strictly prohibiting HTML `<u>` tags.
