"""
Resource-Safe PDF Loader (`core/pdf_loader.py`)
Supports PyMuPDF (`fitz`), `pdfplumber`, `pypdf`, and `pypdfium2` with graceful
capability detection, SHA-256 source hashing, page-level memory release, and
read-only protection (never mutates original PDFs).
"""

from __future__ import annotations

import gc
import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from config import PipelineConfig
from models.extracted_question import BoundingBox, RichTextSpan

logger = logging.getLogger("u7_ssc_pipeline.core.pdf_loader")


def compute_file_sha256(file_path: Path | str, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 hex digest of a file in streaming chunks (low RAM usage)."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Cannot compute SHA-256: file not found at {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def detect_pdf_backends() -> Dict[str, bool]:
    """Detect which PDF extraction libraries are installed in the active Python environment."""
    backends = {
        "pymupdf": False,
        "pdfplumber": False,
        "pypdf": False,
        "pypdfium2": False,
    }
    try:
        import fitz  # noqa: F401
        backends["pymupdf"] = True
    except ImportError:
        pass
    try:
        import pdfplumber  # noqa: F401
        backends["pdfplumber"] = True
    except ImportError:
        pass
    try:
        import pypdf  # noqa: F401
        backends["pypdf"] = True
    except ImportError:
        pass
    try:
        import pypdfium2  # noqa: F401
        backends["pypdfium2"] = True
    except ImportError:
        pass
    return backends


class PDFLoader:
    """
    Page-by-page, memory-controlled PDF reader.
    Designed for 4 CPU cores / ~7.8 GB RAM without keeping entire multi-hundred-page
    rendered bitmaps in memory simultaneously.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.backends = detect_pdf_backends()

    def inspect_file_header(self, file_path: Path | str) -> Tuple[str, int]:
        """
        Verify file exists, is a valid PDF (%PDF- header), and return (sha256, size_bytes).
        Never modifies the source file.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Source PDF does not exist: {path}")
        size_bytes = path.stat().st_size
        if size_bytes < 8:
            raise ValueError(f"Source PDF is empty or truncated ({size_bytes} bytes): {path}")

        with path.open("rb") as fh:
            header = fh.read(1024)
            if b"%PDF-" not in header:
                raise ValueError(f"File does not contain a valid %PDF- signature: {path}")

        sha256_hash = compute_file_sha256(path)
        return sha256_hash, size_bytes

    def iter_pages_pymupdf(self, file_path: Path | str) -> Iterator[Tuple[int, Any]]:
        """
        Yield (1-indexed page_number, fitz.Page) one page at a time, invoking
        garbage collection after each page when `enable_gc_per_page` is enabled.
        """
        if not self.backends["pymupdf"]:
            raise RuntimeError("PyMuPDF (fitz) is required for iter_pages_pymupdf.")
        import fitz  # type: ignore

        path = Path(file_path)
        doc = fitz.open(str(path))
        try:
            total = len(doc)
            for idx in range(total):
                page = doc.load_page(idx)
                yield idx + 1, page
                if self.config.resources.enable_gc_per_page and (idx + 1) % 5 == 0:
                    gc.collect()
        finally:
            doc.close()
            if self.config.resources.enable_gc_per_page:
                gc.collect()

    def extract_page_raw_dict(
        self, file_path: Path | str, page_number: int
    ) -> Dict[str, Any]:
        """
        Extract structured page dictionary for a single 1-indexed page using PyMuPDF
        or fallback to pdfplumber/pypdf if needed.
        """
        path = Path(file_path)
        if self.backends["pymupdf"]:
            import fitz  # type: ignore

            doc = fitz.open(str(path))
            try:
                if page_number < 1 or page_number > len(doc):
                    raise IndexError(
                        f"Page number {page_number} out of range (1..{len(doc)})"
                    )
                page = doc.load_page(page_number - 1)
                rect = page.rect
                text_dict = page.get_text("dict")
                try:
                    raw_dict = page.get_text("rawdict")
                except Exception:
                    raw_dict = None
                drawings = page.get_drawings()
                images = page.get_images(full=True)
                image_bboxes: List[Dict[str, Any]] = []
                for img_item in images:
                    xref = int(img_item[0])
                    try:
                        for r in page.get_image_rects(xref):
                            image_bboxes.append(
                                {
                                    "xref": xref,
                                    "bbox": (float(r.x0), float(r.y0), float(r.x1), float(r.y1)),
                                }
                            )
                    except Exception:
                        pass
                return {
                    "page_number": page_number,
                    "width": float(rect.width),
                    "height": float(rect.height),
                    "text_dict": text_dict,
                    "raw_dict": raw_dict,
                    "vector_drawing_count": len(drawings),
                    "drawings": drawings,
                    "image_list": images,
                    "image_bboxes": image_bboxes,
                    "backend": "pymupdf",
                }
            finally:
                doc.close()

        if self.backends["pdfplumber"]:
            import pdfplumber  # type: ignore

            with pdfplumber.open(str(path)) as pdf:
                if page_number < 1 or page_number > len(pdf.pages):
                    raise IndexError(
                        f"Page number {page_number} out of range (1..{len(pdf.pages)})"
                    )
                page = pdf.pages[page_number - 1]
                words = page.extract_words(extra_attrs=["fontname", "size"])
                return {
                    "page_number": page_number,
                    "width": float(page.width),
                    "height": float(page.height),
                    "words": words,
                    "vector_drawing_count": len(page.lines) + len(page.rects) + len(page.curves),
                    "image_list": page.images,
                    "backend": "pdfplumber",
                }

        raise RuntimeError(
            "No supported PDF backend (PyMuPDF or pdfplumber) is installed in this environment."
        )

    @staticmethod
    def clip_bbox_to_page(
        rect: Any,
        page_width: float,
        page_height: float,
        page_number: int = 1,
    ) -> Optional[BoundingBox]:
        """
        Clip a raw drawing or span rectangle `[x0, y0, x1, y1]` to `[0.0, 0.0, page_width, page_height]`.
        Never discards Bezier 'c' radical paths just because raw unclipped `rect.x1 > page_width`
        (e.g. Q60 radical paths where raw `rect.x1 ~ 3623-4220pt > 595.9pt`).
        """
        if rect is None:
            return None
        if isinstance(rect, BoundingBox):
            pg = rect.page_number if page_number == 1 else page_number
            raw_x0, raw_y0, raw_x1, raw_y1 = rect.x0, rect.y0, rect.x1, rect.y1
        elif hasattr(rect, "x0") and hasattr(rect, "y0") and hasattr(rect, "x1") and hasattr(rect, "y1"):
            pg = getattr(rect, "page_number", page_number) or page_number
            raw_x0, raw_y0, raw_x1, raw_y1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
        elif isinstance(rect, (tuple, list)) and len(rect) >= 4:
            pg = page_number
            raw_x0, raw_y0, raw_x1, raw_y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        else:
            return None

        pw = max(1.0, float(page_width))
        ph = max(1.0, float(page_height))
        cx0 = max(0.0, min(pw, raw_x0))
        cy0 = max(0.0, min(ph, raw_y0))
        cx1 = max(0.0, min(pw, raw_x1))
        cy1 = max(0.0, min(ph, raw_y1))
        if cx1 <= cx0 or cy1 <= cy0:
            return None
        return BoundingBox(page_number=pg, x0=cx0, y0=cy0, x1=cx1, y1=cy1)

    def render_page_region_png_bytes(
        self,
        file_path: Path | str,
        page_number: int,
        bbox: Optional[BoundingBox] = None,
        dpi: Optional[int] = None,
    ) -> bytes:
        """
        Render a full page or specific bounding-box region to PNG bytes at controlled DPI.
        Supports PyMuPDF (`fitz`) primary renderer and `pypdfium2` secondary renderer.
        """
        target_dpi = dpi or self.config.resources.render_dpi
        path = Path(file_path)

        if self.backends["pymupdf"]:
            import fitz  # type: ignore

            doc = fitz.open(str(path))
            try:
                page = doc.load_page(page_number - 1)
                clip = None
                if bbox is not None and bbox.is_valid():
                    clip = fitz.Rect(bbox.x0, bbox.y0, bbox.x1, bbox.y1)
                pix = page.get_pixmap(dpi=target_dpi, clip=clip, alpha=False)
                return pix.tobytes("png")
            finally:
                doc.close()

        if self.backends["pypdfium2"]:
            import io
            import pypdfium2 as pdfium  # type: ignore

            pdf = pdfium.PdfDocument(str(path))
            try:
                page = pdf[page_number - 1]
                scale = target_dpi / 72.0
                bitmap = page.render(scale=scale)
                pil_image = bitmap.to_pil()
                if bbox is not None and bbox.is_valid():
                    crop_box = (
                        int(bbox.x0 * scale),
                        int(bbox.y0 * scale),
                        int(bbox.x1 * scale),
                        int(bbox.y1 * scale),
                    )
                    pil_image = pil_image.crop(crop_box)
                buf = io.BytesIO()
                pil_image.save(buf, format="PNG")
                return buf.getvalue()
            finally:
                pdf.close()

        raise RuntimeError(
            "Neither PyMuPDF nor pypdfium2 is available to render page regions."
        )

    @staticmethod
    def _build_span_from_raw_fields(
        page_number: int,
        text_val: str,
        raw_bbox: Any,
        raw_span: Dict[str, Any],
    ) -> RichTextSpan:
        # Normalize non-breaking spaces (emitted by TrueType Devanagari embeddings) to ASCII space.
        text_val = text_val.replace("\u00a0", " ")
        font_name = str(raw_span.get("font", ""))
        font_size = float(raw_span.get("size", 10.0))
        flags = int(raw_span.get("flags", 0))

        is_prepp_type3_bold = bool(
            any(
                t3_id in font_name
                for t3_id in (
                    "379",
                    "399",
                    "409",
                    "420",
                    "470",
                    "485",
                    "807",
                    "825",
                    "836",
                    "838",
                )
            )
            and (
                "type3" in font_name.lower()
                or "0 r" in font_name.lower()
                or "t3" in font_name.lower()
            )
        )
        is_super = bool(flags & 1) or bool(raw_span.get("is_superscript", False))
        is_italic = bool(flags & 2) or ("italic" in font_name.lower())
        is_bold = (
            bool(flags & 16)
            or ("bold" in font_name.lower())
            or is_prepp_type3_bold
            or bool(raw_span.get("is_bold", False))
        )
        is_underlined = bool(raw_span.get("is_underlined", False))
        is_strike = bool(raw_span.get("is_strikethrough", False))
        is_sub = bool(raw_span.get("is_subscript", False))
        raw_color = raw_span.get("color")
        color_rgb: Optional[Tuple[int, int, int]] = None
        if isinstance(raw_color, int):
            color_rgb = (
                (raw_color >> 16) & 255,
                (raw_color >> 8) & 255,
                raw_color & 255,
            )

        bbox = BoundingBox(
            page_number=page_number,
            x0=float(raw_bbox[0]),
            y0=float(raw_bbox[1]),
            x1=float(raw_bbox[2]),
            y1=float(raw_bbox[3]),
        )
        return RichTextSpan(
            text=text_val,
            bbox=bbox,
            font_name=font_name,
            font_size=font_size,
            is_bold=is_bold,
            is_italic=is_italic,
            is_underlined=is_underlined,
            is_strikethrough=is_strike,
            is_superscript=is_super,
            is_subscript=is_sub,
            color_rgb=color_rgb,
        )

    @staticmethod
    def parse_spans_from_text_dict(
        page_number: int, text_dict: Dict[str, Any]
    ) -> List[RichTextSpan]:
        """
        Convert a PyMuPDF-compatible `get_text('dict')` structure into a flat list of
        `RichTextSpan` objects with font flags (bold, italic, superscript) and bounding boxes.
        Fully unit-testable with synthetic or real dictionaries.
        """
        spans: List[RichTextSpan] = []
        blocks = text_dict.get("blocks", [])
        for block in blocks:
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                for raw_span in line.get("spans", []):
                    text_val = raw_span.get("text", "")
                    if not text_val and "chars" in raw_span:
                        text_val = "".join(str(c.get("c", "")) for c in raw_span.get("chars", []))
                    if not text_val:
                        continue
                    raw_bbox = raw_span.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    spans.append(
                        PDFLoader._build_span_from_raw_fields(
                            page_number=page_number,
                            text_val=text_val,
                            raw_bbox=raw_bbox,
                            raw_span=raw_span,
                        )
                    )
        return spans

    @staticmethod
    def parse_spans_from_raw_dict(
        page_number: int, raw_dict: Dict[str, Any]
    ) -> List[RichTextSpan]:
        """
        Convert a PyMuPDF `get_text('rawdict')` structure into `RichTextSpan` objects,
        splitting any multi-word span `[s.x0, s.x1]` that horizontally encloses an inline
        span `other` (`other.x0 > s.x0 + 1.0` and `other.x1 < s.x1 - 1.0`) on the same
        vertical row (`|mid_y_diff| <= 6.0pt`) at internal whitespace character boundaries
        (`c["c"] == " "` or `next_char.x0 - prev_char.x1 >= 2.5pt`) surrounding `[other.x0, other.x1]`.
        Fixes Q74 HI ('तो k के संभावित मान क्या हैं?') and Q75 HI ('त्रिज्या r है', 'बीच d की दूरी')
        cleanly without fragmenting normal prose.
        """
        if not raw_dict or not isinstance(raw_dict, dict):
            return []

        raw_entries: List[Tuple[RichTextSpan, List[Dict[str, Any]], Dict[str, Any]]] = []
        for block in raw_dict.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                for raw_span in line.get("spans", []):
                    chars = raw_span.get("chars") or []
                    text_val = raw_span.get("text", "")
                    if not text_val and chars:
                        text_val = "".join(str(c.get("c", "")) for c in chars)
                    if not text_val:
                        continue
                    raw_bbox = raw_span.get("bbox")
                    if (not raw_bbox or len(raw_bbox) < 4) and chars:
                        cb = [c.get("bbox", (0.0, 0.0, 0.0, 0.0)) for c in chars if c.get("bbox")]
                        if cb:
                            raw_bbox = (
                                min( float(b[0]) for b in cb ),
                                min( float(b[1]) for b in cb ),
                                max( float(b[2]) for b in cb ),
                                max( float(b[3]) for b in cb ),
                            )
                    raw_bbox = raw_bbox or (0.0, 0.0, 0.0, 0.0)
                    sp_obj = PDFLoader._build_span_from_raw_fields(
                        page_number=page_number,
                        text_val=text_val,
                        raw_bbox=raw_bbox,
                        raw_span=raw_span,
                    )
                    raw_entries.append((sp_obj, chars, raw_span))

        if not raw_entries:
            return []

        # Pass 1: Split multi-token KaTeX glyph runs into per-token spans
        pass1_entries: List[Tuple[RichTextSpan, List[Dict[str, Any]], Dict[str, Any], bool]] = []
        for sp, chars, raw_span in raw_entries:
            is_katex_font = any(
                kw in sp.font_name.lower()
                for kw in ("katex", "cmmi", "cmsy", "cmex", "math")
            )
            if is_katex_font and chars and len(chars) >= 2:
                katex_tokens = PDFLoader._split_katex_span_into_tokens(
                    page_number=page_number,
                    parent_span=sp,
                    chars=chars,
                    raw_span=raw_span,
                )
                for kt in katex_tokens:
                    pass1_entries.append((kt, [], raw_span, True))
            else:
                pass1_entries.append((sp, chars, raw_span, is_katex_font))

        all_spans = [entry[0] for entry in pass1_entries]
        final_spans: List[RichTextSpan] = []

        # Pass 2: Split wide non-KaTeX prose/Devanagari spans around enclosed inline tokens
        for sp, chars, raw_span, is_katex_font in pass1_entries:
            if is_katex_font or not chars or len(chars) < 2:
                final_spans.append(sp)
                continue

            sp_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
            enclosed_others = [
                other
                for other in all_spans
                if other is not sp
                and other.text.strip()
                and abs(sp_mid_y - ((other.bbox.y0 + other.bbox.y1) / 2.0)) <= 6.0
                and (sp.bbox.x0 + 1.0) < ((other.bbox.x0 + other.bbox.x1) / 2.0) < (sp.bbox.x1 - 1.0)
                and other.bbox.width < (sp.bbox.width - 2.0)
            ]
            if not enclosed_others:
                final_spans.append(sp)
                continue

            enclosed_others.sort(key=lambda o: o.bbox.x0)
            slices = PDFLoader._split_span_chars_around_enclosed_spans(
                page_number=page_number,
                parent_span=sp,
                chars=chars,
                raw_span=raw_span,
                enclosed_others=enclosed_others,
            )
            final_spans.extend(slices)

        return final_spans

    @staticmethod
    def _split_katex_span_into_tokens(
        page_number: int,
        parent_span: RichTextSpan,
        chars: List[Dict[str, Any]],
        raw_span: Dict[str, Any],
    ) -> List[RichTextSpan]:
        """
        Split a multi-token KaTeX span (e.g. `'cosec   +   sec'`, `'2       2'`, `'θ       θ'`,
        `'(2.7)-(1.3)'`, `'3   3   2'`, or vertically offset `'−2'` on Q69 Opt A) into individual
        token spans at whitespace characters, horizontal inter-character gaps (`>= 1.8pt`),
        or vertical midpoint shifts (`abs(c_mid_y - prev_mid_y) >= 3.5pt`), assigning each token
        its exact per-char bbox.
        """
        tokens: List[List[Dict[str, Any]]] = []
        current: List[Dict[str, Any]] = []
        prev_x1: Optional[float] = None
        prev_mid_y: Optional[float] = None

        for ch_entry in chars:
            c_str = str(ch_entry.get("c", ""))
            if not c_str or c_str in ("\u200b", "\u200c", "\u200d", "\ufeff"):
                continue
            if c_str.isspace():
                if current:
                    tokens.append(current)
                    current = []
                prev_x1 = None
                prev_mid_y = None
                continue

            c_bbox = ch_entry.get("bbox")
            if c_bbox and len(c_bbox) >= 4:
                cx0, cy0, cx1, cy1 = (
                    float(c_bbox[0]),
                    float(c_bbox[1]),
                    float(c_bbox[2]),
                    float(c_bbox[3]),
                )
            else:
                cx0, cy0, cx1, cy1 = (
                    parent_span.bbox.x0,
                    parent_span.bbox.y0,
                    parent_span.bbox.x1,
                    parent_span.bbox.y1,
                )
            c_mid_y = (cy0 + cy1) / 2.0

            if current and (
                (prev_x1 is not None and (cx0 - prev_x1) >= 1.8)
                or (prev_mid_y is not None and abs(c_mid_y - prev_mid_y) >= 3.5)
            ):
                tokens.append(current)
                current = []

            current.append(ch_entry)
            prev_x1 = cx1
            prev_mid_y = c_mid_y

        if current:
            tokens.append(current)

        if not tokens:
            return []
        if len(tokens) == 1:
            tok_txt = "".join(str(c.get("c", "")) for c in tokens[0])
            if tok_txt == parent_span.text:
                return [parent_span]

        emitted: List[RichTextSpan] = []
        for tok_chars in tokens:
            tok_txt = "".join(str(c.get("c", "")) for c in tok_chars).strip()
            if not tok_txt:
                continue
            c_boxes = [c.get("bbox") for c in tok_chars if c.get("bbox") and len(c.get("bbox")) >= 4]
            if c_boxes:
                tx0 = min(float(b[0]) for b in c_boxes)
                ty0 = min(float(b[1]) for b in c_boxes)
                tx1 = max(float(b[2]) for b in c_boxes)
                ty1 = max(float(b[3]) for b in c_boxes)
            else:
                tx0, ty0, tx1, ty1 = (
                    parent_span.bbox.x0,
                    parent_span.bbox.y0,
                    parent_span.bbox.x1,
                    parent_span.bbox.y1,
                )
            emitted.append(
                PDFLoader._build_span_from_raw_fields(
                    page_number=page_number,
                    text_val=tok_txt,
                    raw_bbox=(tx0, ty0, max(tx0 + 0.5, tx1), ty1),
                    raw_span=raw_span,
                )
            )
        return emitted if emitted else [parent_span]

    @staticmethod
    def _split_span_chars_around_enclosed_spans(
        page_number: int,
        parent_span: RichTextSpan,
        chars: List[Dict[str, Any]],
        raw_span: Dict[str, Any],
        enclosed_others: List[RichTextSpan],
    ) -> List[RichTextSpan]:
        """
        Split `chars` of `parent_span` at whitespace (`c["c"] == " "`) or horizontal gap (`>= 2.5pt`)
        boundaries surrounding each enclosed span in `enclosed_others`.
        """
        remaining_chars = list(chars)
        emitted_slices: List[RichTextSpan] = []
        prepend_space_to_next = False
        last_enclosed_x0: Optional[float] = None

        for other in enclosed_others:
            if not remaining_chars:
                break
            ox0, ox1 = other.bbox.x0, other.bbox.x1
            omid = (ox0 + ox1) / 2.0

            # Identify candidate split points (whitespace runs or gaps >= 2.5pt between non-space chars)
            non_space_indices = [
                idx
                for idx, ch in enumerate(remaining_chars)
                if str(ch.get("c", "")).strip() != ""
            ]
            if len(non_space_indices) < 2:
                break

            best_split: Optional[Tuple[int, int]] = None  # (left_last_nonspace_idx, right_first_nonspace_idx)
            best_dist = float("inf")

            for k in range(len(non_space_indices) - 1):
                i_left = non_space_indices[k]
                i_right = non_space_indices[k + 1]
                b_left = remaining_chars[i_left].get("bbox", (0.0, 0.0, 0.0, 0.0))
                b_right = remaining_chars[i_right].get("bbox", (0.0, 0.0, 0.0, 0.0))
                lx1 = float(b_left[2])
                rx0 = float(b_right[0])
                l_mid = (float(b_left[0]) + lx1) / 2.0
                r_mid = (rx0 + float(b_right[2])) / 2.0

                has_space_char = (i_right - i_left) > 1 or any(
                    str(remaining_chars[m].get("c", "")).isspace()
                    for m in range(i_left + 1, i_right)
                )
                char_gap = rx0 - lx1
                if not has_space_char and char_gap < 2.5:
                    continue

                # Check if this whitespace boundary surrounds or sits nearest to `[ox0, ox1]`
                if l_mid <= omid + 2.0 and r_mid >= ox0 - 2.0:
                    boundary_mid = (lx1 + rx0) / 2.0
                    dist = abs(boundary_mid - omid)
                    if dist < best_dist:
                        best_dist = dist
                        best_split = (i_left, i_right)

            if best_split is None:
                continue

            i_left, i_right = best_split
            left_chars = remaining_chars[: i_left + 1]
            right_chars = remaining_chars[i_right:]

            left_txt = "".join(str(c.get("c", "")) for c in left_chars).strip()
            if left_txt:
                if prepend_space_to_next and not left_txt[0] in (",", ".", "?", "!", ":", ";", ")", "]", "।"):
                    left_txt = " " + left_txt
                if not left_txt.endswith(("(", "[")):
                    left_txt = left_txt + " "
                l_bboxes = [c.get("bbox") for c in left_chars if c.get("bbox")]
                lx0 = min(float(b[0]) for b in l_bboxes) if l_bboxes else parent_span.bbox.x0
                if last_enclosed_x0 is not None:
                    lx0 = max(lx0, last_enclosed_x0 + 0.05)
                ly0 = min(float(b[1]) for b in l_bboxes) if l_bboxes else parent_span.bbox.y0
                lx1 = max(float(b[2]) for b in l_bboxes) if l_bboxes else ox0 - 0.1
                lx1 = min(lx1, ox0 - 0.05) if ox0 > lx0 + 0.1 else lx1
                ly1 = max(float(b[3]) for b in l_bboxes) if l_bboxes else parent_span.bbox.y1
                emitted_slices.append(
                    PDFLoader._build_span_from_raw_fields(
                        page_number=page_number,
                        text_val=left_txt,
                        raw_bbox=(lx0, ly0, max(lx0 + 0.5, lx1), ly1),
                        raw_span=raw_span,
                    )
                )

            remaining_chars = right_chars
            prepend_space_to_next = True
            last_enclosed_x0 = ox0

        if not emitted_slices:
            return [parent_span]

        if remaining_chars:
            rem_txt = "".join(str(c.get("c", "")) for c in remaining_chars).strip()
            if rem_txt:
                if prepend_space_to_next and rem_txt[0] not in (",", ".", "?", "!", ":", ";", ")", "]", "।"):
                    rem_txt = " " + rem_txt
                r_bboxes = [c.get("bbox") for c in remaining_chars if c.get("bbox")]
                rx0 = min(float(b[0]) for b in r_bboxes) if r_bboxes else parent_span.bbox.x0
                if last_enclosed_x0 is not None:
                    rx0 = max(rx0, last_enclosed_x0 + 0.05)
                ry0 = min(float(b[1]) for b in r_bboxes) if r_bboxes else parent_span.bbox.y0
                rx1 = max(float(b[2]) for b in r_bboxes) if r_bboxes else parent_span.bbox.x1
                ry1 = max(float(b[3]) for b in r_bboxes) if r_bboxes else parent_span.bbox.y1
                emitted_slices.append(
                    PDFLoader._build_span_from_raw_fields(
                        page_number=page_number,
                        text_val=rem_txt,
                        raw_bbox=(rx0, ry0, max(rx0 + 0.5, rx1), ry1),
                        raw_span=raw_span,
                    )
                )

        return emitted_slices

    @staticmethod
    def split_spans_at_underline_boxes(
        page_number: int,
        spans: List[RichTextSpan],
        raw_dict: Dict[str, Any],
        horizontal_lines: List[BoundingBox],
        y_tolerance: float = 4.5,
    ) -> List[RichTextSpan]:
        """
        Split wide prose `RichTextSpan` objects around partial-width vector underlines or
        strikethrough lines using character bounding boxes from `raw_dict`, so `"RESILIENT"`
        inside a whole-line span gets underlined as `__RESILIENT__` instead of the entire sentence.
        """
        if not spans or not raw_dict or not horizontal_lines:
            return spans

        raw_char_spans: List[Tuple[str, Tuple[float, float, float, float], List[Dict[str, Any]]]] = []
        for block in raw_dict.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                for rs in line.get("spans", []):
                    chars = rs.get("chars") or []
                    if not chars:
                        continue
                    txt = (rs.get("text") or "".join(str(c.get("c", "")) for c in chars)).replace("\u00a0", " ")
                    rb = rs.get("bbox")
                    if not rb or len(rb) < 4:
                        c_boxes = [c.get("bbox") for c in chars if c.get("bbox") and len(c.get("bbox")) >= 4]
                        if not c_boxes:
                            continue
                        rb = (
                            min(float(b[0]) for b in c_boxes),
                            min(float(b[1]) for b in c_boxes),
                            max(float(b[2]) for b in c_boxes),
                            max(float(b[3]) for b in c_boxes),
                        )
                    raw_char_spans.append((txt, (float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3])), chars))

        result: List[RichTextSpan] = []
        for sp in spans:
            if not sp.text or sp.bbox.width < 12.0:
                result.append(sp)
                continue

            sp_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
            partial_lines: List[BoundingBox] = []
            for hl in horizontal_lines:
                if hl.page_number != page_number:
                    continue
                ox0 = max(sp.bbox.x0, hl.x0)
                ox1 = min(sp.bbox.x1, hl.x1)
                if (ox1 - ox0) < 4.0:
                    continue
                hl_y = (hl.y0 + hl.y1) / 2.0
                if not (abs(hl_y - sp.bbox.y1) <= y_tolerance or abs(hl_y - sp_mid_y) <= (sp.bbox.height * 0.25)):
                    continue
                if (hl.x0 > sp.bbox.x0 + 6.0 or hl.x1 < sp.bbox.x1 - 6.0) and hl.width < (sp.bbox.width * 0.85):
                    partial_lines.append(hl)

            if not partial_lines:
                result.append(sp)
                continue

            sp_norm = sp.text.strip()
            matched_chars: Optional[List[Dict[str, Any]]] = None
            for raw_txt, (rx0, ry0, rx1, ry1), chars in raw_char_spans:
                if abs(ry0 - sp.bbox.y0) <= 2.5 and abs(rx0 - sp.bbox.x0) <= 2.5 and sp_norm in raw_txt:
                    matched_chars = [
                        c
                        for c in chars
                        if c.get("bbox")
                        and len(c.get("bbox")) >= 4
                        and float(c["bbox"][2]) >= sp.bbox.x0 - 1.0
                        and float(c["bbox"][0]) <= sp.bbox.x1 + 1.0
                    ]
                    if len(matched_chars) >= 2:
                        break
            if not matched_chars:
                result.append(sp)
                continue

            char_tags: List[Tuple[Dict[str, Any], bool]] = []
            for ch in matched_chars:
                ch_str = str(ch.get("c", "")).replace("\u00a0", " ")
                cb = ch.get("bbox")
                cmid = (float(cb[0]) + float(cb[2])) / 2.0
                covered = (ch_str.strip() != "") and any((hl.x0 - 1.0) <= cmid <= (hl.x1 + 1.0) for hl in partial_lines)
                char_tags.append((ch, covered))

            # Preserve spaces strictly between two covered characters inside the same underlined phrase
            for idx_c in range(1, len(char_tags) - 1):
                ch_c, cov_c = char_tags[idx_c]
                if not cov_c and str(ch_c.get("c", "")).replace("\u00a0", " ").strip() == "":
                    if char_tags[idx_c - 1][1] and char_tags[idx_c + 1][1]:
                        cb = ch_c.get("bbox")
                        cmid = (float(cb[0]) + float(cb[2])) / 2.0
                        if any(hl.x0 <= cmid <= hl.x1 for hl in partial_lines):
                            char_tags[idx_c] = (ch_c, True)

            if not any(cov for _, cov in char_tags) or all(cov for c, cov in char_tags if str(c.get("c", "")).strip()):
                result.append(sp)
                continue

            runs: List[Tuple[bool, List[Dict[str, Any]]]] = []
            for ch, cov in char_tags:
                if runs and runs[-1][0] == cov:
                    runs[-1][1].append(ch)
                else:
                    runs.append((cov, [ch]))

            for cov, run_chars in runs:
                run_txt = "".join(str(c.get("c", "")).replace("\u00a0", " ") for c in run_chars)
                if not run_txt:
                    continue
                r_boxes = [c["bbox"] for c in run_chars]
                rx0 = min(float(b[0]) for b in r_boxes)
                ry0 = min(float(b[1]) for b in r_boxes)
                rx1 = max(float(b[2]) for b in r_boxes)
                ry1 = max(float(b[3]) for b in r_boxes)
                result.append(
                    RichTextSpan(
                        text=run_txt,
                        bbox=BoundingBox(
                            page_number=page_number,
                            x0=rx0,
                            y0=ry0,
                            x1=max(rx0 + 0.5, rx1),
                            y1=ry1,
                        ),
                        font_name=sp.font_name,
                        font_size=sp.font_size,
                        is_bold=sp.is_bold,
                        is_italic=sp.is_italic,
                        is_underlined=sp.is_underlined,
                        is_strikethrough=sp.is_strikethrough,
                        is_superscript=sp.is_superscript,
                        is_subscript=sp.is_subscript,
                    )
                )

        return result

