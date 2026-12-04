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
                    if not text_val:
                        continue
                    raw_bbox = raw_span.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    font_name = str(raw_span.get("font", ""))
                    font_size = float(raw_span.get("size", 10.0))
                    flags = int(raw_span.get("flags", 0))

                    # PyMuPDF font flags: bit 0 = superscript (1), bit 1 = italic (2), bit 4 = bold (16)
                    # Also detect Prepp custom bold/italic-bold Type3 fonts:
                    # Type3 (379/399/409/420/470/485/807/825/836/838 0 R) where flags == 0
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
                        and ("type3" in font_name.lower() or "0 r" in font_name.lower() or "t3" in font_name.lower())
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

                    bbox = BoundingBox(
                        page_number=page_number,
                        x0=float(raw_bbox[0]),
                        y0=float(raw_bbox[1]),
                        x1=float(raw_bbox[2]),
                        y1=float(raw_bbox[3]),
                    )
                    spans.append(
                        RichTextSpan(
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
                        )
                    )
        return spans
