"""
Modular OCR Adapter & Capability Detection Engine (`core/ocr_engine.py`)
Does NOT assume Tesseract, RapidOCR, or any other OCR engine is pre-installed.
Detects available local OCR engines at runtime and degrades gracefully by flagging
unprocessed image regions for the review queue or selective Gemini Vision processing.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from config import PipelineConfig
from models.extracted_question import BoundingBox

logger = logging.getLogger("u7_ssc_pipeline.core.ocr_engine")


@dataclass
class OCRCapabilityReport:
    """Runtime inspection report of installed OCR engines on the host machine."""

    rapidocr_available: bool = False
    pytesseract_available: bool = False
    tesseract_binary_found: bool = False
    tesseract_languages: List[str] = field(default_factory=list)
    active_engine: str = "none"
    diagnostic_notes: List[str] = field(default_factory=list)

    @property
    def has_any_ocr(self) -> bool:
        return self.active_engine != "none"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["has_any_ocr"] = self.has_any_ocr
        return data


@dataclass
class OCRLineResult:
    """Single line of OCR output with confidence score and page coordinates."""

    text: str
    confidence: float
    bbox: BoundingBox
    engine_used: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox.to_dict(),
            "engine_used": self.engine_used,
        }


class ModularOCREngine:
    """
    Modular OCR adapter supporting RapidOCR (ONNX CPU), Tesseract (eng+hin),
    or custom injected OCR callables for testing.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        custom_ocr_callable: Optional[Callable[[bytes, int], List[OCRLineResult]]] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self._custom_ocr_callable = custom_ocr_callable
        self._rapidocr_instance: Any = None
        self.capabilities = self.detect_capabilities()

    def detect_capabilities(self) -> OCRCapabilityReport:
        """Probe the current Python environment for approved CPU-friendly OCR engines."""
        report = OCRCapabilityReport()

        if self._custom_ocr_callable is not None:
            report.active_engine = "custom_injected"
            report.diagnostic_notes.append("Using custom injected OCR adapter.")
            return report

        # 1. Check RapidOCR (CPU ONNXRuntime)
        try:
            import rapidocr_onnxruntime  # noqa: F401  # type: ignore
            report.rapidocr_available = True
        except ImportError:
            report.diagnostic_notes.append(
                "rapidocr_onnxruntime not installed (optional CPU OCR engine)."
            )

        # 2. Check pytesseract + tesseract binary
        try:
            import pytesseract  # type: ignore
            report.pytesseract_available = True
            tess_bin = shutil.which("tesseract")
            if tess_bin:
                report.tesseract_binary_found = True
                try:
                    report.tesseract_languages = pytesseract.get_languages(config="")
                except Exception as exc:
                    report.diagnostic_notes.append(
                        f"Could not query tesseract languages: {exc}"
                    )
            else:
                report.diagnostic_notes.append(
                    "pytesseract package found, but 'tesseract' executable not on PATH."
                )
        except ImportError:
            report.diagnostic_notes.append(
                "pytesseract not installed (optional OCR engine)."
            )

        pref = self.config.quality.preferred_ocr_engine.lower()
        if pref == "rapidocr" and report.rapidocr_available:
            report.active_engine = "rapidocr"
        elif (
            pref == "tesseract"
            and report.pytesseract_available
            and report.tesseract_binary_found
        ):
            report.active_engine = "tesseract"
        elif pref == "auto":
            if report.rapidocr_available:
                report.active_engine = "rapidocr"
            elif report.pytesseract_available and report.tesseract_binary_found:
                report.active_engine = "tesseract"
            else:
                report.active_engine = "none"
        else:
            report.active_engine = "none"

        return report

    def run_ocr_on_png_bytes(
        self,
        image_bytes: bytes,
        page_number: int = 1,
        region_offset: Tuple[float, float] = (0.0, 0.0),
    ) -> List[OCRLineResult]:
        """
        Execute OCR on a rendered page or cropped region image.
        If no local OCR engine is installed, returns an empty list and logs a clear notice
        so the pipeline can place the item in NEEDS_REVIEW or invoke selective Gemini Vision.
        """
        if not image_bytes:
            return []

        if self._custom_ocr_callable is not None:
            return self._custom_ocr_callable(image_bytes, page_number)

        if self.capabilities.active_engine == "rapidocr":
            return self._run_rapidocr(image_bytes, page_number, region_offset)

        if self.capabilities.active_engine == "tesseract":
            return self._run_tesseract(image_bytes, page_number, region_offset)

        logger.warning(
            "No local OCR engine is installed (active_engine='none'). "
            "Page %d requires OCR; routing to review queue / selective AI verification.",
            page_number,
        )
        return []

    def _run_rapidocr(
        self,
        image_bytes: bytes,
        page_number: int,
        region_offset: Tuple[float, float],
    ) -> List[OCRLineResult]:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        if self._rapidocr_instance is None:
            self._rapidocr_instance = RapidOCR()

        result, _ = self._rapidocr_instance(image_bytes)
        lines: List[OCRLineResult] = []
        if not result:
            return lines

        ox, oy = region_offset
        for item in result:
            box_pts, text_val, conf = item[0], str(item[1]), float(item[2])
            xs = [float(pt[0]) for pt in box_pts]
            ys = [float(pt[1]) for pt in box_pts]
            bbox = BoundingBox(
                page_number=page_number,
                x0=min(xs) + ox,
                y0=min(ys) + oy,
                x1=max(xs) + ox,
                y1=max(ys) + oy,
            )
            lines.append(
                OCRLineResult(
                    text=text_val.strip(),
                    confidence=conf,
                    bbox=bbox,
                    engine_used="rapidocr",
                )
            )
        return lines

    def _run_tesseract(
        self,
        image_bytes: bytes,
        page_number: int,
        region_offset: Tuple[float, float],
    ) -> List[OCRLineResult]:
        import io
        from PIL import Image  # type: ignore
        import pytesseract  # type: ignore

        img = Image.open(io.BytesIO(image_bytes))
        langs = "eng+hin" if "hin" in self.capabilities.tesseract_languages else "eng"
        data = pytesseract.image_to_data(
            img, lang=langs, output_type=pytesseract.Output.DICT
        )

        ox, oy = region_offset
        grouped: Dict[Tuple[int, int, int], List[int]] = {}
        n_boxes = len(data.get("text", []))
        for i in range(n_boxes):
            txt = str(data["text"][i]).strip()
            conf = float(data["conf"][i])
            if not txt or conf < 0:
                continue
            key = (
                int(data["block_num"][i]),
                int(data["par_num"][i]),
                int(data["line_num"][i]),
            )
            grouped.setdefault(key, []).append(i)

        results: List[OCRLineResult] = []
        for indices in grouped.values():
            words = [str(data["text"][i]).strip() for i in indices]
            confs = [float(data["conf"][i]) / 100.0 for i in indices]
            x0 = min(float(data["left"][i]) for i in indices) + ox
            y0 = min(float(data["top"][i]) for i in indices) + oy
            x1 = max(float(data["left"][i] + data["width"][i]) for i in indices) + ox
            y1 = max(float(data["top"][i] + data["height"][i]) for i in indices) + oy
            results.append(
                OCRLineResult(
                    text=" ".join(words),
                    confidence=sum(confs) / max(1, len(confs)),
                    bbox=BoundingBox(
                        page_number=page_number, x0=x0, y0=y0, x1=x1, y1=y1
                    ),
                    engine_used="tesseract",
                )
            )
        return results
