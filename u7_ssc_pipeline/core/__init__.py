"""
U7 Academy SSC CGL PDF-to-CBT Automation Pipeline
Core Extraction, Parsing, Verification & Quality Control Package (`core/__init__.py`)
"""

from .answer_key_verifier import AnswerKeyVerifier
from .diagram_extractor import DiagramExtractor
from .hybrid_router import (
    HybridExtractionRouter,
    HybridRouteType,
    QuestionRoutingDecision,
)
from .layout_analyzer import LayoutAnalyzer, PageRegionBlock
from .math_extractor import MathExtractor
from .ocr_engine import ModularOCREngine, OCRCapabilityReport, OCRLineResult
from .option_parser import OptionParser
from .passage_parser import PassageParser
from .pdf_classifier import PDFClassifier
from .pdf_loader import PDFLoader, compute_file_sha256
from .quality_gate import ZeroToleranceQualityGate
from .question_parser import QuestionParser
from .report_generator import ReportGenerator
from .rich_text_detector import RichTextDetector
from .sanitizer_formatter import SanitizerFormatter
from .self_correction_engine import SelfCorrectionEngine
from .source_verification_engine import SourceVerificationEngine
from .text_extractor import TextExtractor

__all__ = [
    "AnswerKeyVerifier",
    "DiagramExtractor",
    "HybridExtractionRouter",
    "HybridRouteType",
    "LayoutAnalyzer",
    "MathExtractor",
    "ModularOCREngine",
    "OCRCapabilityReport",
    "OCRLineResult",
    "OptionParser",
    "PDFClassifier",
    "PDFLoader",
    "PageRegionBlock",
    "PassageParser",
    "QuestionParser",
    "QuestionRoutingDecision",
    "ReportGenerator",
    "RichTextDetector",
    "SanitizerFormatter",
    "SelfCorrectionEngine",
    "SourceVerificationEngine",
    "TextExtractor",
    "ZeroToleranceQualityGate",
    "compute_file_sha256",
]
