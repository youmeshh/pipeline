"""
U7 Academy SSC CGL PDF-to-CBT Automation Pipeline
Configuration Management Module (`config.py`)

Designed for Python 3.10+ on Windows 10 (64-bit, 4 CPU cores, ~7.8 GB RAM, No GPU).
Reads configuration strictly from environment variables (with safe defaults for unit tests)
and never hardcodes secret API keys or forces unauthorized disk writes.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


def _load_dotenv_if_available() -> None:
    """Safely load a local .env file if python-dotenv is installed."""
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv()
    except ImportError:
        pass


_load_dotenv_if_available()


def _env_bool(key: str, default: bool) -> bool:
    val = os.environ.get(key)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_int(key: str, default: int) -> int:
    val = os.environ.get(key)
    if val is None:
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    val = os.environ.get(key)
    if val is None:
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


@dataclass
class ResourceConfig:
    """Hardware and memory budget settings tuned for 4 Cores / ~7.8 GB RAM / No GPU."""

    max_workers: int = field(default_factory=lambda: _env_int("U7_MAX_WORKERS", 2))
    max_memory_mb: int = field(default_factory=lambda: _env_int("U7_MAX_MEMORY_MB", 5500))
    page_batch_size: int = field(default_factory=lambda: _env_int("U7_PAGE_BATCH_SIZE", 5))
    render_dpi: int = field(default_factory=lambda: _env_int("U7_RENDER_DPI", 200))
    default_render_dpi: int = field(default_factory=lambda: _env_int("U7_DEFAULT_RENDER_DPI", 180))
    high_res_crop_dpi: int = field(default_factory=lambda: _env_int("U7_HIGH_RES_CROP_DPI", 300))
    enable_gc_per_page: bool = True

    def validate(self) -> None:
        if self.max_workers < 1:
            self.max_workers = 1
        elif self.max_workers > 4:
            # Cap workers on 4-core CPU with 7.8 GB RAM to prevent OOM
            self.max_workers = 4
        if self.render_dpi < 72:
            self.render_dpi = 72
        elif self.render_dpi > 300:
            self.render_dpi = 300


@dataclass
class AIConfig:
    """Google Gemini API configuration with AI-First Hybrid routing, caching, cost tracking, and safe offline mode."""

    api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY") or None
    )
    model_id: str = field(
        default_factory=lambda: os.environ.get("U7_GEMINI_MODEL", "gemini-3.8-flash")
    )
    fallback_model_id: str = field(
        default_factory=lambda: os.environ.get("U7_GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")
    )
    enable_ai: bool = field(
        default_factory=lambda: _env_bool("U7_ENABLE_AI", True)
    )
    timeout_seconds: int = field(
        default_factory=lambda: _env_int("U7_AI_TIMEOUT_SECONDS", 45)
    )
    max_retries: int = field(
        default_factory=lambda: _env_int("U7_AI_MAX_RETRIES", 3)
    )
    rate_limit_rpm: int = field(
        default_factory=lambda: _env_int("U7_AI_RATE_LIMIT_RPM", 15)
    )
    enable_response_cache: bool = field(
        default_factory=lambda: _env_bool("U7_AI_ENABLE_CACHE", True)
    )
    cost_per_1m_input_usd: float = field(
        default_factory=lambda: _env_float("U7_AI_COST_PER_1M_INPUT_USD", 0.15)
    )
    cost_per_1m_output_usd: float = field(
        default_factory=lambda: _env_float("U7_AI_COST_PER_1M_OUTPUT_USD", 0.60)
    )

    @property
    def is_configured(self) -> bool:
        """Return True only if AI is enabled and a real API key is provided."""
        if not self.enable_ai or not self.api_key:
            return False
        placeholder_keys = {
            "YOUR_GEMINI_API_KEY_HERE",
            "MY_GEMINI_API_KEY",
            "",
        }
        return self.api_key.strip() not in placeholder_keys

    def masked_api_key(self) -> str:
        """Return a safe masked representation of the API key for logging."""
        if not self.api_key or not self.is_configured:
            return "<NOT_CONFIGURED>"
        key = self.api_key.strip()
        if len(key) <= 8:
            return "****"
        return f"{key[:4]}...{key[-4:]}"


@dataclass
class QualityPolicyConfig:
    """Zero-Tolerance Quality Control and U7 Academy CBT formatting constraints."""

    max_question_length: int = 20000
    max_option_length: int = 1000
    max_explanation_length: int = 5000
    # Configurable option count bounds (default 2..6 to avoid universal 4-option hardcoding,
    # while supporting exact option count validation against source evidence)
    min_options_per_question: int = field(
        default_factory=lambda: _env_int("U7_MIN_OPTIONS_PER_QUESTION", 2)
    )
    max_options_per_question: int = field(
        default_factory=lambda: _env_int("U7_MAX_OPTIONS_PER_QUESTION", 6)
    )
    allow_multiple_correct_answers: bool = field(
        default_factory=lambda: _env_bool("U7_ALLOW_MULTIPLE_CORRECT", False)
    )
    require_verified_answer_key_for_ready: bool = field(
        default_factory=lambda: _env_bool("U7_REQUIRE_VERIFIED_ANSWER_KEY", True)
    )
    strict_hindi_null_for_english_section: bool = field(
        default_factory=lambda: _env_bool("U7_STRICT_HINDI_NULL_Q76_100", True)
    )
    require_100_percent_verified_for_ready: bool = field(
        default_factory=lambda: _env_bool("U7_REQUIRE_100_PERCENT_VERIFIED", True)
    )
    max_correction_attempts: int = field(
        default_factory=lambda: _env_int("U7_MAX_CORRECTION_ATTEMPTS", 3)
    )
    min_ocr_confidence: float = field(
        default_factory=lambda: _env_float("U7_MIN_OCR_CONFIDENCE", 0.82)
    )
    preferred_ocr_engine: str = field(
        default_factory=lambda: os.environ.get("U7_PREFERRED_OCR_ENGINE", "auto")
    )
    forbid_latex_tokens: List[str] = field(
        default_factory=lambda: [
            r"\frac",
            r"\sqrt",
            r"\times",
            r"\div",
            r"\pm",
            r"\leq",
            r"\geq",
            r"\neq",
            r"\alpha",
            r"\beta",
            r"\theta",
            r"\pi",
            r"\angle",
            r"\triangle",
            r"\cong",
            r"\sim",
            r"\infty",
            r"\sum",
            r"\int",
            r"\begin{",
            r"\end{",
            "$$",
        ]
    )
    forbid_html_tags: List[str] = field(
        default_factory=lambda: [
            "<u>",
            "</u>",
            "<b>",
            "</b>",
            "<i>",
            "</i>",
            "<s>",
            "</s>",
            "<strike>",
            "</strike>",
            "<span",
            "</span>",
        ]
    )


@dataclass
class PathConfig:
    """
    Filesystem path configuration with Windows and POSIX cross-compatibility.
    Target Windows Integration Destination: D:\\SSC_PYQ_PDFs\\pyq_pipeline\\
    """

    source_pdf_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("U7_SOURCE_PDF_DIR", "./workspace/source_pdfs")
        )
    )
    working_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("U7_WORKING_DIR", "./workspace")
        )
    )
    output_cbt_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("U7_OUTPUT_CBT_DIR", "./workspace/cbt_output")
        )
    )
    reports_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("U7_REPORTS_DIR", "./workspace/reports")
        )
    )
    checkpoint_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("U7_CHECKPOINT_DIR", "./workspace/checkpoints")
        )
    )
    sqlite_db_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("U7_SQLITE_DB_PATH", "./workspace/database/u7_pipeline.db")
        )
    )

    def ensure_runtime_dirs(self) -> None:
        """Create working, output, report, checkpoint, and DB parent directories."""
        for directory in (
            self.working_dir,
            self.output_cbt_dir,
            self.reports_dir,
            self.checkpoint_dir,
            self.sqlite_db_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass
class SchemaAdapterConfig:
    """
    Configurable mapping for U7 Academy's authoritative FullTest.js backend schema
    (`src/models/FullTest.js`) and Flutter FormattedText widget (`lib/widget/formatted_text.dart`).
    - Flutter FormattedText supports ONLY `**bold**`, `__underline__`, and `~~strike~~`
      (`_delimiters = ['**', '__', '~~']`; `___+` = literal blank).
    - FullTest.js fields:
      • Option: `{ _id, text (max 1000), textHi (max 1000, default null), imageUrl (default null), isCorrect }`
      • Question: `{ _id, text (max 20000), textHi (max 20000, default null), imageUrl, section, sectionHi, type ('single'|'multiple'), options, explanation (max 5000), explanationHi (max 5000, default null), explanationImageUrl, order }`
      • Section metadata (`sections[]`, NO nested `questions`): `{ name, nameHi, order, durationMinutes, totalQuestions }`
    """

    backend_schema_verified: bool = field(
        default_factory=lambda: _env_bool("U7_BACKEND_SCHEMA_VERIFIED", False)
    )
    export_fulltest_schema_fields: bool = field(
        default_factory=lambda: _env_bool("U7_EXPORT_FULLTEST_SCHEMA", True)
    )
    root_questions_key: str = "questions"
    root_sections_key: str = "sections"
    root_metadata_key: str = "examMetadata"
    question_id_field: str = "questionId"
    question_number_field: str = "questionNumber"
    original_number_field: str = "originalQuestionNumber"
    original_label_field: str = "originalNumberLabel"
    section_id_field: str = "sectionId"
    section_name_field: str = "sectionName"
    text_en_field: str = "text"
    text_hi_field: str = "textHi"
    passage_en_field: str = "passageText"
    passage_hi_field: str = "passageTextHi"
    options_field: str = "options"
    option_id_field: str = "optionId"
    option_text_en_field: str = "text"
    option_text_hi_field: str = "textHi"
    option_image_url_field: str = "imageUrl"
    option_is_correct_field: str = "isCorrect"
    is_visual_field: str = "isVisual"
    svg_question_field: str = "svgQuestion"
    svg_options_field: str = "svgOptions"
    diagram_refs_field: str = "diagramReferences"
    explanation_en_field: str = "explanation"
    explanation_hi_field: str = "explanationHi"
    explanation_image_url_field: str = "explanationImageUrl"
    traceability_field: str = "sourceTrace"
    verification_status_field: str = "verificationStatus"

    # Formatting markers compatible with U7 Flutter FormattedText (`lib/widget/formatted_text.dart`).
    # Default is "SYMBOL_DELIMITED" (**text**, __text__, ~~text~~).
    flutter_format_style: str = field(
        default_factory=lambda: os.environ.get("U7_FLUTTER_FORMAT_STYLE", "SYMBOL_DELIMITED")
    )
    flutter_bold_marker: str = "**"
    flutter_underline_marker: str = "__"
    flutter_strike_prefix: str = "~~"
    flutter_strike_suffix: str = "~~"


@dataclass
class PipelineConfig:
    """Master configuration container for the U7 SSC CGL PDF-to-CBT Pipeline."""

    resources: ResourceConfig = field(default_factory=ResourceConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    quality: QualityPolicyConfig = field(default_factory=QualityPolicyConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    schema_adapter: SchemaAdapterConfig = field(default_factory=SchemaAdapterConfig)

    def __post_init__(self) -> None:
        self.resources.validate()

    def summary_dict(self) -> Dict[str, object]:
        """Return a safe dictionary summary of configuration (no raw API keys)."""
        return {
            "max_workers": self.resources.max_workers,
            "max_memory_mb": self.resources.max_memory_mb,
            "page_batch_size": self.resources.page_batch_size,
            "render_dpi": self.resources.render_dpi,
            "ai_enabled": self.ai.enable_ai,
            "ai_configured": self.ai.is_configured,
            "ai_model_id": self.ai.model_id,
            "ai_api_key_masked": self.ai.masked_api_key(),
            "preferred_ocr_engine": self.quality.preferred_ocr_engine,
            "min_ocr_confidence": self.quality.min_ocr_confidence,
            "max_correction_attempts": self.quality.max_correction_attempts,
            "strict_hindi_null_for_english_section": (
                self.quality.strict_hindi_null_for_english_section
            ),
            "require_100_percent_verified_for_ready": (
                self.quality.require_100_percent_verified_for_ready
            ),
        }


def configure_structured_logger(
    name: str = "u7_ssc_pipeline", level: int = logging.INFO
) -> logging.Logger:
    """Configure a structured logger that never leaks sensitive tokens."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
