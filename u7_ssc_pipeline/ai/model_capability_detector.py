"""
Google Gemini API Model Capability Detector (`ai/model_capability_detector.py`)
Validates public Gemini API model identifiers, fallback model configuration,
response caching, and SDK availability.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from config import PipelineConfig


@dataclass
class ModelCapabilityReport:
    """Result of probing the configured Gemini API model and SDK environment."""

    sdk_installed: bool = False
    api_key_configured: bool = False
    ai_enabled: bool = True
    configured_model_id: str = "gemini-3.8-flash"
    fallback_model_id: str = "gemini-3.6-flash"
    verified_public_model: bool = True
    response_cache_enabled: bool = True
    supports_vision_input: bool = True
    supports_structured_json: bool = True
    is_ready_for_calls: bool = False
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelCapabilityDetector:
    """
    Validates that the `google-genai` SDK is available, checks whether `GEMINI_API_KEY`
    is configured, and ensures no non-public internal names (like Hydrogen/Neon/Carbon/Argon)
    are mistakenly hardcoded for standalone API calls.
    """

    NON_PUBLIC_INTERNAL_CODENAMES = (
        "hydrogen",
        "neon",
        "carbon",
        "argon",
    )

    SUPPORTED_PUBLIC_MODEL_PREFIXES = (
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3-flash",
        "gemini-3.1-pro",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.0-flash",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
    )

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()

    def inspect_capabilities(self) -> ModelCapabilityReport:
        ai_cfg = self.config.ai
        warnings: List[str] = []

        sdk_installed = False
        try:
            from google import genai  # noqa: F401  # type: ignore

            sdk_installed = True
        except ImportError:
            warnings.append(
                "google-genai package is not installed in the current Python environment."
            )

        model_lower = ai_cfg.model_id.lower()
        verified_public = True
        for codename in self.NON_PUBLIC_INTERNAL_CODENAMES:
            if codename in model_lower:
                verified_public = False
                warnings.append(
                    f"Configured model '{ai_cfg.model_id}' references an internal AI Studio codename "
                    f"('{codename}') that may not be accessible via standalone public Gemini API keys. "
                    f"Fallback model '{ai_cfg.fallback_model_id}' will be used if unavailable."
                )

        if not any(model_lower.startswith(p) for p in self.SUPPORTED_PUBLIC_MODEL_PREFIXES):
            warnings.append(
                f"Configured model '{ai_cfg.model_id}' is not in the standard verified public Gemini model list; "
                f"fallback model '{ai_cfg.fallback_model_id}' is configured as backup."
            )

        if not ai_cfg.enable_ai:
            warnings.append("AI mode is explicitly disabled via U7_ENABLE_AI=false.")
        elif not ai_cfg.is_configured:
            warnings.append(
                "GEMINI_API_KEY is not configured. Pipeline will operate in 100% deterministic local mode "
                "and route unresolved ambiguous cases to NEEDS_REVIEW."
            )

        is_ready = (
            sdk_installed
            and ai_cfg.enable_ai
            and ai_cfg.is_configured
            and verified_public
        )

        return ModelCapabilityReport(
            sdk_installed=sdk_installed,
            api_key_configured=ai_cfg.is_configured,
            ai_enabled=ai_cfg.enable_ai,
            configured_model_id=ai_cfg.model_id,
            fallback_model_id=ai_cfg.fallback_model_id,
            verified_public_model=verified_public,
            response_cache_enabled=ai_cfg.enable_response_cache,
            supports_vision_input=True,
            supports_structured_json=True,
            is_ready_for_calls=is_ready,
            warnings=warnings,
        )
