"""
Google Gemini API Model Capability Detector (`ai/model_capability_detector.py`)
Important distinction:
The internal model selected inside Google AI Studio UI is NOT automatically available
to standalone Python scripts. Standalone scripts use the public Google GenAI SDK (`google-genai`)
and standard Gemini API model identifiers (such as `gemini-2.5-flash` or `gemini-2.5-pro`)
configured via `U7_GEMINI_MODEL`.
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
    configured_model_id: str = "gemini-2.5-flash"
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
        for codename in self.NON_PUBLIC_INTERNAL_CODENAMES:
            if codename in model_lower:
                warnings.append(
                    f"Configured model '{ai_cfg.model_id}' references an internal AI Studio codename "
                    f"('{codename}') that may not be accessible via standalone public Gemini API keys. "
                    "Use a supported public API model ID such as 'gemini-2.5-flash'."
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
        )

        return ModelCapabilityReport(
            sdk_installed=sdk_installed,
            api_key_configured=ai_cfg.is_configured,
            ai_enabled=ai_cfg.enable_ai,
            configured_model_id=ai_cfg.model_id,
            supports_vision_input=True,
            supports_structured_json=True,
            is_ready_for_calls=is_ready,
            warnings=warnings,
        )
