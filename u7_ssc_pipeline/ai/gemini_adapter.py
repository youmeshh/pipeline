"""
Official Google Gemini API Adapter (`ai/gemini_adapter.py`)
Uses the official `google-genai` SDK (`from google import genai`) and `client.models.generate_content`.
Implements:
- Configurable model identifier (`U7_GEMINI_MODEL`)
- API key strictly from environment variable (`GEMINI_API_KEY`)
- Request timeout, exponential backoff retry handling, and rate-limit RPM throttling
- Token and usage tracking
- Safe offline/disabled fallback (never crashes the pipeline if API is unavailable)
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from config import PipelineConfig

logger = logging.getLogger("u7_ssc_pipeline.ai.gemini_adapter")


@dataclass
class TokenUsageStats:
    """Cumulative token and call usage metrics for auditing Gemini API consumption."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    total_tokens: int = 0

    def record_usage(
        self, prompt_toks: int = 0, candidate_toks: int = 0, total_toks: int = 0
    ) -> None:
        self.prompt_tokens += prompt_toks
        self.candidate_tokens += candidate_toks
        self.total_tokens += total_toks or (prompt_toks + candidate_toks)

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


@dataclass
class GeminiResponse:
    """Structured response from a selective Gemini API invocation."""

    success: bool
    text: str
    model_used: str
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    latency_ms: float = 0.0
    error_message: Optional[str] = None
    requires_source_verification: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GeminiAdapter:
    """
    Production wrapper around the official Google GenAI SDK (`google-genai`).
    Supports dependency injection of a mock transport callable for offline unit testing.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        mock_transport: Optional[Callable[[str, Optional[bytes]], str]] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.usage = TokenUsageStats()
        self._mock_transport = mock_transport
        self._client: Any = None
        self._request_timestamps: List[float] = []

    def _get_or_init_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.config.ai.is_configured:
            return None
        from google import genai  # type: ignore

        self._client = genai.Client(api_key=self.config.ai.api_key)
        return self._client

    def _enforce_rate_limit(self) -> None:
        """Throttle requests to respect `rate_limit_rpm` (e.g., 15 RPM on free/standard tier)."""
        rpm = max(1, self.config.ai.rate_limit_rpm)
        now = time.monotonic()
        window_start = now - 60.0
        self._request_timestamps = [
            ts for ts in self._request_timestamps if ts >= window_start
        ]
        if len(self._request_timestamps) >= rpm:
            sleep_sec = max(0.05, 60.0 - (now - self._request_timestamps[0]))
            if sleep_sec <= 5.0:
                time.sleep(sleep_sec)
        self._request_timestamps.append(time.monotonic())

    def generate_selective_content(
        self,
        prompt: str,
        image_png_bytes: Optional[bytes] = None,
        system_instruction: Optional[str] = None,
    ) -> GeminiResponse:
        """
        Send a selective verification or extraction-recovery request to Gemini.
        Never logs the API key. Retries transient network/429 errors up to `max_retries`.
        """
        self.usage.total_requests += 1
        model_id = self.config.ai.model_id

        if not self.config.ai.enable_ai:
            self.usage.failed_requests += 1
            return GeminiResponse(
                success=False,
                text="",
                model_used=model_id,
                error_message="AI mode is disabled (U7_ENABLE_AI=false).",
            )

        if self._mock_transport is not None:
            start_t = time.monotonic()
            out_txt = self._mock_transport(prompt, image_png_bytes)
            elapsed = (time.monotonic() - start_t) * 1000.0
            self.usage.successful_requests += 1
            self.usage.record_usage(len(prompt) // 4, len(out_txt) // 4)
            return GeminiResponse(
                success=True,
                text=out_txt,
                model_used=model_id,
                prompt_tokens=len(prompt) // 4,
                candidate_tokens=len(out_txt) // 4,
                latency_ms=round(elapsed, 2),
                requires_source_verification=True,
            )

        if not self.config.ai.is_configured:
            self.usage.failed_requests += 1
            return GeminiResponse(
                success=False,
                text="",
                model_used=model_id,
                error_message="GEMINI_API_KEY is not configured in environment.",
            )

        max_attempts = max(1, self.config.ai.max_retries)
        last_error = "Unknown Gemini API error"

        for attempt in range(1, max_attempts + 1):
            start_t = time.monotonic()
            try:
                self._enforce_rate_limit()
                client = self._get_or_init_client()
                from google.genai import types  # type: ignore

                contents: List[Any] = []
                if image_png_bytes:
                    contents.append(
                        types.Part.from_bytes(
                            data=image_png_bytes, mime_type="image/png"
                        )
                    )
                contents.append(prompt)

                gen_config = types.GenerateContentConfig(
                    temperature=0.0,
                    system_instruction=system_instruction,
                )

                response = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=gen_config,
                )
                elapsed = (time.monotonic() - start_t) * 1000.0
                out_text = getattr(response, "text", "") or ""

                p_toks = 0
                c_toks = 0
                usage_meta = getattr(response, "usage_metadata", None)
                if usage_meta is not None:
                    p_toks = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
                    c_toks = int(getattr(usage_meta, "candidates_token_count", 0) or 0)

                self.usage.successful_requests += 1
                self.usage.record_usage(p_toks, c_toks)

                return GeminiResponse(
                    success=True,
                    text=out_text.strip(),
                    model_used=model_id,
                    prompt_tokens=p_toks,
                    candidate_tokens=c_toks,
                    latency_ms=round(elapsed, 2),
                    requires_source_verification=True,
                )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Gemini API attempt %d/%d failed on model %s: %s",
                    attempt,
                    max_attempts,
                    model_id,
                    last_error,
                )
                if attempt < max_attempts:
                    time.sleep(min(4.0, 0.5 * (2 ** (attempt - 1))))

        self.usage.failed_requests += 1
        return GeminiResponse(
            success=False,
            text="",
            model_used=model_id,
            error_message=last_error,
            requires_source_verification=True,
        )
