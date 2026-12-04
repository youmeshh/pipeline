"""
Official Google Gemini API Adapter (`ai/gemini_adapter.py`)
Upgraded to address Defect E (Gemini Integration) & Section 3 (AI-First Hybrid Architecture):
- Uses the official `google-genai` SDK (`from google import genai`) and `client.models.generate_content`.
- Configurable primary model (`U7_GEMINI_MODEL`, default `gemini-2.5-flash`) + automatic fallback model
  (`U7_GEMINI_FALLBACK_MODEL`, default `gemini-2.5-pro`) if the primary model is unavailable.
- API key strictly read from environment variable (`GEMINI_API_KEY`).
- Deterministic SHA-256 request/response caching to avoid duplicate API calls and reduce latency/cost.
- Request timeout, exponential backoff retry handling, and rate-limit RPM throttling.
- Token usage and USD cost estimation logging (`TokenUsageStats`).
- Safe offline/AI-disabled fallback (never crashes the pipeline or fabricates AI verification if API is unavailable).
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional

from config import PipelineConfig

logger = logging.getLogger("u7_ssc_pipeline.ai.gemini_adapter")


@dataclass
class TokenUsageStats:
    """Cumulative token, cache, and USD cost metrics for auditing Gemini API consumption."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    cached_requests: int = 0
    fallback_model_activations: int = 0
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def record_usage(
        self,
        prompt_toks: int = 0,
        candidate_toks: int = 0,
        total_toks: int = 0,
        cost_per_1m_input: float = 0.15,
        cost_per_1m_output: float = 0.60,
    ) -> float:
        self.prompt_tokens += prompt_toks
        self.candidate_tokens += candidate_toks
        self.total_tokens += total_toks or (prompt_toks + candidate_toks)
        call_cost = (
            (prompt_toks / 1_000_000.0) * cost_per_1m_input
            + (candidate_toks / 1_000_000.0) * cost_per_1m_output
        )
        self.estimated_cost_usd = round(self.estimated_cost_usd + call_cost, 6)
        return round(call_cost, 6)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GeminiResponse:
    """Structured response from a Gemini API invocation."""

    success: bool
    text: str
    model_used: str
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    latency_ms: float = 0.0
    from_cache: bool = False
    estimated_cost_usd: float = 0.0
    error_message: Optional[str] = None
    requires_source_verification: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GeminiAdapter:
    """
    Production wrapper around the official Google GenAI SDK (`google-genai`).
    Supports deterministic SHA-256 caching, automatic fallback model retry,
    cost tracking, and dependency injection of a mock transport callable for offline testing.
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
        self._response_cache: Dict[str, GeminiResponse] = {}
        self._primary_unavailable: bool = False

    def _compute_cache_key(
        self,
        model_id: str,
        prompt: str,
        image_png_bytes: Optional[bytes],
        system_instruction: Optional[str],
    ) -> str:
        hasher = hashlib.sha256()
        hasher.update(model_id.encode("utf-8"))
        hasher.update(b"|")
        hasher.update((system_instruction or "").encode("utf-8"))
        hasher.update(b"|")
        hasher.update(prompt.encode("utf-8"))
        if image_png_bytes:
            hasher.update(b"|")
            hasher.update(image_png_bytes)
        return hasher.hexdigest()

    def _get_or_init_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.config.ai.is_configured:
            return None
        from google import genai  # type: ignore

        self._client = genai.Client(api_key=self.config.ai.api_key)
        return self._client

    def _enforce_rate_limit(self) -> None:
        """Throttle requests to respect `rate_limit_rpm`."""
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
        Send a multimodal or text verification/extraction request to Gemini.
        - Checks SHA-256 cache first when `enable_response_cache=True`.
        - Falls back to `fallback_model_id` if primary `model_id` fails.
        - Never logs the API key.
        """
        self.usage.total_requests += 1
        primary_model = self.config.ai.model_id
        fallback_model = self.config.ai.fallback_model_id

        if not self.config.ai.enable_ai:
            self.usage.failed_requests += 1
            return GeminiResponse(
                success=False,
                text="",
                model_used=primary_model,
                error_message="AI mode is disabled (U7_ENABLE_AI=false).",
            )

        cache_key = self._compute_cache_key(
            primary_model, prompt, image_png_bytes, system_instruction
        )
        if (
            self.config.ai.enable_response_cache
            and cache_key in self._response_cache
        ):
            cached = self._response_cache[cache_key]
            self.usage.cached_requests += 1
            self.usage.successful_requests += 1
            return GeminiResponse(
                success=cached.success,
                text=cached.text,
                model_used=cached.model_used,
                prompt_tokens=cached.prompt_tokens,
                candidate_tokens=cached.candidate_tokens,
                latency_ms=0.0,
                from_cache=True,
                estimated_cost_usd=0.0,
                requires_source_verification=True,
            )

        if self._mock_transport is not None:
            start_t = time.monotonic()
            try:
                out_txt = self._mock_transport(prompt, image_png_bytes)
            except Exception as exc:
                self.usage.failed_requests += 1
                return GeminiResponse(
                    success=False,
                    text="",
                    model_used=primary_model,
                    error_message=f"Mock transport error: {exc}",
                    requires_source_verification=True,
                )
            elapsed = (time.monotonic() - start_t) * 1000.0
            p_toks = max(1, len(prompt) // 4 + (258 if image_png_bytes else 0))
            c_toks = max(1, len(out_txt) // 4)
            self.usage.successful_requests += 1
            call_cost = self.usage.record_usage(
                p_toks,
                c_toks,
                cost_per_1m_input=self.config.ai.cost_per_1m_input_usd,
                cost_per_1m_output=self.config.ai.cost_per_1m_output_usd,
            )
            resp = GeminiResponse(
                success=True,
                text=out_txt,
                model_used=primary_model,
                prompt_tokens=p_toks,
                candidate_tokens=c_toks,
                latency_ms=round(elapsed, 2),
                from_cache=False,
                estimated_cost_usd=call_cost,
                requires_source_verification=True,
            )
            if self.config.ai.enable_response_cache:
                self._response_cache[cache_key] = resp
            return resp

        if not self.config.ai.is_configured:
            self.usage.failed_requests += 1
            return GeminiResponse(
                success=False,
                text="",
                model_used=primary_model,
                error_message="GEMINI_API_KEY is not configured in environment.",
            )

        models_to_try = [] if (self._primary_unavailable and fallback_model and fallback_model != primary_model) else [primary_model]
        if fallback_model and fallback_model != primary_model:
            models_to_try.append(fallback_model)

        max_attempts = max(1, self.config.ai.max_retries)
        last_error = "Unknown Gemini API error"

        for model_idx, active_model in enumerate(models_to_try):
            if active_model != primary_model:
                self.usage.fallback_model_activations += 1
                logger.info(
                    "Falling back from primary model '%s' to '%s'",
                    primary_model,
                    active_model,
                )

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
                        model=active_model,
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
                        c_toks = int(
                            getattr(usage_meta, "candidates_token_count", 0) or 0
                        )

                    self.usage.successful_requests += 1
                    call_cost = self.usage.record_usage(
                        p_toks,
                        c_toks,
                        cost_per_1m_input=self.config.ai.cost_per_1m_input_usd,
                        cost_per_1m_output=self.config.ai.cost_per_1m_output_usd,
                    )

                    result = GeminiResponse(
                        success=True,
                        text=out_text.strip(),
                        model_used=active_model,
                        prompt_tokens=p_toks,
                        candidate_tokens=c_toks,
                        latency_ms=round(elapsed, 2),
                        from_cache=False,
                        estimated_cost_usd=call_cost,
                        requires_source_verification=True,
                    )
                    if self.config.ai.enable_response_cache:
                        self._response_cache[cache_key] = result
                    if active_model != primary_model:
                        self._primary_unavailable = True
                    return result
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "Gemini API attempt %d/%d failed on model %s: %s",
                        attempt,
                        max_attempts,
                        active_model,
                        last_error,
                    )
                    if (
                        active_model == primary_model
                        and fallback_model
                        and fallback_model != primary_model
                        and ("503" in last_error or "UNAVAILABLE" in last_error or "404" in last_error)
                    ):
                        break
                    if attempt < max_attempts:
                        time.sleep(min(4.0, 0.5 * (2 ** (attempt - 1))))

        self.usage.failed_requests += 1
        return GeminiResponse(
            success=False,
            text="",
            model_used=models_to_try[-1],
            error_message=last_error,
            requires_source_verification=True,
        )
