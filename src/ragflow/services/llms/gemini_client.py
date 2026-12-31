import time
from typing import Iterator, Optional
from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from ragflow.config import settings
from ragflow.core.models import TokenTelemetry
from ragflow.interfaces.contracts import LLMClient


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    """Retry only transient rate-limit, timeout, network, or 5xx server errors."""
    msg = str(exc).upper()
    non_retryable = (
        "400",
        "401",
        "403",
        "404",
        "INVALID_ARGUMENT",
        "PERMISSION_DENIED",
        "UNAUTHENTICATED",
        "NOT_FOUND",
    )
    if any(token in msg for token in non_retryable):
        return False
    retryable = (
        "429",
        "500",
        "502",
        "503",
        "504",
        "RESOURCE_EXHAUSTED",
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
        "TIMEOUT",
        "CONNECTION",
    )
    return any(token in msg for token in retryable) or isinstance(
        exc, (TimeoutError, ConnectionError)
    )


class GeminiLLMClient(LLMClient):
    """Google Gemini LLM client featuring Tenacity exponential backoff and token telemetry."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        thinking_budget: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model_name = model_name or settings.LLM_MODEL_NAME
        self.temperature = (
            temperature if temperature is not None else settings.LLM_TEMPERATURE
        )
        self.thinking_budget = (
            thinking_budget
            if thinking_budget is not None
            else settings.LLM_THINKING_BUDGET
        )
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else settings.LLM_TIMEOUT_SECONDS
        )
        self._thinking_config_supported = True

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please provide it in your .env or pass it explicitly."
            )

        timeout_ms = (
            max(1000, int(round(self.timeout_seconds * 1000)))
            if self.timeout_seconds and self.timeout_seconds > 0
            else None
        )
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=timeout_ms) if timeout_ms else None,
        )

    def _build_config(
        self,
        system_instruction: Optional[str],
        *,
        include_thinking: bool,
    ) -> types.GenerateContentConfig:
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            system_instruction=system_instruction,
        )
        if include_thinking:
            config.thinking_config = types.ThinkingConfig(
                thinking_budget=self.thinking_budget
            )
        return config

    @staticmethod
    def _is_thinking_unsupported_error(exc: Exception) -> bool:
        msg = str(exc).upper()
        return "400" in msg or "INVALID_ARGUMENT" in msg or "THINKING" in msg

    @staticmethod
    def _extract_telemetry(usage_metadata: object, latency_ms: float) -> TokenTelemetry:
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        if usage_metadata is not None:
            prompt_tokens = getattr(usage_metadata, "prompt_token_count", None) or 0
            completion_tokens = getattr(usage_metadata, "candidates_token_count", None) or 0
            total_tokens = getattr(usage_metadata, "total_token_count", None) or 0
        return TokenTelemetry(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 2),
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1.0, max=10.0),
        retry=retry_if_exception(_is_retryable_gemini_error),
        reraise=True,
    )
    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
    ) -> tuple[str, TokenTelemetry]:
        """Execute grounded generation against Gemini with retry resilience.
        
        Args:
            prompt: User question or formatted prompt.
            system_instruction: System prompt enforcing ground truth citations.
            
        Returns:
            tuple[str, TokenTelemetry]: Generated response text and usage metrics.
        """
        start_time = time.perf_counter()

        use_thinking_cfg = (
            self.thinking_budget is not None
            and self.thinking_budget >= 0
            and self._thinking_config_supported
        )
        config = self._build_config(system_instruction, include_thinking=use_thinking_cfg)

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            # Non-thinking flash-lite variants reject thinking_config with 400 INVALID_ARGUMENT.
            if use_thinking_cfg and self._is_thinking_unsupported_error(exc):
                self._thinking_config_supported = False
                fallback_config = self._build_config(system_instruction, include_thinking=False)
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=fallback_config,
                )
            else:
                raise

        latency_ms = (time.perf_counter() - start_time) * 1000
        telemetry = self._extract_telemetry(response.usage_metadata, latency_ms)
        text = response.text or ""
        return text, telemetry

    def generate_stream(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
    ) -> Iterator[tuple[Optional[str], Optional[TokenTelemetry]]]:
        """Stream grounded response deltas from Gemini followed by final TokenTelemetry."""
        start_time = time.perf_counter()
        use_thinking_cfg = (
            self.thinking_budget is not None
            and self.thinking_budget >= 0
            and self._thinking_config_supported
        )
        config = self._build_config(system_instruction, include_thinking=use_thinking_cfg)

        yielded_any = False
        last_usage = None
        try:
            stream = self.client.models.generate_content_stream(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
            for chunk in stream:
                usage = getattr(chunk, "usage_metadata", None)
                if usage is not None:
                    last_usage = usage
                delta = getattr(chunk, "text", None) or ""
                if delta:
                    yielded_any = True
                    yield delta, None
        except Exception as exc:
            if not yielded_any and use_thinking_cfg and self._is_thinking_unsupported_error(exc):
                self._thinking_config_supported = False
                fallback_config = self._build_config(system_instruction, include_thinking=False)
                stream = self.client.models.generate_content_stream(
                    model=self.model_name,
                    contents=prompt,
                    config=fallback_config,
                )
                for chunk in stream:
                    usage = getattr(chunk, "usage_metadata", None)
                    if usage is not None:
                        last_usage = usage
                    delta = getattr(chunk, "text", None) or ""
                    if delta:
                        yield delta, None
            else:
                raise

        latency_ms = (time.perf_counter() - start_time) * 1000
        yield None, self._extract_telemetry(last_usage, latency_ms)
