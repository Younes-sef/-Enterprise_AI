import time
from typing import Optional
from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from ragflow.config import settings
from ragflow.core.models import TokenTelemetry
from ragflow.interfaces.contracts import LLMClient


class GeminiLLMClient(LLMClient):
    """Google Gemini LLM client featuring Tenacity exponential backoff and token telemetry."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
    ):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model_name = model_name or settings.LLM_MODEL_NAME
        self.temperature = (
            temperature if temperature is not None else settings.LLM_TEMPERATURE
        )

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please provide it in your .env or pass it explicitly."
            )

        self.client = genai.Client(api_key=self.api_key)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1.0, max=10.0),
        retry=retry_if_exception_type(Exception),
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

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            system_instruction=system_instruction,
        )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=config,
        )

        latency_ms = (time.perf_counter() - start_time) * 1000

        # Extract token usage telemetry safely
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        if response.usage_metadata:
            prompt_tokens = response.usage_metadata.prompt_token_count or 0
            completion_tokens = response.usage_metadata.candidates_token_count or 0
            total_tokens = response.usage_metadata.total_token_count or 0

        telemetry = TokenTelemetry(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 2),
        )

        text = response.text or ""
        return text, telemetry
