import time
from typing import Iterator, Optional
from ragflow.core.models import TokenTelemetry
from ragflow.interfaces.contracts import LLMClient


class MockLLMClient(LLMClient):
    """Deterministic Mock LLM Client for testing, offline execution, and evaluation."""

    def __init__(self, canned_answer: Optional[str] = None):
        self.canned_answer = canned_answer
        self.generated_prompts: list[str] = []

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
    ) -> tuple[str, TokenTelemetry]:
        self.generated_prompts.append(prompt)
        start = time.perf_counter()

        # Simple deterministic synthesis for tests
        if self.canned_answer:
            answer = self.canned_answer
        else:
            answer = (
                "Based on the provided documents, the system operates with strict "
                "grounding and verifiable citations."
            )

        latency = (time.perf_counter() - start) * 1000
        prompt_tokens = len(prompt.split())
        completion_tokens = len(answer.split())

        telemetry = TokenTelemetry(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(latency, 2),
        )
        return answer, telemetry

    def generate_stream(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
    ) -> Iterator[tuple[Optional[str], Optional[TokenTelemetry]]]:
        """Yield word-level text deltas followed by a final telemetry chunk."""
        answer, telemetry = self.generate(prompt=prompt, system_instruction=system_instruction)
        words = answer.split(" ")
        for idx, word in enumerate(words):
            delta = word if idx == len(words) - 1 else f"{word} "
            yield delta, None
        yield None, telemetry
