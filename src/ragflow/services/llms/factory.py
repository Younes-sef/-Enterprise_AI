from typing import Optional
from ragflow.config import settings
from ragflow.interfaces.contracts import LLMClient
from ragflow.services.llms.mock_llm import MockLLMClient


def get_llm_client(provider: Optional[str] = None) -> LLMClient:
    """Factory creating configured LLM client based on environment settings."""
    selected_provider = (provider or settings.LLM_PROVIDER).lower()

    if selected_provider == "gemini":
        from ragflow.services.llms.gemini_client import GeminiLLMClient
        return GeminiLLMClient()
    elif selected_provider == "mock":
        return MockLLMClient()
    else:
        raise ValueError(
            f"Unsupported LLM provider '{selected_provider}'. Allowed: ['gemini', 'mock']"
        )
