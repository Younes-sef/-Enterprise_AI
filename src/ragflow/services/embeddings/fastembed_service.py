from typing import List, Sequence
from fastembed import TextEmbedding
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter
from ragflow.config import settings
from ragflow.interfaces.contracts import EmbeddingService


class FastEmbedService(EmbeddingService):
    """Local embedding service powered by FastEmbed (ONNX runtime) with Tenacity retry resilience."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        # Lazy model load on first call
        self._model: TextEmbedding | None = None

    @property
    def model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1.0, max=10.0),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Batch compute embeddings with retry resilience.
        
        Args:
            texts: List of text strings.
            
        Returns:
            List[List[float]]: List of float embedding vectors.
        """
        if not texts:
            return []
        
        embeddings_generator = self.model.embed(list(texts))
        return [vec.tolist() for vec in embeddings_generator]

    def embed_query(self, query: str) -> List[float]:
        """Compute embedding vector for a single query."""
        results = self.embed_batch([query])
        return results[0]
