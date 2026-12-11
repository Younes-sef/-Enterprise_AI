from ragflow.config import settings
from ragflow.core.models import RAGResponse, TokenTelemetry
from ragflow.interfaces.contracts import EmbeddingService, LLMClient, VectorStore
from ragflow.pipelines._shared import (
    GROUNDING_SYSTEM_PROMPT,
    NO_EVIDENCE_ANSWER,
    build_grounded_context,
)

__all__ = [
    "GROUNDING_SYSTEM_PROMPT",
    "NO_EVIDENCE_ANSWER",
    "RAGQueryPipeline",
    "build_grounded_context",
]
from ragflow.services.embeddings.fastembed_service import FastEmbedService
from ragflow.services.llms.factory import get_llm_client
from ragflow.services.vector_stores.qdrant_store import QdrantLocalStore


class RAGQueryPipeline:
    """End-to-end RAG query pipeline featuring the Evidence Gate and strict grounding."""

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        llm_client: LLMClient | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ):
        self.embedder = embedder or FastEmbedService()
        self.vector_store = vector_store or QdrantLocalStore()
        self.llm_client = llm_client if llm_client is not None else get_llm_client()
        self.top_k = top_k or settings.DEFAULT_TOP_K
        self.score_threshold = (
            score_threshold if score_threshold is not None else settings.SCORE_THRESHOLD
        )

    def query(self, user_query: str) -> RAGResponse:
        """Execute RAG query with evidence gating and citation tracking."""
        query_vector = self.embedder.embed_query(user_query)

        retrieval_results = self.vector_store.search(
            query_vector=query_vector,
            top_k=self.top_k,
            score_threshold=0.0,
        )

        scores = [r.similarity_score for r in retrieval_results]
        valid_results = [r for r in retrieval_results if r.similarity_score >= self.score_threshold]

        if not valid_results:
            return RAGResponse(
                query=user_query,
                answer=NO_EVIDENCE_ANSWER,
                citations=[],
                context_used=[],
                retrieval_scores=scores,
                telemetry=TokenTelemetry(latency_ms=0.0),
                evidence_found=False,
            )

        formatted_context, citations, context_used = build_grounded_context(valid_results)
        system_instruction = GROUNDING_SYSTEM_PROMPT.format(context_blocks=formatted_context)
        prompt = f"Question: {user_query}\nAnswer:"

        answer, telemetry = self.llm_client.generate(
            prompt=prompt,
            system_instruction=system_instruction,
        )

        return RAGResponse(
            query=user_query,
            answer=answer,
            citations=citations,
            context_used=context_used,
            retrieval_scores=scores,
            telemetry=telemetry,
            evidence_found=True,
        )
