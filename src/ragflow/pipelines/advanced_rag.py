"""
Phase 03 — Advanced RAG Query Pipeline.

Combines the multi-stage HybridRetrievalEngine with strict citation grounding
and the calibrated Evidence Gate.
"""
from __future__ import annotations

import threading
import time
from typing import Optional

from loguru import logger

from ragflow.core.models import RAGResponse, TokenTelemetry
from ragflow.interfaces.contracts import LLMClient
from ragflow.pipelines._shared import (
    GROUNDING_SYSTEM_PROMPT,
    NO_EVIDENCE_ANSWER,
    build_grounded_context,
)
from ragflow.services.llms.factory import get_llm_client
from ragflow.services.retrieval.hybrid_engine import HybridRetrievalEngine, HybridRetrievalOutput


class AdvancedRAGPipeline:
    """
    Production-grade Phase 03 RAG Pipeline.

    Flow:
        Query -> HybridRetrievalEngine
          -> Evidence Gate:
             - If Rejected (Top logit < threshold): Short-circuits with zero LLM calls.
             - If Accepted (Top logit >= threshold): Builds grounded prompt with expanded context,
               queries LLM, and formats response with verified citations.
    """

    def __init__(
        self,
        retrieval_engine: Optional[HybridRetrievalEngine] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        self.retrieval_engine = retrieval_engine or HybridRetrievalEngine()
        self.llm_client = llm_client if llm_client is not None else get_llm_client()
        self._thread_local = threading.local()

    @property
    def last_retrieval_output(self) -> Optional[HybridRetrievalOutput]:
        """Thread-local retrieval telemetry from the latest query on the calling thread."""
        return getattr(self._thread_local, "retrieval_output", None)

    def query(self, user_query: str) -> RAGResponse:
        """
        Execute end-to-end RAG query with calibrated evidence gating and expanded context.
        """
        response, _ = self.query_with_details(user_query)
        return response

    def query_with_details(self, user_query: str) -> tuple[RAGResponse, HybridRetrievalOutput]:
        """
        Execute end-to-end RAG query and return both the RAGResponse and request-local
        HybridRetrievalOutput without cross-thread mutable telemetry races.
        """
        t0 = time.perf_counter()

        # Step 1: Hybrid Retrieval + Fusion + Re-ranking + Evidence Gate + Context Expansion
        retrieval_out: HybridRetrievalOutput = self.retrieval_engine.retrieve(user_query)
        self._thread_local.retrieval_output = retrieval_out

        # Step 2: Evidence Gate Short-Circuit Check
        if not retrieval_out.evidence_found or not retrieval_out.results:
            latency = (time.perf_counter() - t0) * 1000
            logger.info(
                f"AdvancedRAG: Fast Evidence Gate refusal for '{user_query[:50]}' "
                f"in {latency:.1f}ms (Top logit: {retrieval_out.top_score:.2f})"
            )
            response = RAGResponse(
                query=user_query,
                answer=NO_EVIDENCE_ANSWER,
                citations=[],
                context_used=[],
                retrieval_scores=[r.similarity_score for r in retrieval_out.results],
                telemetry=TokenTelemetry(latency_ms=round(latency, 2)),
                evidence_found=False,
            )
            return response, retrieval_out

        # Step 3 & 4: Context Assembly & Prompt Construction
        formatted_context, citations, context_used = build_grounded_context(retrieval_out.results)
        system_instruction = GROUNDING_SYSTEM_PROMPT.format(context_blocks=formatted_context)
        prompt = f"Question: {user_query}\nAnswer:"

        # Step 5: LLM Grounded Generation
        answer, telemetry = self.llm_client.generate(
            prompt=prompt,
            system_instruction=system_instruction,
        )

        total_latency = (time.perf_counter() - t0) * 1000
        telemetry.latency_ms = round(total_latency, 2)

        response = RAGResponse(
            query=user_query,
            answer=answer,
            citations=citations,
            context_used=context_used,
            retrieval_scores=[r.similarity_score for r in retrieval_out.results],
            telemetry=telemetry,
            evidence_found=True,
        )
        return response, retrieval_out
