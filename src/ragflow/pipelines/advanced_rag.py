"""
Phase 03 — Advanced RAG Query Pipeline.

Combines the multi-stage HybridRetrievalEngine with strict citation grounding
and the calibrated Evidence Gate.
"""
from __future__ import annotations

import threading
import time
from typing import List, Optional

from loguru import logger

from ragflow.core.models import ChunkMetadata, RAGResponse, TokenTelemetry
from ragflow.interfaces.contracts import LLMClient
from ragflow.pipelines._shared import (
    GROUNDING_SYSTEM_PROMPT,
    NO_EVIDENCE_ANSWER,
    build_grounded_context,
)
from ragflow.services.llms.factory import get_llm_client
from ragflow.services.retrieval.hybrid_engine import HybridRetrievalEngine, HybridRetrievalOutput
from ragflow.services.security.scope import AccessScope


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

    def query(
        self,
        user_query: str,
        *,
        access_scope: Optional[AccessScope] = None,
    ) -> RAGResponse:
        """
        Execute end-to-end RAG query with calibrated evidence gating and expanded context.
        """
        response, _ = self.query_with_details(user_query, access_scope=access_scope)
        return response

    def build_prompt_from_retrieval(
        self,
        user_query: str,
        retrieval_out: HybridRetrievalOutput,
        *,
        generation_query: Optional[str] = None,
    ) -> tuple[
        bool,
        Optional[str],
        Optional[str],
        List[ChunkMetadata],
        List[str],
        List[float],
    ]:
        """Assemble grounded prompt + citations from an existing HybridRetrievalOutput."""
        self._thread_local.retrieval_output = retrieval_out
        if not retrieval_out.evidence_found or not retrieval_out.results:
            return (
                False,
                None,
                None,
                [],
                [],
                [r.similarity_score for r in retrieval_out.results],
            )

        formatted_context, citations, context_used = build_grounded_context(retrieval_out.results)
        system_instruction = GROUNDING_SYSTEM_PROMPT.format(context_blocks=formatted_context)
        if generation_query and generation_query.strip() and generation_query.strip() != user_query.strip():
            prompt = (
                f"Question: {user_query}\n"
                f"User follow-up instruction: {generation_query.strip()}\n"
                "Answer:"
            )
        else:
            prompt = f"Question: {user_query}\nAnswer:"
        scores = [r.similarity_score for r in retrieval_out.results]
        return True, prompt, system_instruction, citations, context_used, scores

    def prepare_prompt(
        self,
        user_query: str,
        *,
        access_scope: Optional[AccessScope] = None,
        generation_query: Optional[str] = None,
    ) -> tuple[
        bool,
        Optional[str],
        Optional[str],
        List[ChunkMetadata],
        List[str],
        List[float],
        HybridRetrievalOutput,
    ]:
        """Run retrieval + Evidence Gate and assemble grounded prompt + citations without calling LLM."""
        if access_scope is not None:
            retrieval_out: HybridRetrievalOutput = self.retrieval_engine.retrieve(
                user_query,
                access_scope=access_scope,
            )
        else:
            retrieval_out = self.retrieval_engine.retrieve(user_query)

        evidence_found, prompt, system_instruction, citations, context_used, scores = (
            self.build_prompt_from_retrieval(
                user_query,
                retrieval_out,
                generation_query=generation_query,
            )
        )
        return (
            evidence_found,
            prompt,
            system_instruction,
            citations,
            context_used,
            scores,
            retrieval_out,
        )

    def query_with_details(
        self,
        user_query: str,
        *,
        access_scope: Optional[AccessScope] = None,
    ) -> tuple[RAGResponse, HybridRetrievalOutput]:
        """
        Execute end-to-end RAG query and return both the RAGResponse and request-local
        HybridRetrievalOutput without cross-thread mutable telemetry races.
        """
        t0 = time.perf_counter()

        (
            evidence_found,
            prompt,
            system_instruction,
            citations,
            context_used,
            scores,
            retrieval_out,
        ) = self.prepare_prompt(user_query, access_scope=access_scope)

        # Evidence Gate Short-Circuit Check
        if not evidence_found or prompt is None:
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
                retrieval_scores=scores,
                telemetry=TokenTelemetry(latency_ms=round(latency, 2)),
                evidence_found=False,
            )
            return response, retrieval_out

        # LLM Grounded Generation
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
            retrieval_scores=scores,
            telemetry=telemetry,
            evidence_found=True,
        )
        return response, retrieval_out
