"""
Phase 03 — Cross-Encoder Re-ranker.

Evaluates joint cross-attention over (query, document) pairs to compute
calibrated relevance logits.

Supports:
1. Local ONNX Cross-Encoder execution via FastEmbed `TextCrossEncoder`
   (default: `BAAI/bge-reranker-v2-m3-int8`).
2. Domain-agnostic lexical fallback for offline environments without cached ONNX weights
   or when `use_onnx=False`.
"""
from __future__ import annotations

import math
import re
import socket
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence

from loguru import logger

from ragflow.config import settings
from ragflow.core.models import RerankedResult, RetrievalResult
from ragflow.interfaces.contracts import Reranker


FRENCH_ENGLISH_STOPWORDS = {
    # English grammatical stopwords
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "could", "did", "do",
    "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having",
    "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "itself", "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only",
    "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "with", "would", "you", "your", "yours", "yourself", "yourselves",
    # French grammatical stopwords
    "le", "la", "les", "l", "un", "une", "des", "du", "de", "d", "au", "aux",
    "ce", "cet", "cette", "ces", "mon", "ton", "son", "notre", "votre", "leur",
    "et", "ou", "mais", "donc", "or", "ni", "car", "que", "qui", "quoi", "dont", "où",
    "est", "sont", "a", "ont", "dans", "en", "sur", "sous", "par", "pour", "avec", "sans",
    "comment", "quel", "quelle", "quels", "quelles", "combien", "pourquoi", "quand",
    "ne", "pas", "plus", "moins", "se", "sa", "ses", "il", "elle", "ils", "elles", "on", "nous", "vous",
    "y", "en", "ci", "ca", "ça", "fait", "faire", "peut", "peuvent", "s", "c", "qu",
}


def _stem(token: str) -> str:
    """Lightweight rule-based suffix normalization for French and English."""
    t = token.lower()
    for suffix in (
        "ement", "ment", "tion", "tions", "iques", "ique", "ités", "ité",
        "eurs", "eur", "aux", "eaux", "er", "ez", "ant", "é", "ée", "és", "ées",
        "ing", "ed", "es", "s",
    ):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            return t[: -len(suffix)]
    return t


def _sigmoid(logit: float) -> float:
    """Numerically safe sigmoid mapping unbounded logits into [0.0, 1.0]."""
    clamped = max(-60.0, min(60.0, logit))
    return round(1.0 / (1.0 + math.exp(-clamped)), 4)


def _has_hf_connectivity(timeout: float = 1.0) -> bool:
    """Quick TCP probe so offline sandboxes fail fast without FastEmbed's 39s retry loop."""
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=timeout):
            return True
    except OSError:
        return False


class CrossEncoderReranker(Reranker):
    """
    Precision Cross-Encoder Re-ranker backed by FastEmbed ONNX `TextCrossEncoder`.

    Falls back to a domain-agnostic lexical alignment scorer if `use_onnx=False`
    or when ONNX weights are neither cached locally nor downloadable.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        model_path: Optional[str | Path] = None,
        threshold: Optional[float] = None,
        use_onnx: bool = True,
    ):
        self.model_name = model_name or settings.RERANKER_MODEL_NAME
        self.model_path = Path(model_path) if model_path is not None else None
        self.threshold = (
            threshold if threshold is not None else settings.RERANKER_SCORE_THRESHOLD
        )
        self.use_onnx = use_onnx

        self._encoder = None
        self._onnx_unavailable = False
        self._encoder_lock = threading.RLock()

    def warmup(self) -> float:
        """Initialize the ONNX model and run a minimal warmup pass, returning elapsed ms."""
        t0 = time.perf_counter()
        encoder = self._get_encoder()
        if encoder is not None:
            _ = list(encoder.rerank("warmup", ["warmup context"], batch_size=1))
        return round((time.perf_counter() - t0) * 1000, 2)

    @property
    def execution_provider(self) -> str:
        """Return active inference provider name ('CPUExecutionProvider', 'CUDAExecutionProvider', 'fallback', etc.)."""
        if self._encoder is not None:
            inner = getattr(self._encoder, "model", None)
            session = getattr(inner, "model", None)
            if session is not None and hasattr(session, "get_providers"):
                providers = session.get_providers()
                if providers:
                    return str(providers[0])
            return "onnx"
        if not self.use_onnx or self._onnx_unavailable:
            return "fallback"
        return "uninitialized"

    def _get_encoder(self):
        """Lazy-load FastEmbed TextCrossEncoder from local cache (or download if online)."""
        if not self.use_onnx or self._onnx_unavailable:
            return None
        if self._encoder is not None:
            return self._encoder

        with self._encoder_lock:
            if not self.use_onnx or self._onnx_unavailable:
                return None
            if self._encoder is not None:
                return self._encoder

            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                specific_path = str(self.model_path) if self.model_path else None

                # 1. Try local cache / explicit path first with zero network overhead
                try:
                    self._encoder = TextCrossEncoder(
                        model_name=self.model_name,
                        specific_model_path=specific_path,
                        local_files_only=True,
                    )
                    logger.info(f"CrossEncoderReranker: Loaded cached ONNX model '{self.model_name}'")
                    return self._encoder
                except Exception:
                    pass

                # 2. Download only if huggingface.co is reachable
                if specific_path is None and _has_hf_connectivity():
                    self._encoder = TextCrossEncoder(
                        model_name=self.model_name,
                        local_files_only=False,
                    )
                    logger.info(f"CrossEncoderReranker: Downloaded and loaded ONNX model '{self.model_name}'")
                    return self._encoder

                raise RuntimeError(f"ONNX model '{self.model_name}' not cached locally and network unavailable")
            except Exception as e:
                self._onnx_unavailable = True
                logger.warning(
                    f"CrossEncoderReranker: ONNX model '{self.model_name}' unavailable ({e}). "
                    "Using lexical fallback scorer."
                )
                return None

    def score_pair(self, query: str, content: str) -> float:
        """Compute relevance logit for a single (query, content) pair."""
        encoder = self._get_encoder()
        if encoder is not None:
            scores = list(encoder.rerank(query, [content], batch_size=1))
            return round(float(scores[0]), 4)
        return self._score_fallback(query, content)

    def _score_fallback(self, query: str, content: str) -> float:
        """
        Domain-agnostic lexical alignment fallback for offline/disabled-ONNX runs.

        Uses grammatical stopword removal, suffix stemming, term density, and
        acronym/numeric token matching without corpus-specific term tuning.
        """
        q_raw_tokens = re.findall(r"[\w\d\.\-_]+", query.lower())
        c_raw_tokens = re.findall(r"[\w\d\.\-_]+", content.lower())

        if not q_raw_tokens or not c_raw_tokens:
            return -2.5

        q_clean = [t for t in q_raw_tokens if t not in FRENCH_ENGLISH_STOPWORDS]
        if not q_clean:
            q_clean = q_raw_tokens

        q_stems = {_stem(t) for t in q_clean}
        c_stems = {_stem(t) for t in c_raw_tokens}

        intersection = q_stems.intersection(c_stems)
        if not intersection:
            return -2.5

        overlap_ratio = len(intersection) / len(q_stems)

        c_clean = [t for t in c_raw_tokens if t not in FRENCH_ENGLISH_STOPWORDS]
        c_clean_count = max(len(c_clean), 1)
        tf_hits = sum(1 for t in c_raw_tokens if _stem(t) in intersection)
        density = tf_hits / (c_clean_count + 10)

        q_clean_phrase = " ".join(q_clean)
        phrase_bonus = 2.0 if len(q_clean) >= 2 and q_clean_phrase in " ".join(c_raw_tokens) else 0.0

        acronym_hits = sum(
            1
            for t in q_clean
            if len(t) >= 2 and (t.isupper() or any(c.isdigit() for c in t)) and _stem(t) in intersection
        )
        acronym_bonus = acronym_hits * 0.8

        base_logit = (overlap_ratio * 5.0) - 1.8
        density_logit = min(density * 10.0, 1.5) * min(overlap_ratio * 2.0, 1.0)
        raw_logit = base_logit + density_logit + phrase_bonus + acronym_bonus

        return round(raw_logit, 4)

    def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> List[RerankedResult]:
        """
        Score all candidate chunks against query in a single batch and return Top-K sorted by logit.
        """
        if not results:
            return []

        encoder = self._get_encoder()
        if encoder is not None:
            contents = [r.chunk.content for r in results]
            # Unpadded batch_size=1 on CPU avoids O(N * L_max^2) padding overhead across mixed chunk lengths
            batch_size = 1 if self.execution_provider == "CPUExecutionProvider" else len(contents)
            raw_scores = list(encoder.rerank(query, contents, batch_size=batch_size))
            logits = [round(float(s), 4) for s in raw_scores]
        else:
            logits = [self._score_fallback(query, r.chunk.content) for r in results]

        scored_results: List[RerankedResult] = []
        for r, logit in zip(results, logits):
            scored = RerankedResult(
                chunk=r.chunk,
                similarity_score=_sigmoid(logit),
                rerank_score=logit,
                dense_score=getattr(r, "dense_score", None),
                dense_rank=getattr(r, "dense_rank", None),
                sparse_rank=getattr(r, "sparse_rank", None),
                rrf_score=getattr(r, "rrf_score", None),
            )
            scored_results.append(scored)

        scored_results.sort(key=lambda x: x.rerank_score, reverse=True)
        top_results = scored_results[:top_k]

        logger.debug(
            f"Reranker: Re-ranked {len(results)} candidates -> Top-{len(top_results)} "
            f"(Top score: {top_results[0].rerank_score if top_results else -99.0}, "
            f"mode={'onnx' if encoder is not None else 'fallback'})"
        )
        return top_results
