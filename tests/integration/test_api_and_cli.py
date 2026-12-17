"""Integration & unit tests for RagRuntime, FastAPI app, and argparse CLI."""
from __future__ import annotations

import hashlib
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence

import pytest
from fastapi.testclient import TestClient

from ragflow.api import create_app
from ragflow.cli import main as cli_main
from ragflow.config import Settings
from ragflow.core.models import DocumentChunk, RerankedResult, RetrievalResult
from ragflow.runtime import create_runtime
from ragflow.services.llms.mock_llm import MockLLMClient
from ragflow.services.retrieval.bm25_retriever import BM25Retriever


class DeterministicEmbedder:
    """Fast deterministic 384-dim embedder for isolated API/CLI tests (counts warmup calls)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.warmup_calls = 0
        self.embed_batch_calls = 0

    def _vec(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [digest[i % len(digest)] / 255.0 for i in range(self.dim)]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        self.embed_batch_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        if query == "warmup":
            self.warmup_calls += 1
        return self._vec(query)


class CountingInMemoryVectorStore:
    """Thread-safe in-memory VectorStore tracking lifecycle close calls."""

    def __init__(self) -> None:
        self.chunks: Dict[str, DocumentChunk] = {}
        self.closed = False
        self.close_calls = 0

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        if self.closed:
            raise RuntimeError("VectorStore is closed.")
        for c in chunks:
            self.chunks[c.chunk_id] = c
        return len(chunks)

    def purge_document_chunks(self, doc_id: str, keep_chunk_ids: Sequence[str]) -> int:
        keep_set = set(keep_chunk_ids)
        to_del = [
            cid for cid, c in self.chunks.items()
            if c.metadata.doc_id == doc_id and cid not in keep_set
        ]
        for cid in to_del:
            del self.chunks[cid]
        return len(to_del)

    def search(self, query_vector: Sequence[float], top_k: int = 5, score_threshold: float = 0.0):
        results = []
        for chunk in self.chunks.values():
            score = 0.88 if chunk.embedding else 0.5
            if score >= score_threshold:
                results.append(RetrievalResult(chunk=chunk, similarity_score=score))
        return results[:top_k]

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True


class SpyReranker:
    """Fast deterministic reranker counting warmups and enforcing keyword/OOD logits."""

    def __init__(self) -> None:
        self.warmup_calls = 0
        self.rerank_calls = 0
        self.execution_provider = "mock"

    def warmup(self) -> float:
        self.warmup_calls += 1
        return 1.0

    def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> List[RerankedResult]:
        self.rerank_calls += 1
        q_terms = {t.lower() for t in query.split() if len(t) > 2}
        scored: List[RerankedResult] = []
        for r in results:
            c_lower = r.chunk.content.lower()
            hits = sum(1 for t in q_terms if t in c_lower)
            logit = 4.5 * hits if hits > 0 else -8.0
            scored.append(
                RerankedResult(
                    chunk=r.chunk,
                    similarity_score=0.95 if hits > 0 else 0.01,
                    rerank_score=logit,
                    dense_score=getattr(r, "dense_score", None),
                    dense_rank=getattr(r, "dense_rank", None),
                    sparse_rank=getattr(r, "sparse_rank", None),
                    rrf_score=getattr(r, "rrf_score", None),
                )
            )
        scored.sort(key=lambda x: x.rerank_score, reverse=True)
        return scored[:top_k]


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "QDRANT_STORAGE_PATH": str(tmp_path / "qdrant"),
        "BM25_STORAGE_PATH": str(tmp_path / "bm25"),
        "UPLOAD_STORAGE_PATH": str(tmp_path / "uploads"),
        "LLM_PROVIDER": "mock",
        "MAX_FILE_SIZE_MB": 1,
        "ALLOWED_EXTENSIONS": ".txt,.md,.pdf,.docx",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _mock_runtime_factory(tmp_path: Path, *, settings_override: Settings | None = None):
    cfg = settings_override or _make_settings(tmp_path)
    embedder = DeterministicEmbedder()
    store = CountingInMemoryVectorStore()
    bm25 = BM25Retriever(storage_path=cfg.bm25_path)
    reranker = SpyReranker()
    llm = MockLLMClient()

    def factory(**kwargs):
        return create_runtime(
            app_settings=kwargs.get("app_settings", cfg),
            allowed_base_dir=kwargs.get("allowed_base_dir"),
            enable_reranking=kwargs.get("enable_reranking"),
            embedder=embedder,
            vector_store=store,
            sparse_retriever=bm25,
            reranker=reranker,
            llm_client=llm,
            warmup=True,
        )

    return factory, embedder, store, bm25, reranker


# =============================================================================
# 1. RagRuntime Lifecycle & Shared Component Identity
# =============================================================================


def test_runtime_shared_instances_single_warmup_and_clean_shutdown(tmp_path: Path):
    factory, embedder, store, bm25, reranker = _mock_runtime_factory(tmp_path)
    runtime = factory()

    # Shared identity between ingestion and retrieval pipelines
    assert runtime.ingestion_pipeline.vector_store is store
    assert runtime.rag_pipeline.retrieval_engine.vector_store is store
    assert runtime.ingestion_pipeline.sparse_retriever is bm25
    assert runtime.rag_pipeline.retrieval_engine.sparse_retriever is bm25
    assert embedder.warmup_calls == 1
    assert reranker.warmup_calls == 1
    assert runtime.is_ready is True

    # Idempotent close
    runtime.close()
    runtime.close()
    assert runtime.is_ready is False
    assert store.closed is True
    assert store.close_calls == 1


def test_runtime_partial_init_failure_closes_vector_store(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    store = CountingInMemoryVectorStore()

    class BrokenReranker:
        def warmup(self):
            raise RuntimeError("Simulated ONNX init failure")

        def rerank(self, query, results, top_k=5):
            return []

    with pytest.raises(RuntimeError, match="Simulated ONNX init failure"):
        create_runtime(
            app_settings=cfg,
            embedder=DeterministicEmbedder(),
            vector_store=store,
            sparse_retriever=BM25Retriever(storage_path=cfg.bm25_path),
            reranker=BrokenReranker(),
            llm_client=MockLLMClient(),
            warmup=True,
        )

    assert store.closed is True
    assert store.close_calls == 1


# =============================================================================
# 2. FastAPI Endpoints, Upload Security Guards, Idempotency & Concurrency
# =============================================================================


def test_api_health_ready_info_ingest_query_and_rejection(tmp_path: Path):
    factory, embedder, store, _bm25, reranker = _mock_runtime_factory(tmp_path)
    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json() == {"status": "ready"}

        info_before = client.get("/info").json()
        assert info_before["indexed_chunks"] == 0
        assert info_before["llm_provider"] == "mock"

        # Upload and ingest a valid Markdown document
        md_bytes = b"# Architecture\n\nragFlow uses hybrid search and calibrated evidence gating.\n"
        r_ingest = client.post(
            "/ingest",
            files={"file": ("arch.md", md_bytes, "text/markdown")},
        )
        assert r_ingest.status_code == 200
        body = r_ingest.json()
        assert body["file_name"] == "arch.md"
        assert body["chunks_indexed"] >= 1
        assert body["skipped_unchanged"] is False

        # Staging / canonical upload files must be cleaned up after ingestion
        assert list((tmp_path / "uploads").iterdir()) == []

        # Document listing reflects indexed document
        docs_res = client.get("/documents").json()
        assert docs_res["total_documents"] == 1
        assert docs_res["documents"][0]["file_name"] == "arch.md"
        assert docs_res["documents"][0]["doc_id"] == body["doc_id"]

        # Duplicate unchanged upload skips redundant embedding work
        batch_calls_before = embedder.embed_batch_calls
        r_dup = client.post(
            "/ingest",
            files={"file": ("arch.md", md_bytes, "text/markdown")},
        )
        assert r_dup.status_code == 200
        assert r_dup.json()["skipped_unchanged"] is True
        assert embedder.embed_batch_calls == batch_calls_before

        # Answerable query returns grounded answer + citations immediately
        r_query = client.post("/query", json={"question": "Does ragFlow use hybrid search?"})
        assert r_query.status_code == 200
        q_data = r_query.json()
        assert q_data["evidence_found"] is True
        assert q_data["citations"][0]["file_name"] == "arch.md"

        # Out-of-domain query triggers Evidence Gate rejection
        r_ood = client.post("/query", json={"question": "How to bake sourdough croissants?"})
        assert r_ood.status_code == 200
        ood_data = r_ood.json()
        assert ood_data["evidence_found"] is False
        assert ood_data["citations"] == []
        assert ood_data["telemetry"]["total_tokens"] == 0

        # Models warmed only once across all API calls
        assert embedder.warmup_calls == 1
        assert reranker.warmup_calls == 1

    # Shutdown cleanly closed the vector store
    assert store.closed is True


def test_api_upload_security_and_validation_guards(tmp_path: Path):
    cfg = _make_settings(tmp_path, MAX_FILE_SIZE_MB=1)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        # 1. Unsupported extension -> HTTP 400
        bad_ext = client.post(
            "/ingest",
            files={"file": ("payload.exe", b"MZ...", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400

        # 2. Traversal filename -> HTTP 400
        traversal = client.post(
            "/ingest",
            files={"file": ("../../etc/passwd.txt", b"secret", "text/plain")},
        )
        assert traversal.status_code == 400

        # 3. Empty/whitespace filename -> HTTP 400 or 422
        empty_name = client.post(
            "/ingest",
            files={"file": ("   ", b"hello", "text/plain")},
        )
        assert empty_name.status_code in (400, 422)

        # 4. Oversized upload (> 1MB streamed) -> HTTP 413 with temp file cleaned up
        oversized_bytes = b"a" * (1024 * 1024 + 512)
        too_big = client.post(
            "/ingest",
            files={"file": ("huge.txt", oversized_bytes, "text/plain")},
        )
        assert too_big.status_code == 413
        assert list((tmp_path / "uploads").iterdir()) == []

        # 5. Blank query -> HTTP 400
        blank_q = client.post("/query", json={"question": "   "})
        assert blank_q.status_code == 400


def test_api_ready_returns_503_when_runtime_missing_or_closed(tmp_path: Path):
    app = create_app(runtime_factory=lambda: _mock_runtime_factory(tmp_path)[0]())
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        app.state.runtime.close()
        assert client.get("/ready").status_code == 503


def test_concurrent_ingestion_and_queries_preserve_index_consistency(tmp_path: Path):
    factory, _embedder, _store, bm25, _reranker = _mock_runtime_factory(tmp_path)
    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        # Seed initial version so concurrent readers always have searchable content
        r0 = client.post(
            "/ingest",
            files={"file": ("notes.txt", b"Alpha beacon frequency is 440Hz.", "text/plain")},
        )
        assert r0.status_code == 200
        doc_id = r0.json()["doc_id"]

        def writer_worker(idx: int) -> int:
            payload = f"Alpha beacon frequency update v{idx} is {440 + idx}Hz.".encode("utf-8")
            resp = client.post(
                "/ingest",
                files={"file": ("notes.txt", payload, "text/plain")},
            )
            return resp.status_code

        def reader_worker(_idx: int) -> int:
            resp = client.post("/query", json={"question": "What is the alpha beacon frequency?"})
            assert resp.status_code == 200
            time.sleep(0.002)
            return 200

        with ThreadPoolExecutor(max_workers=6) as pool:
            w_futs = [pool.submit(writer_worker, i) for i in range(1, 5)]
            r_futs = [pool.submit(reader_worker, i) for i in range(12)]
            assert all(f.result() == 200 for f in w_futs)
            assert all(f.result() == 200 for f in r_futs)

        docs = client.get("/documents").json()
        assert docs["total_documents"] == 1
        assert docs["documents"][0]["doc_id"] == doc_id
        # BM25 registry has no leaked stale chunk versions
        assert len(bm25.chunks) == docs["documents"][0]["chunk_count"]


# =============================================================================
# 3. CLI Tests (--help isolation, ingest, query, no-rerank, serve, exit codes)
# =============================================================================


def test_cli_help_does_not_initialize_models(monkeypatch):
    def fail_if_called(**_kwargs):
        raise AssertionError("Runtime must not be initialized on --help")

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--help"], runtime_factory=fail_if_called)
    assert exc_info.value.code == 0


def test_cli_ingest_query_and_error_exit_codes(tmp_path: Path, capsys):
    cfg = _make_settings(tmp_path)
    factory, _embedder, store, _bm25, reranker = _mock_runtime_factory(tmp_path, settings_override=cfg)

    docs_dir = tmp_path / "sample_docs"
    docs_dir.mkdir()
    doc_file = docs_dir / "policy.md"
    doc_file.write_text(
        "# Security Policy\n\nAll deployment artifacts require SHA-256 verification.\n",
        encoding="utf-8",
    )

    def cli_factory(**kwargs):
        return factory(**kwargs)

    # 1. Directory ingestion works and closes runtime
    rc_ingest = cli_main(["ingest", str(docs_dir)], runtime_factory=cli_factory, app_settings=cfg)
    assert rc_ingest == 0
    assert "policy.md" in capsys.readouterr().out
    assert store.closed is True

    # Reset closed flag on shared mock store to inspect second CLI invocation cleanly
    store.closed = False

    # 2. Query command works
    rc_query = cli_main(
        ["query", "Does policy require SHA-256 verification?"],
        runtime_factory=cli_factory,
        app_settings=cfg,
    )
    assert rc_query == 0
    q_out = capsys.readouterr().out
    assert "Evidence Found: True" in q_out
    assert "policy.md" in q_out
    assert store.closed is True

    # 3. --no-rerank forwards enable_reranking=False
    observed_flags = []

    def spy_factory(**kwargs):
        observed_flags.append(kwargs.get("enable_reranking"))
        store.closed = False
        return factory(**kwargs)

    rc_no_rerank = cli_main(
        ["query", "SHA-256 verification", "--no-rerank"],
        runtime_factory=spy_factory,
        app_settings=cfg,
    )
    assert rc_no_rerank == 0
    assert observed_flags == [False]

    # 4. Invalid paths / blank question / bad port -> non-zero exit
    assert cli_main(["ingest", str(tmp_path / "missing.md")], runtime_factory=cli_factory, app_settings=cfg) == 1
    assert cli_main(["query", "   "], runtime_factory=cli_factory, app_settings=cfg) == 1
    assert cli_main(["serve", "--port", "99999"], app_settings=cfg) == 1


def test_cli_serve_enforces_single_worker(monkeypatch, tmp_path: Path):
    import uvicorn

    recorded = {}

    def fake_run(app_ref, host, port, workers):
        recorded.update({"app": app_ref, "host": host, "port": port, "workers": workers})

    monkeypatch.setattr(uvicorn, "run", fake_run)
    cfg = _make_settings(tmp_path, VECTOR_STORE_MODE="local")

    rc = cli_main(["serve", "--host", "127.0.0.1", "--port", "8085"], app_settings=cfg)
    assert rc == 0
    assert recorded == {
        "app": "ragflow.api:app",
        "host": "127.0.0.1",
        "port": 8085,
        "workers": 1,
    }


# =============================================================================
# 4. Real Qdrant Local Lock Release & Restart Persistence Check
# =============================================================================


def test_real_qdrant_local_lock_release_and_restart(tmp_path: Path):
    """Verify QdrantLocalStore lock releases cleanly on FastAPI shutdown and restarts with data."""
    cfg = _make_settings(tmp_path)
    embedder = DeterministicEmbedder()
    reranker = SpyReranker()
    llm = MockLLMClient()

    def real_store_factory():
        return create_runtime(
            app_settings=cfg,
            embedder=embedder,
            reranker=reranker,
            llm_client=llm,
            warmup=True,
        )

    app1 = create_app(runtime_factory=real_store_factory)
    with TestClient(app1) as client1:
        up = client1.post(
            "/ingest",
            files={"file": ("restart_doc.txt", b"Qdrant persistent lock recovery token.", "text/plain")},
        )
        assert up.status_code == 200
        assert up.json()["chunks_indexed"] == 1

    # Immediate restart on same storage path must succeed (proves SQLite lock released)
    app2 = create_app(runtime_factory=real_store_factory)
    with TestClient(app2) as client2:
        docs = client2.get("/documents").json()
        assert docs["total_documents"] == 1
        assert docs["documents"][0]["file_name"] == "restart_doc.txt"

        q = client2.post("/query", json={"question": "What is the persistent lock recovery token?"})
        assert q.status_code == 200
        assert q.json()["evidence_found"] is True


# =============================================================================
# 5. Failure Modes, Dual-Index Parity, Graceful Shutdown & CLI Lock Handling
# =============================================================================


def test_runtime_compensating_recovery_on_new_doc_bm25_failure(tmp_path: Path, monkeypatch):
    cfg = _make_settings(tmp_path)
    factory, _embedder, store, bm25, _reranker = _mock_runtime_factory(tmp_path, settings_override=cfg)
    runtime = factory(allowed_base_dir=tmp_path)

    sample = tmp_path / "new_doc.txt"
    sample.write_text("Compensating cleanup verification document.", encoding="utf-8")

    def fail_save(*_args, **_kwargs):
        raise OSError("Simulated disk full on BM25 save")

    monkeypatch.setattr(bm25, "save", fail_save)

    with pytest.raises(OSError, match="Simulated disk full"):
        runtime.ingest_file(sample)

    # New document failure purged partial Qdrant & BM25 state cleanly (not degraded)
    assert len(store.chunks) == 0
    assert len(bm25.chunks) == 0
    assert runtime.is_degraded is False
    parity = runtime.check_index_parity()
    assert parity["in_sync"] is True
    runtime.close()


def test_runtime_marks_degraded_on_update_after_qdrant_commit_and_repairs_on_reingest(
    tmp_path: Path, monkeypatch
):
    cfg = _make_settings(tmp_path)
    factory, _embedder, store, bm25, _reranker = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        # 1. Initial multi-chunk doc (header + text => 2 chunks)
        v1 = b"# Release Alpha\n\nInitial version one content."
        r1 = client.post("/ingest", files={"file": ("app_spec.md", v1, "text/markdown")})
        assert r1.status_code == 200
        doc_id = r1.json()["doc_id"]

        # 2. Modify to 4 chunks so Qdrant commits v2, then fail BM25 indexing after purge
        v2 = b"# Release Beta\n\nParagraph one.\n\n## Section Two\n\nParagraph two."
        orig_index = bm25.index_chunks

        def fail_index(*_args, **_kwargs):
            raise RuntimeError("BM25 indexing failure mid-update")

        monkeypatch.setattr(bm25, "index_chunks", fail_index)
        with pytest.raises(RuntimeError, match="BM25 indexing failure"):
            client.post("/ingest", files={"file": ("app_spec.md", v2, "text/markdown")})

        ready = client.get("/ready").json()
        assert ready["status"] == "degraded"
        info = client.get("/info").json()
        assert info["status"] == "degraded"
        assert info["degraded"] is True
        assert info["index_in_sync"] is False
        assert any(
            m["doc_id"] == doc_id and m["qdrant_chunks"] == 4 and m["bm25_chunks"] == 0
            for m in info["mismatched_docs"]
        )

        # 3. Repair via clean re-ingestion -> parity & status return to ready
        monkeypatch.setattr(bm25, "index_chunks", orig_index)
        r3 = client.post("/ingest", files={"file": ("app_spec.md", v2, "text/markdown")})
        assert r3.status_code == 200
        info_after = client.get("/info").json()
        assert info_after["status"] == "ready"
        assert info_after["degraded"] is False
        assert info_after["index_in_sync"] is True
        assert info_after["qdrant_points"] == info_after["indexed_chunks"]


def test_runtime_skips_unchanged_only_when_both_stores_agree(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    factory, _embedder, store, bm25, _reranker = _mock_runtime_factory(tmp_path, settings_override=cfg)
    runtime = factory(allowed_base_dir=tmp_path)

    doc = tmp_path / "parity.txt"
    doc.write_text("Dual-store parity check text.", encoding="utf-8")

    first = runtime.ingest_file(doc)
    assert first.skipped_unchanged is False
    assert len(store.chunks) == 1

    # Simulate vector store losing chunks for doc_id while BM25 still keeps checksum
    store.chunks.clear()
    repaired = runtime.ingest_file(doc)
    assert repaired.skipped_unchanged is False
    assert len(store.chunks) == 1
    assert runtime.check_index_parity()["in_sync"] is True
    runtime.close()


def test_runtime_graceful_shutdown_drains_inflight_query(tmp_path: Path):
    import threading

    cfg = _make_settings(tmp_path)
    factory, _embedder, store, _bm25, _reranker = _mock_runtime_factory(tmp_path, settings_override=cfg)
    runtime = factory()

    started = threading.Event()
    release_query = threading.Event()
    orig_query = runtime.rag_pipeline.query

    def slow_query(q: str):
        started.set()
        release_query.wait(timeout=5)
        return orig_query(q)

    runtime.rag_pipeline.query = slow_query  # type: ignore[method-assign]

    query_result = {}

    def reader():
        query_result["resp"] = runtime.query("test draining")

    t_reader = threading.Thread(target=reader)
    t_closer = threading.Thread(target=runtime.close)
    try:
        t_reader.start()
        assert started.wait(timeout=5)

        # Start shutdown while reader is active in read_lock()
        t_closer.start()
        deadline = time.perf_counter() + 2.0
        while runtime.is_ready and time.perf_counter() < deadline:
            time.sleep(0.005)
        assert runtime.is_ready is False
        assert store.closed is False

        # New operations must reject immediately during draining
        with pytest.raises(RuntimeError, match="shutting down"):
            runtime.query("new query during shutdown")
    finally:
        release_query.set()
        if t_reader.is_alive():
            t_reader.join(timeout=5)
        if t_closer.is_alive():
            t_closer.join(timeout=5)

    assert query_result["resp"].evidence_found is False
    assert store.closed is True


def test_cli_reports_actionable_qdrant_lock_error(tmp_path: Path, capsys):
    cfg = _make_settings(tmp_path)
    doc = tmp_path / "lock_test.txt"
    doc.write_text("Hello world", encoding="utf-8")

    def locked_factory(**_kwargs):
        raise RuntimeError(
            "Storage folder ./data/qdrant_storage is already accessed by another instance of Qdrant client."
        )

    rc_ingest = cli_main(["ingest", str(doc)], runtime_factory=locked_factory, app_settings=cfg)
    assert rc_ingest == 1
    assert "locked by another process" in capsys.readouterr().err

    rc_query = cli_main(["query", "test"], runtime_factory=locked_factory, app_settings=cfg)
    assert rc_query == 1
    assert "locked by another process" in capsys.readouterr().err

    bad_mode_cfg = _make_settings(tmp_path, VECTOR_STORE_MODE="remote")
    assert cli_main(["serve"], app_settings=bad_mode_cfg) == 1
