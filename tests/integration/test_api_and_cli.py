"""Integration & unit tests for RagRuntime, Phase 05 FastAPI app (Auth/Docs/Chat), and CLI."""
from __future__ import annotations

import hashlib
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pytest
from fastapi.testclient import TestClient

from ragflow.api import create_app
from ragflow.cli import main as cli_main
from ragflow.config import Settings
from ragflow.core.models import DocumentChunk, RerankedResult, RetrievalResult
from ragflow.runtime import create_runtime
from ragflow.services.llms.mock_llm import MockLLMClient
from ragflow.services.retrieval.bm25_retriever import BM25Retriever
from ragflow.services.security.scope import AccessScope, chunk_is_accessible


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
    """Thread-safe in-memory VectorStore tracking lifecycle close calls and scoped search."""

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

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        score_threshold: float = 0.0,
        access_scope: Optional[AccessScope] = None,
    ):
        results = []
        for chunk in self.chunks.values():
            if access_scope is not None and not chunk_is_accessible(chunk, access_scope):
                continue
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
        "APP_DB_PATH": str(tmp_path / "app.db"),
        "AUTH_SECRET_KEY": "test-secret-key-for-phase05-integration",
        "RATE_LIMIT_REQUESTS_PER_MINUTE": 0,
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


def _register_user(client: TestClient, email: str, password: str = "StrongPass123!") -> tuple[dict, dict]:
    res = client.post("/api/auth/register", json={"email": email, "password": password})
    assert res.status_code == 201, res.text
    body = res.json()
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    return body["user"], headers


# =============================================================================
# 1. RagRuntime Lifecycle & Shared Component Identity
# =============================================================================


def test_runtime_shared_instances_single_warmup_and_clean_shutdown(tmp_path: Path):
    factory, embedder, store, bm25, reranker = _mock_runtime_factory(tmp_path)
    runtime = factory()

    assert runtime.ingestion_pipeline.vector_store is store
    assert runtime.rag_pipeline.retrieval_engine.vector_store is store
    assert runtime.ingestion_pipeline.sparse_retriever is bm25
    assert runtime.rag_pipeline.retrieval_engine.sparse_retriever is bm25
    assert embedder.warmup_calls == 1
    assert reranker.warmup_calls == 1
    assert runtime.is_ready is True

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
# 2. FastAPI Endpoints, Auth Boundaries, Shared/Private Docs & Conversations
# =============================================================================


def test_api_auth_boundaries_and_session_revocation(tmp_path: Path):
    factory, *_ = _mock_runtime_factory(tmp_path)
    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        # Unauthenticated probes remain open; protected endpoints return 401
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        unauth = client.get("/api/documents")
        assert unauth.status_code == 401
        assert unauth.json()["error"]["code"] == "unauthorized"
        assert "X-Request-ID" in unauth.headers

        # Register first user (admin) and second user (regular)
        alice, alice_hdrs = _register_user(client, "alice@example.com")
        bob, _bob_hdrs = _register_user(client, "bob@example.com")
        assert alice["role"] == "admin"
        assert bob["role"] == "user"

        assert client.get("/api/auth/me", headers=alice_hdrs).json()["email"] == "alice@example.com"

        # Logout invalidates active token immediately via token_version increment
        assert client.post("/api/auth/logout", headers=alice_hdrs).status_code == 200
        assert client.get("/api/auth/me", headers=alice_hdrs).status_code == 401

        # Re-login issues a working new token
        login_res = client.post(
            "/api/auth/login",
            json={"email": "alice@example.com", "password": "StrongPass123!"},
        )
        assert login_res.status_code == 200
        new_hdrs = {"Authorization": f"Bearer {login_res.json()['access_token']}"}
        assert client.get("/api/auth/me", headers=new_hdrs).status_code == 200


def test_api_health_ready_info_ingest_query_and_rejection(tmp_path: Path):
    factory, embedder, store, _bm25, reranker = _mock_runtime_factory(tmp_path)
    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        assert client.get("/api/ready").json() == {"status": "ready"}
        _user, hdrs = _register_user(client, "owner@example.com")

        info_before = client.get("/api/info", headers=hdrs).json()
        assert info_before["indexed_chunks"] == 0
        assert info_before["llm_provider"] == "mock"

        md_bytes = b"# Architecture\n\nragFlow uses hybrid search and calibrated evidence gating.\n"
        r_ingest = client.post(
            "/api/ingest",
            headers=hdrs,
            files={"file": ("arch.md", md_bytes, "text/markdown")},
            data={"visibility": "shared"},
        )
        assert r_ingest.status_code == 200
        body = r_ingest.json()
        assert body["file_name"] == "arch.md"
        assert body["chunks_indexed"] >= 1
        assert body["skipped_unchanged"] is False
        assert body["visibility"] == "shared"

        # No staged temp upload files remain on disk; canonical source is retained
        assert not list((tmp_path / "uploads").glob("upload_*"))
        assert (tmp_path / "uploads" / "shared" / "arch.md").is_file()

        docs_res = client.get("/api/documents", headers=hdrs).json()
        assert docs_res["total_documents"] == 1
        assert docs_res["documents"][0]["file_name"] == "arch.md"
        assert docs_res["documents"][0]["doc_id"] == body["doc_id"]

        # Duplicate unchanged upload skips redundant embedding work
        batch_calls_before = embedder.embed_batch_calls
        r_dup = client.post(
            "/api/ingest",
            headers=hdrs,
            files={"file": ("arch.md", md_bytes, "text/markdown")},
            data={"visibility": "shared"},
        )
        assert r_dup.status_code == 200
        assert r_dup.json()["skipped_unchanged"] is True
        assert embedder.embed_batch_calls == batch_calls_before

        # Answerable query persists a new conversation and returns citations
        r_query = client.post(
            "/api/query",
            headers=hdrs,
            json={"question": "Does ragFlow use hybrid search?"},
        )
        assert r_query.status_code == 200
        q_data = r_query.json()
        assert q_data["evidence_found"] is True
        assert q_data["citations"][0]["file_name"] == "arch.md"
        conv_id = q_data["conversation_id"]

        # Follow-up OOD query inside same conversation triggers Evidence Gate rejection
        r_ood = client.post(
            "/api/query",
            headers=hdrs,
            json={"question": "How to bake sourdough croissants?", "conversation_id": conv_id},
        )
        assert r_ood.status_code == 200
        ood_data = r_ood.json()
        assert ood_data["evidence_found"] is False
        assert ood_data["citations"] == []
        assert ood_data["telemetry"]["total_tokens"] == 0

        # Conversation reload shows all 4 persisted messages
        conv_detail = client.get(f"/api/conversations/{conv_id}", headers=hdrs).json()
        assert len(conv_detail["messages"]) == 4

        assert embedder.warmup_calls == 1
        assert reranker.warmup_calls == 1

    assert store.closed is True


def test_api_shared_and_private_isolation_deletion_and_rate_limit(tmp_path: Path):
    cfg = _make_settings(tmp_path, RATE_LIMIT_REQUESTS_PER_MINUTE=30)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        # First user is admin, second & third are regular users
        _admin, admin_hdrs = _register_user(client, "admin@example.com")
        alice, alice_hdrs = _register_user(client, "alice@example.com")
        bob, bob_hdrs = _register_user(client, "bob@example.com")

        # Alice uploads a shared doc + a private doc named notes.txt
        up_shared = client.post(
            "/api/ingest",
            headers=alice_hdrs,
            files={"file": ("policy.txt", b"Company remote work policy allows Fridays.", "text/plain")},
            data={"visibility": "shared"},
        )
        assert up_shared.status_code == 200
        shared_doc_id = up_shared.json()["doc_id"]

        up_alice_priv = client.post(
            "/api/ingest",
            headers=alice_hdrs,
            files={"file": ("notes.txt", b"Alice top-secret sapphire launch code is 7742.", "text/plain")},
            data={"visibility": "private"},
        )
        assert up_alice_priv.status_code == 200

        # Bob uploads a private doc with the EXACT same filename notes.txt (zero collision)
        up_bob_priv = client.post(
            "/api/ingest",
            headers=bob_hdrs,
            files={"file": ("notes.txt", b"Bob private emerald budget is 9900.", "text/plain")},
            data={"visibility": "private"},
        )
        assert up_bob_priv.status_code == 200
        assert up_bob_priv.json()["doc_id"] != up_alice_priv.json()["doc_id"]

        # Bob sees shared policy + his private notes, never Alice's private notes
        bob_docs = client.get("/api/documents", headers=bob_hdrs).json()["documents"]
        assert len(bob_docs) == 2

        # Scope verification: Bob cannot retrieve Alice's private sapphire secret
        bob_vs_alice = client.post(
            "/api/query",
            headers=bob_hdrs,
            json={"question": "What is the sapphire launch code?", "scope": "all"},
        ).json()
        assert bob_vs_alice["evidence_found"] is False

        # Bob CAN retrieve shared policy in scope="shared" and his own emerald budget in scope="private"
        bob_shared_q = client.post(
            "/api/query",
            headers=bob_hdrs,
            json={"question": "What does the remote work policy allow?", "scope": "shared"},
        ).json()
        assert bob_shared_q["evidence_found"] is True
        assert bob_shared_q["citations"][0]["file_name"] == "policy.txt"

        bob_priv_q = client.post(
            "/api/query",
            headers=bob_hdrs,
            json={"question": "What is the emerald budget?", "scope": "private"},
        ).json()
        assert bob_priv_q["evidence_found"] is True
        assert bob_priv_q["citations"][0]["file_name"] == "notes.txt"

        # Non-owner Bob cannot overwrite or delete Alice's shared doc (403)
        assert client.delete(f"/api/documents/{shared_doc_id}", headers=bob_hdrs).status_code == 403
        overwrite_shared = client.post(
            "/api/ingest",
            headers=bob_hdrs,
            files={"file": ("policy.txt", b"Tampered policy.", "text/plain")},
            data={"visibility": "shared"},
        )
        assert overwrite_shared.status_code == 403

        # Bob cannot read or delete Alice's conversation (403)
        alice_q = client.post(
            "/api/query",
            headers=alice_hdrs,
            json={"question": "What is the sapphire launch code?", "scope": "private"},
        ).json()
        alice_conv_id = alice_q["conversation_id"]
        assert client.get(f"/api/conversations/{alice_conv_id}", headers=bob_hdrs).status_code == 403
        assert client.delete(f"/api/conversations/{alice_conv_id}", headers=bob_hdrs).status_code == 403

        # Admin deletes shared policy; afterwards querying policy returns no evidence
        del_res = client.delete(f"/api/documents/{shared_doc_id}", headers=admin_hdrs)
        assert del_res.status_code == 200
        after_del = client.post(
            "/api/query",
            headers=bob_hdrs,
            json={"question": "What does the remote work policy allow?", "scope": "all"},
        ).json()
        assert after_del["evidence_found"] is False

        # Alice deletes her own conversation cleanly
        assert client.delete(f"/api/conversations/{alice_conv_id}", headers=alice_hdrs).status_code == 200
        assert client.get(f"/api/conversations/{alice_conv_id}", headers=alice_hdrs).status_code == 404


def test_api_rate_limit_enforced_with_429(tmp_path: Path):
    cfg = _make_settings(tmp_path, RATE_LIMIT_REQUESTS_PER_MINUTE=2)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        assert client.post(
            "/api/auth/register",
            json={"email": "u1@example.com", "password": "Password123!"},
        ).status_code == 201
        assert client.post(
            "/api/auth/register",
            json={"email": "u2@example.com", "password": "Password123!"},
        ).status_code == 201
        third = client.post(
            "/api/auth/register",
            json={"email": "u3@example.com", "password": "Password123!"},
        )
        assert third.status_code == 429
        assert "Retry-After" in third.headers
        assert third.json()["error"]["code"] == "rate_limited"


def test_api_upload_security_and_validation_guards(tmp_path: Path):
    cfg = _make_settings(tmp_path, MAX_FILE_SIZE_MB=1)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        _user, hdrs = _register_user(client, "sec@example.com")

        bad_ext = client.post(
            "/api/ingest",
            headers=hdrs,
            files={"file": ("payload.exe", b"MZ...", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400

        traversal = client.post(
            "/api/ingest",
            headers=hdrs,
            files={"file": ("../../etc/passwd.txt", b"secret", "text/plain")},
        )
        assert traversal.status_code == 400

        empty_name = client.post(
            "/api/ingest",
            headers=hdrs,
            files={"file": ("   ", b"hello", "text/plain")},
        )
        assert empty_name.status_code in (400, 422)

        oversized_bytes = b"a" * (1024 * 1024 + 512)
        too_big = client.post(
            "/api/ingest",
            headers=hdrs,
            files={"file": ("huge.txt", oversized_bytes, "text/plain")},
        )
        assert too_big.status_code == 413
        assert not any(p.is_file() for p in (tmp_path / "uploads").rglob("*"))

        blank_q = client.post("/api/query", headers=hdrs, json={"question": "   "})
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
        _user, hdrs = _register_user(client, "conc@example.com")
        r0 = client.post(
            "/api/ingest",
            headers=hdrs,
            files={"file": ("notes.txt", b"Alpha beacon frequency is 440Hz.", "text/plain")},
            data={"visibility": "private"},
        )
        assert r0.status_code == 200
        doc_id = r0.json()["doc_id"]

        def writer_worker(idx: int) -> int:
            payload = f"Alpha beacon frequency update v{idx} is {440 + idx}Hz.".encode("utf-8")
            resp = client.post(
                "/api/ingest",
                headers=hdrs,
                files={"file": ("notes.txt", payload, "text/plain")},
                data={"visibility": "private"},
            )
            return resp.status_code

        def reader_worker(_idx: int) -> int:
            resp = client.post(
                "/api/query",
                headers=hdrs,
                json={"question": "What is the alpha beacon frequency?"},
            )
            assert resp.status_code == 200
            time.sleep(0.002)
            return 200

        with ThreadPoolExecutor(max_workers=6) as pool:
            w_futs = [pool.submit(writer_worker, i) for i in range(1, 5)]
            r_futs = [pool.submit(reader_worker, i) for i in range(12)]
            assert all(f.result() == 200 for f in w_futs)
            assert all(f.result() == 200 for f in r_futs)

        docs = client.get("/api/documents", headers=hdrs).json()
        assert docs["total_documents"] == 1
        assert docs["documents"][0]["doc_id"] == doc_id
        assert len(bm25.chunks) == docs["documents"][0]["chunk_count"]


# =============================================================================
# 3. CLI Tests (--help isolation, ingest, query, no-rerank, serve, exit codes)
# =============================================================================


def test_cli_help_does_not_initialize_models():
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

    rc_ingest = cli_main(["ingest", str(docs_dir)], runtime_factory=cli_factory, app_settings=cfg)
    assert rc_ingest == 0
    assert "policy.md" in capsys.readouterr().out
    assert store.closed is True

    store.closed = False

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
        _user, hdrs1 = _register_user(client1, "persist@example.com")
        up = client1.post(
            "/api/ingest",
            headers=hdrs1,
            files={"file": ("restart_doc.txt", b"Qdrant persistent lock recovery token.", "text/plain")},
            data={"visibility": "private"},
        )
        assert up.status_code == 200
        assert up.json()["chunks_indexed"] == 1

    app2 = create_app(runtime_factory=real_store_factory)
    with TestClient(app2) as client2:
        login2 = client2.post(
            "/api/auth/login",
            json={"email": "persist@example.com", "password": "StrongPass123!"},
        )
        assert login2.status_code == 200
        hdrs2 = {"Authorization": f"Bearer {login2.json()['access_token']}"}

        docs = client2.get("/api/documents", headers=hdrs2).json()
        assert docs["total_documents"] == 1
        assert docs["documents"][0]["file_name"] == "restart_doc.txt"

        q = client2.post(
            "/api/query",
            headers=hdrs2,
            json={"question": "What is the persistent lock recovery token?"},
        )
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
    factory, _embedder, _store, bm25, _reranker = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        _user, hdrs = _register_user(client, "repair@example.com")

        v1 = b"# Release Alpha\n\nInitial version one content."
        r1 = client.post(
            "/api/ingest",
            headers=hdrs,
            files={"file": ("app_spec.md", v1, "text/markdown")},
            data={"visibility": "private"},
        )
        assert r1.status_code == 200
        doc_id = r1.json()["doc_id"]

        v2 = b"# Release Beta\n\nParagraph one.\n\n## Section Two\n\nParagraph two."
        orig_index = bm25.index_chunks

        def fail_index(*_args, **_kwargs):
            raise RuntimeError("BM25 indexing failure mid-update")

        monkeypatch.setattr(bm25, "index_chunks", fail_index)
        err_resp = client.post(
            "/api/ingest",
            headers=hdrs,
            files={"file": ("app_spec.md", v2, "text/markdown")},
            data={"visibility": "private"},
        )
        assert err_resp.status_code == 500
        assert err_resp.json()["error"]["code"] == "internal_error"

        ready = client.get("/ready").json()
        assert ready["status"] == "degraded"
        info = client.get("/api/info", headers=hdrs).json()
        assert info["status"] == "degraded"
        assert info["degraded"] is True
        assert info["index_in_sync"] is False
        assert any(
            m["doc_id"] == doc_id and m["qdrant_chunks"] == 4 and m["bm25_chunks"] == 0
            for m in info["mismatched_docs"]
        )

        # Repair via clean re-ingestion -> parity & status return to ready
        monkeypatch.setattr(bm25, "index_chunks", orig_index)
        r3 = client.post(
            "/api/ingest",
            headers=hdrs,
            files={"file": ("app_spec.md", v2, "text/markdown")},
            data={"visibility": "private"},
        )
        assert r3.status_code == 200
        info_after = client.get("/api/info", headers=hdrs).json()
        assert info_after["status"] == "ready"
        assert info_after["degraded"] is False
        assert info_after["index_in_sync"] is True
        assert info_after["qdrant_points"] == info_after["indexed_chunks"]


def test_runtime_skips_unchanged_only_when_both_stores_agree(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    factory, _embedder, store, _bm25, _reranker = _mock_runtime_factory(tmp_path, settings_override=cfg)
    runtime = factory(allowed_base_dir=tmp_path)

    doc = tmp_path / "parity.txt"
    doc.write_text("Dual-store parity check text.", encoding="utf-8")

    first = runtime.ingest_file(doc)
    assert first.skipped_unchanged is False
    assert len(store.chunks) == 1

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
    orig_query = runtime.rag_pipeline.query_with_details

    def slow_query(q: str, **kwargs):
        started.set()
        release_query.wait(timeout=5)
        return orig_query(q, **kwargs)

    runtime.rag_pipeline.query_with_details = slow_query  # type: ignore[method-assign]

    query_result = {}

    def reader():
        query_result["resp"] = runtime.query("test draining")

    t_reader = threading.Thread(target=reader)
    t_closer = threading.Thread(target=runtime.close)
    try:
        t_reader.start()
        assert started.wait(timeout=5)

        t_closer.start()
        deadline = time.perf_counter() + 2.0
        while runtime.is_ready and time.perf_counter() < deadline:
            time.sleep(0.005)
        assert runtime.is_ready is False
        assert store.closed is False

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

    bad_mode_cfg = _make_settings(tmp_path, VECTOR_STORE_MODE="unsupported")
    assert cli_main(["serve"], app_settings=bad_mode_cfg) == 1


def test_api_serves_static_frontend_when_built(tmp_path: Path):
    cfg = _make_settings(tmp_path, SERVE_FRONTEND_DIST=True)
    static_dir = tmp_path / "frontend_out"
    (static_dir / "documents").mkdir(parents=True)
    (static_dir / "index.html").write_text("<html><body>ragFlow Home</body></html>", encoding="utf-8")
    (static_dir / "documents" / "index.html").write_text(
        "<html><body>ragFlow Documents</body></html>", encoding="utf-8"
    )

    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg, frontend_dir=static_dir)

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "ragFlow Home" in home.text

        docs_page = client.get("/documents/")
        assert docs_page.status_code == 200
        assert "ragFlow Documents" in docs_page.text

        # API routes still resolve cleanly alongside mounted frontend
        assert client.get("/api/health").json() == {"status": "ok"}
        assert client.get("/api/documents").status_code == 401


def test_scoped_overview_mode_and_followup_rewrite_isolation(tmp_path: Path):
    from types import SimpleNamespace
    from ragflow.api import _contextualize_followup_query
    from ragflow.core.models import TokenTelemetry
    from ragflow.storage.app_db import MessageRecord

    cfg = _make_settings(tmp_path)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        _, alice_hdrs = _register_user(client, "alice_ov@example.com", "strong-pass-123")
        _, bob_hdrs = _register_user(client, "bob_ov@example.com", "strong-pass-123")

        up_priv = client.post(
            "/api/ingest",
            headers=alice_hdrs,
            data={"visibility": "private"},
            files={"file": ("alice_notes.txt", b"Alice private roadmap covering Q4 AI milestones.", "text/plain")},
        )
        assert up_priv.status_code == 200

        up_shared = client.post(
            "/api/ingest",
            headers=alice_hdrs,
            data={"visibility": "shared"},
            files={"file": ("team_handbook.txt", b"Company handbook on engineering standards.", "text/plain")},
        )
        assert up_shared.status_code == 200

        # Alice asking overview on all sees both private and shared docs
        alice_all = client.post(
            "/api/query",
            headers=alice_hdrs,
            json={"question": "What are my documents about?", "scope": "all"},
        )
        assert alice_all.status_code == 200
        data_all = alice_all.json()
        assert data_all["evidence_found"] is True
        cited_files = {c["file_name"] for c in data_all["citations"]}
        assert cited_files == {"alice_notes.txt", "team_handbook.txt"}

        # Bob has zero private docs -> private overview cleanly refuses
        bob_priv = client.post(
            "/api/query",
            headers=bob_hdrs,
            json={"question": "Summarize my documents", "scope": "private"},
        )
        assert bob_priv.status_code == 200
        assert bob_priv.json()["evidence_found"] is False

        # Bob asking shared overview sees ONLY team_handbook.txt
        bob_shared = client.post(
            "/api/query",
            headers=bob_hdrs,
            json={"question": "Summarize the shared documents", "scope": "shared"},
        )
        assert bob_shared.status_code == 200
        assert {c["file_name"] for c in bob_shared.json()["citations"]} == {"team_handbook.txt"}

        # Out-of-domain factual query still goes through strict retrieval / Evidence Gate
        ood = client.post(
            "/api/query",
            headers=alice_hdrs,
            json={"question": "Who won the 2022 World Cup?", "scope": "all"},
        )
        assert ood.status_code == 200
        assert ood.json()["evidence_found"] is False

    # Unit check of live rewrite filtering & gating without network
    rewrite_calls = []

    class FakeLiveLLM:
        def generate(self, prompt, system_instruction=None):
            rewrite_calls.append(prompt)
            return "What is the bit depth of PNG?", TokenTelemetry(latency_ms=1.0)

    fake_rt = SimpleNamespace(
        settings=SimpleNamespace(ENABLE_QUERY_REWRITING=True, LLM_PROVIDER="gemini"),
        llm_client=FakeLiveLLM(),
    )
    refused_only = [
        MessageRecord(
            id="u1", conversation_id="c1", role="user", content="Bad query",
            rewritten_query=None, evidence_found=True, citations=[], context_used=[],
            retrieval_scores=[], telemetry={}, created_at="t1",
        ),
        MessageRecord(
            id="a1", conversation_id="c1", role="assistant",
            content="No relevant reference documents were found.",
            rewritten_query=None, evidence_found=False, citations=[], context_used=[],
            retrieval_scores=[], telemetry={}, created_at="t2",
        ),
    ]
    assert _contextualize_followup_query(fake_rt, "What about its bit depth?", refused_only) is None
    assert len(rewrite_calls) == 0

    mixed_history = refused_only + [
        MessageRecord(
            id="u2", conversation_id="c1", role="user", content="Explain PNG compression.",
            rewritten_query=None, evidence_found=True, citations=[], context_used=[],
            retrieval_scores=[], telemetry={}, created_at="t3",
        ),
        MessageRecord(
            id="a2", conversation_id="c1", role="assistant",
            content="PNG uses lossless DEFLATE compression.",
            rewritten_query=None, evidence_found=True, citations=[], context_used=[],
            retrieval_scores=[], telemetry={}, created_at="t4",
        ),
    ]
    # Standalone question skips LLM rewrite
    assert _contextualize_followup_query(fake_rt, "What is TIFF compression?", mixed_history) is None
    assert len(rewrite_calls) == 0

    # Follow-up question triggers 1 rewrite using only grounded history
    rewritten = _contextualize_followup_query(fake_rt, "What about its bit depth?", mixed_history)
    assert rewritten == "What is the bit depth of PNG?"
    assert len(rewrite_calls) == 1
    assert "No relevant reference documents" not in rewrite_calls[0]
    assert "PNG uses lossless DEFLATE" in rewrite_calls[0]


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict]]:
    import json as _json

    parsed = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        ev_data = "{}"
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                ev_data = line[len("data:") :].strip()
        if ev_name:
            parsed.append((ev_name, _json.loads(ev_data)))
    return parsed


def test_query_stream_sse_events_rejection_and_persistence(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        _, hdrs = _register_user(client, "stream@example.com")
        up = client.post(
            "/api/ingest",
            headers=hdrs,
            data={"visibility": "private"},
            files={"file": ("stream_spec.txt", b"Alpha beacon frequency is 440Hz.", "text/plain")},
        )
        assert up.status_code == 200

        stream_resp = client.post(
            "/api/query/stream",
            headers=hdrs,
            json={"question": "What is the alpha beacon frequency?", "scope": "private"},
        )
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")

        events = _parse_sse_events(stream_resp.text)
        names = [name for name, _ in events]
        assert names[0] == "meta"
        assert "delta" in names
        assert names[-1] == "done"

        meta_payload = events[0][1]
        assert meta_payload["evidence_found"] is True
        assert meta_payload["citations"][0]["file_name"] == "stream_spec.txt"

        delta_text = "".join(data["text"] for name, data in events if name == "delta")
        done_payload = events[-1][1]
        assert delta_text == done_payload["answer"]
        assert done_payload["evidence_found"] is True
        conv_id = done_payload["conversation_id"]

        conv_detail = client.get(f"/api/conversations/{conv_id}", headers=hdrs)
        assert conv_detail.status_code == 200
        assert len(conv_detail.json()["messages"]) == 2

        # Out-of-domain SSE request short-circuits cleanly and still finishes with done
        ood_resp = client.post(
            "/api/query/stream",
            headers=hdrs,
            json={"question": "Who won the 2022 World Cup?", "conversation_id": conv_id},
        )
        assert ood_resp.status_code == 200
        ood_events = _parse_sse_events(ood_resp.text)
        assert ood_events[0][0] == "meta" and ood_events[0][1]["evidence_found"] is False
        assert ood_events[-1][0] == "done" and ood_events[-1][1]["evidence_found"] is False


def test_get_document_by_id_and_upstream_llm_error_mapping(tmp_path: Path, monkeypatch):
    cfg = _make_settings(tmp_path)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        _, alice_hdrs = _register_user(client, "alice_get@example.com")
        _, bob_hdrs = _register_user(client, "bob_get@example.com")

        up = client.post(
            "/api/ingest",
            headers=alice_hdrs,
            data={"visibility": "private"},
            files={"file": ("secret_doc.txt", b"Alpha beacon frequency is 440Hz.", "text/plain")},
        )
        assert up.status_code == 200
        doc_id = up.json()["doc_id"]

        assert client.get(f"/api/documents/{doc_id}", headers=alice_hdrs).status_code == 200
        assert client.get(f"/api/documents/{doc_id}", headers=bob_hdrs).status_code == 403
        assert client.get("/api/documents/nonexistent-id", headers=alice_hdrs).status_code == 404

        rt = app.state.runtime
        llm = rt.llm_client

        def raise_timeout(*_a, **_kw):
            raise TimeoutError("504 DEADLINE_EXCEEDED")

        monkeypatch.setattr(llm, "generate", raise_timeout)
        r_504 = client.post("/api/query", headers=alice_hdrs, json={"question": "What is the alpha beacon?"})
        assert r_504.status_code == 504

        def raise_unavailable(*_a, **_kw):
            raise RuntimeError("503 UNAVAILABLE: overloaded")

        monkeypatch.setattr(llm, "generate", raise_unavailable)
        r_503 = client.post("/api/query", headers=alice_hdrs, json={"question": "What is the alpha beacon?"})
        assert r_503.status_code == 503

        def raise_conn(*_a, **_kw):
            raise ConnectionError("connection reset by peer")

        monkeypatch.setattr(llm, "generate", raise_conn)
        r_502 = client.post("/api/query", headers=alice_hdrs, json={"question": "What is the alpha beacon?"})
        assert r_502.status_code == 502

        def raise_stream_err(*_a, **_kw):
            raise TimeoutError("DEADLINE_EXCEEDED")

        monkeypatch.setattr(llm, "generate_stream", raise_stream_err)
        s_err = client.post("/api/query/stream", headers=alice_hdrs, json={"question": "What is the alpha beacon?"})
        assert s_err.status_code == 200
        err_events = _parse_sse_events(s_err.text)
        assert err_events[-1][0] == "error"
        assert err_events[-1][1]["status_code"] == 504


def test_delete_document_restores_bm25_snapshot_on_qdrant_failure(tmp_path: Path, monkeypatch):
    cfg = _make_settings(tmp_path)
    factory, _emb, store, bm25, _rer = _mock_runtime_factory(tmp_path, settings_override=cfg)
    runtime = factory(allowed_base_dir=tmp_path)

    doc = tmp_path / "rollback_delete.txt"
    doc.write_text("Delete rollback verification payload.", encoding="utf-8")
    out = runtime.ingest_file(doc)
    assert len(store.chunks) == 1 and len(bm25.chunks) == 1

    orig_purge = store.purge_document_chunks

    def fail_qdrant_purge(*_a, **_kw):
        raise RuntimeError("Simulated Qdrant purge error")

    monkeypatch.setattr(store, "purge_document_chunks", fail_qdrant_purge)
    with pytest.raises(RuntimeError, match="Simulated Qdrant purge error"):
        runtime.delete_document(out.doc_id)

    # BM25 snapshot restored -> both stores stay synchronized & non-degraded
    assert len(store.chunks) == 1
    assert len(bm25.chunks) == 1
    assert runtime.is_degraded is False
    assert runtime.check_index_parity()["in_sync"] is True
    assert runtime.app_db is not None and runtime.app_db.get_document(out.doc_id) is not None

    monkeypatch.setattr(store, "purge_document_chunks", orig_purge)
    assert runtime.delete_document(out.doc_id) is True
    assert len(store.chunks) == 0 and len(bm25.chunks) == 0
    runtime.close()


def test_ingest_prepare_does_not_block_concurrent_queries(tmp_path: Path):
    import threading

    cfg = _make_settings(tmp_path)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    runtime = factory(allowed_base_dir=tmp_path)

    doc1 = tmp_path / "ready_first.txt"
    doc1.write_text("Alpha beacon frequency is 440Hz.", encoding="utf-8")
    runtime.ingest_file(doc1)

    doc2 = tmp_path / "slow_second.txt"
    doc2.write_text("Beta beacon payload.", encoding="utf-8")

    prep_started = threading.Event()
    allow_prep_finish = threading.Event()
    orig_prepare = runtime.ingestion_pipeline.prepare_chunks

    def slow_prepare(path, **kwargs):
        prep_started.set()
        assert allow_prep_finish.wait(timeout=5)
        return orig_prepare(path, **kwargs)

    runtime.ingestion_pipeline.prepare_chunks = slow_prepare  # type: ignore[method-assign]

    ingest_res = {}

    def run_ingest():
        ingest_res["outcome"] = runtime.ingest_file(doc2)

    t = threading.Thread(target=run_ingest)
    t.start()
    try:
        assert prep_started.wait(timeout=5)
        # Queries must run cleanly while slow_prepare holds _ingest_prepare_lock (not write_lock!)
        q_resp = runtime.query("What is the alpha beacon frequency?")
        assert q_resp.evidence_found is True
    finally:
        allow_prep_finish.set()
        t.join(timeout=5)

    assert ingest_res["outcome"].chunks_indexed >= 1
    runtime.close()


def test_cli_ingest_documents_and_delete_sync_with_app_db(tmp_path: Path, capsys):
    cfg = _make_settings(tmp_path)
    factory, _emb, store, _bm25, _rer = _mock_runtime_factory(tmp_path, settings_override=cfg)

    doc = tmp_path / "cli_synced.txt"
    doc.write_text("Alpha beacon frequency is 440Hz.", encoding="utf-8")

    def cli_factory(**kwargs):
        store.closed = False
        return factory(**kwargs)

    assert cli_main(["ingest", str(doc), "--visibility", "shared"], runtime_factory=cli_factory, app_settings=cfg) == 0
    assert "visibility=shared" in capsys.readouterr().out

    assert cli_main(["documents"], runtime_factory=cli_factory, app_settings=cfg) == 0
    docs_out = capsys.readouterr().out
    assert "cli_synced.txt" in docs_out
    doc_id = docs_out.strip().split(" | ", 1)[0]

    # Starting the web app after CLI ingest preserves first-human admin election & sees CLI doc
    store.closed = False
    app = create_app(runtime_factory=lambda: factory(allowed_base_dir=tmp_path), app_settings=cfg)
    with TestClient(app) as client:
        first_user, hdrs = _register_user(client, "admin_after_cli@example.com")
        assert first_user["role"] == "admin"

        doc_list = client.get("/api/documents", headers=hdrs)
        assert doc_list.status_code == 200
        assert any(d["doc_id"] == doc_id for d in doc_list.json()["documents"])

        single_doc = client.get(f"/api/documents/{doc_id}", headers=hdrs)
        assert single_doc.status_code == 200
        assert single_doc.json()["file_name"] == "cli_synced.txt"

    store.closed = False
    assert cli_main(["delete", doc_id], runtime_factory=cli_factory, app_settings=cfg) == 0
    assert f"Deleted document {doc_id}" in capsys.readouterr().out


# =============================================================================
# Phase A: Scoped doc_ids, Overview Scaling, Retrieval Cache & Empty Doc Guard
# =============================================================================


def test_query_doc_ids_filtering_and_ownership_enforcement(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        _, alice_hdrs = _register_user(client, "alice_docid@example.com")
        _, bob_hdrs = _register_user(client, "bob_docid@example.com")

        up_a1 = client.post(
            "/api/ingest",
            headers=alice_hdrs,
            data={"visibility": "shared"},
            files={"file": ("shared_beacon.txt", b"Alpha beacon shared frequency 777Hz.", "text/plain")},
        )
        assert up_a1.status_code == 200
        doc_a1 = up_a1.json()["doc_id"]

        up_a2 = client.post(
            "/api/ingest",
            headers=alice_hdrs,
            data={"visibility": "private"},
            files={"file": ("alice_priv_beacon.txt", b"Alpha beacon private frequency 888Hz.", "text/plain")},
        )
        assert up_a2.status_code == 200
        doc_a2 = up_a2.json()["doc_id"]

        up_b1 = client.post(
            "/api/ingest",
            headers=bob_hdrs,
            data={"visibility": "private"},
            files={"file": ("bob_priv_beacon.txt", b"Alpha beacon secret vault 999Hz.", "text/plain")},
        )
        assert up_b1.status_code == 200
        doc_b1 = up_b1.json()["doc_id"]

        # Targeting doc_a2 returns ONLY chunks from doc_a2
        q_a2 = client.post(
            "/api/query",
            headers=alice_hdrs,
            json={"question": "What is the alpha beacon frequency?", "doc_ids": [doc_a2]},
        )
        assert q_a2.status_code == 200
        body_a2 = q_a2.json()
        assert body_a2["evidence_found"] is True
        assert {c["doc_id"] for c in body_a2["citations"]} == {doc_a2}

        # Streaming endpoint honors doc_ids too
        s_a1 = client.post(
            "/api/query/stream",
            headers=alice_hdrs,
            json={"question": "What is the alpha beacon frequency?", "doc_ids": [doc_a1]},
        )
        assert s_a1.status_code == 200
        events = _parse_sse_events(s_a1.text)
        done_payload = next(p for name, p in events if name == "done")
        assert done_payload["evidence_found"] is True
        assert {c["doc_id"] for c in done_payload["citations"]} == {doc_a1}

        # Alice naming Bob's private doc_id is strictly blocked
        q_bob = client.post(
            "/api/query",
            headers=alice_hdrs,
            json={"question": "What is the alpha beacon secret vault?", "doc_ids": [doc_b1]},
        )
        assert q_bob.status_code == 200
        assert q_bob.json()["evidence_found"] is False
        assert q_bob.json()["citations"] == []

        # Explicit empty doc_ids list refuses cleanly
        q_empty = client.post(
            "/api/query",
            headers=alice_hdrs,
            json={"question": "What is the alpha beacon frequency?", "doc_ids": []},
        )
        assert q_empty.status_code == 200
        assert q_empty.json()["evidence_found"] is False


def test_overview_multidoc_scaling_and_filename_targeting(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        _, hdrs = _register_user(client, "overview_scale@example.com")

        for i in range(10):
            r = client.post(
                "/api/ingest",
                headers=hdrs,
                data={"visibility": "private"},
                files={"file": (f"module_{i:02d}.txt", f"Module {i:02d} specification summary.".encode(), "text/plain")},
            )
            assert r.status_code == 200

        target = client.post(
            "/api/ingest",
            headers=hdrs,
            data={"visibility": "private"},
            files={"file": ("target_report.txt", b"Target report executive architectural highlights.", "text/plain")},
        )
        assert target.status_code == 200

        # General overview scales past old 8-chunk cap and covers >8 docs
        q_all = client.post(
            "/api/query",
            headers=hdrs,
            json={"question": "Summarize all documents", "scope": "all"},
        )
        assert q_all.status_code == 200
        all_body = q_all.json()
        assert all_body["evidence_found"] is True
        assert len({c["doc_id"] for c in all_body["citations"]}) > 8

        # Filename-targeted overview focuses on the named document
        q_target = client.post(
            "/api/query",
            headers=hdrs,
            json={"question": "Summarize target_report.txt", "scope": "all"},
        )
        assert q_target.status_code == 200
        target_body = q_target.json()
        assert target_body["evidence_found"] is True
        assert {c["file_name"] for c in target_body["citations"]} == {"target_report.txt"}


def test_retrieval_ttl_cache_hit_and_mutation_invalidation(tmp_path: Path):
    cfg = _make_settings(tmp_path, RETRIEVAL_CACHE_TTL_SECONDS=60.0, RETRIEVAL_CACHE_MAX_SIZE=16)
    factory, _emb, _store, _bm25, reranker = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        _, hdrs = _register_user(client, "cache_user@example.com")
        up1 = client.post(
            "/api/ingest",
            headers=hdrs,
            data={"visibility": "private"},
            files={"file": ("cache_alpha.txt", b"Alpha beacon frequency is 440Hz.", "text/plain")},
        )
        assert up1.status_code == 200
        doc1_id = up1.json()["doc_id"]

        # First query misses cache -> 1 rerank call
        r1 = client.post("/api/query", headers=hdrs, json={"question": "What is the alpha beacon frequency?"})
        assert r1.status_code == 200 and r1.json()["evidence_found"] is True
        assert reranker.rerank_calls == 1

        # Second identical query hits cache -> still 1 rerank call
        r2 = client.post("/api/query", headers=hdrs, json={"question": "What is the alpha beacon frequency?"})
        assert r2.status_code == 200 and r2.json()["evidence_found"] is True
        assert reranker.rerank_calls == 1

        # Streaming identical query & scope shares the cached retrieval -> still 1
        s1 = client.post("/api/query/stream", headers=hdrs, json={"question": "What is the alpha beacon frequency?"})
        assert s1.status_code == 200
        assert reranker.rerank_calls == 1

        # Different doc_ids key misses cache -> 2 rerank calls
        r3 = client.post(
            "/api/query",
            headers=hdrs,
            json={"question": "What is the alpha beacon frequency?", "doc_ids": [doc1_id]},
        )
        assert r3.status_code == 200
        assert reranker.rerank_calls == 2

        # Ingesting another doc invalidates cache -> repeated query runs retrieval again (3)
        up2 = client.post(
            "/api/ingest",
            headers=hdrs,
            data={"visibility": "private"},
            files={"file": ("cache_beta.txt", b"Beta beacon frequency is 520Hz.", "text/plain")},
        )
        assert up2.status_code == 200
        doc2_id = up2.json()["doc_id"]

        r4 = client.post("/api/query", headers=hdrs, json={"question": "What is the alpha beacon frequency?"})
        assert r4.status_code == 200
        assert reranker.rerank_calls == 3

        # Deleting a doc invalidates cache -> repeated query runs retrieval again (4)
        del_resp = client.delete(f"/api/documents/{doc2_id}", headers=hdrs)
        assert del_resp.status_code == 200
        r5 = client.post("/api/query", headers=hdrs, json={"question": "What is the alpha beacon frequency?"})
        assert r5.status_code == 200
        assert reranker.rerank_calls == 4


def test_empty_document_rejected_cleanly_in_api_and_cli(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    factory, _emb, store, _bm25, _rer = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        _, hdrs = _register_user(client, "empty_guard@example.com")
        resp = client.post(
            "/api/ingest",
            headers=hdrs,
            data={"visibility": "private"},
            files={"file": ("blank.txt", b"   \n\t  \n", "text/plain")},
        )
        assert resp.status_code == 422
        assert "no extractable text" in resp.text.lower()

        docs = client.get("/api/documents", headers=hdrs)
        assert docs.status_code == 200
        assert docs.json()["documents"] == []
        assert client.get("/ready").json()["status"] == "ready"

    empty_cli = tmp_path / "empty_cli.txt"
    empty_cli.write_text("  \n\t ", encoding="utf-8")
    store.closed = False
    assert cli_main(["ingest", str(empty_cli)], runtime_factory=lambda **kw: factory(**kw), app_settings=cfg) == 1


def test_followup_rewrite_prompt_preserves_followup_language():
    from types import SimpleNamespace
    from ragflow.api import _contextualize_followup_query
    from ragflow.core.models import TokenTelemetry
    from ragflow.storage.app_db import MessageRecord

    captured: list[tuple[str, str]] = []

    class SpyRewriteLLM:
        def generate(self, prompt, system_instruction=None):
            captured.append((system_instruction or "", prompt))
            return "What format is used for medical MRI?", TokenTelemetry(latency_ms=1.0)

    fake_rt = SimpleNamespace(
        settings=SimpleNamespace(ENABLE_QUERY_REWRITING=True, LLM_PROVIDER="gemini"),
        llm_client=SpyRewriteLLM(),
    )
    history = [
        MessageRecord(
            id="u1", conversation_id="c1", role="user",
            content="Quel format est utilisé en imagerie médicale ?",
            rewritten_query=None, evidence_found=True, citations=[], context_used=[],
            retrieval_scores=[], telemetry={}, created_at="t1",
        ),
        MessageRecord(
            id="a1", conversation_id="c1", role="assistant",
            content="Le format DICOM est utilisé en imagerie médicale.",
            rewritten_query=None, evidence_found=True, citations=[], context_used=[],
            retrieval_scores=[], telemetry={}, created_at="t2",
        ),
    ]
    rewritten = _contextualize_followup_query(fake_rt, "What about its archiving format?", history)
    assert rewritten == "What format is used for medical MRI?"
    assert len(captured) == 1
    sys_prompt, user_prompt = captured[0]
    assert "follow-up question" in sys_prompt.lower()
    assert "language" in sys_prompt.lower()
    assert "What about its archiving format?" in user_prompt


# =============================================================================
# Phase B Stage 1: O(1) Parity Read Path, Remote Qdrant Routing & Delete Hardening
# =============================================================================


def test_list_and_get_documents_avoid_full_qdrant_scroll(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    factory, _emb, store, _bm25, _rer = _mock_runtime_factory(tmp_path, settings_override=cfg)

    scroll_calls = 0

    def spy_get_doc_chunk_counts():
        nonlocal scroll_calls
        scroll_calls += 1
        counts: Dict[str, int] = {}
        for c in store.chunks.values():
            counts[c.metadata.doc_id] = counts.get(c.metadata.doc_id, 0) + 1
        return counts

    def spy_count_doc_chunks(doc_id: str) -> int:
        return sum(1 for c in store.chunks.values() if c.metadata.doc_id == doc_id)

    store.get_doc_chunk_counts = spy_get_doc_chunk_counts  # type: ignore[attr-defined]
    store.count_document_chunks = spy_count_doc_chunks  # type: ignore[attr-defined]

    app = create_app(runtime_factory=factory, app_settings=cfg)
    with TestClient(app) as client:
        _, hdrs = _register_user(client, "o1_parity@example.com")
        up = client.post(
            "/api/ingest",
            headers=hdrs,
            data={"visibility": "private"},
            files={"file": ("o1_doc.txt", b"O1 parity verification text.", "text/plain")},
        )
        assert up.status_code == 200
        doc_id = up.json()["doc_id"]

        # Normal list & single-doc inspection must NOT scroll the whole vector store
        scroll_calls = 0
        r_list = client.get("/api/documents", headers=hdrs)
        assert r_list.status_code == 200
        assert r_list.json()["documents"][0]["in_sync"] is True
        r_one = client.get(f"/api/documents/{doc_id}", headers=hdrs)
        assert r_one.status_code == 200
        assert r_one.json()["in_sync"] is True
        assert scroll_calls == 0

        # Explicit ?verify_parity=true triggers full parity audit
        r_verify = client.get("/api/documents?verify_parity=true", headers=hdrs)
        assert r_verify.status_code == 200
        assert scroll_calls == 1


def test_delete_document_db_failure_marks_runtime_degraded(tmp_path: Path, monkeypatch):
    cfg = _make_settings(tmp_path)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    runtime = factory(allowed_base_dir=tmp_path)

    doc = tmp_path / "db_fail_del.txt"
    doc.write_text("Delete DB failure recovery payload.", encoding="utf-8")
    out = runtime.ingest_file(doc)
    assert runtime.app_db is not None

    def fail_db_del(_doc_id: str):
        raise RuntimeError("Simulated SQLite delete failure")

    monkeypatch.setattr(runtime.app_db, "delete_document", fail_db_del)
    with pytest.raises(RuntimeError, match="Simulated SQLite delete failure"):
        runtime.delete_document(out.doc_id)

    assert runtime.is_degraded is True
    assert out.doc_id in runtime._degraded_doc_ids
    rec = runtime.app_db.get_document(out.doc_id)
    assert rec is not None and rec.status == "degraded"
    runtime.close()


def test_cli_serve_and_runtime_mode_dispatch(tmp_path: Path, monkeypatch):
    import sys
    from types import ModuleType

    called_runs: list[tuple[str, str, int, int]] = []
    fake_uvicorn = ModuleType("uvicorn")

    def fake_run(app_str: str, host: str, port: int, workers: int = 1):
        called_runs.append((app_str, host, port, workers))

    fake_uvicorn.run = fake_run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)

    local_cfg = _make_settings(tmp_path, VECTOR_STORE_MODE="local", API_WORKERS=4)
    assert cli_main(["serve", "--workers", "4"], app_settings=local_cfg) == 0
    assert called_runs[-1] == ("ragflow.api:app", "127.0.0.1", 8000, 1)

    remote_cfg = _make_settings(tmp_path, VECTOR_STORE_MODE="remote", API_WORKERS=3)
    assert cli_main(["serve", "--workers", "3"], app_settings=remote_cfg) == 0
    assert called_runs[-1] == ("ragflow.api:app", "127.0.0.1", 8000, 3)

    bad_cfg = _make_settings(tmp_path, VECTOR_STORE_MODE="bogus")
    assert cli_main(["serve"], app_settings=bad_cfg) == 1
    with pytest.raises(ValueError, match="Unsupported VECTOR_STORE_MODE"):
        create_runtime(app_settings=bad_cfg, warmup=False)


def test_runtime_sparse_backend_selection_and_sqlite_fts5_e2e(tmp_path: Path):
    from ragflow.services.retrieval.sqlite_fts5_retriever import SQLiteFTS5Retriever

    fts_cfg = _make_settings(tmp_path, SPARSE_BACKEND="sqlite_fts5")
    emb = DeterministicEmbedder()
    store = CountingInMemoryVectorStore()
    rt = create_runtime(
        app_settings=fts_cfg,
        allowed_base_dir=tmp_path,
        embedder=emb,
        vector_store=store,
        reranker=SpyReranker(),
        llm_client=MockLLMClient(),
        warmup=True,
    )
    assert isinstance(rt.sparse_retriever, SQLiteFTS5Retriever)

    doc = tmp_path / "fts_e2e.txt"
    doc.write_text("SQLite FTS5 beacon latency is 12ms.", encoding="utf-8")
    out = rt.ingest_file(doc)
    assert out.chunks_indexed == 1
    assert rt.list_documents()[0]["doc_id"] == out.doc_id
    resp = rt.query("What is the SQLite FTS5 beacon latency?")
    assert resp.evidence_found is True
    assert rt.is_document_in_sync(out.doc_id, expected_chunks=1) is True
    rt.close()

    bm25_cfg = _make_settings(tmp_path / "bm25_sub", SPARSE_BACKEND="bm25_json")
    rt_json = create_runtime(
        app_settings=bm25_cfg,
        allowed_base_dir=tmp_path,
        embedder=DeterministicEmbedder(),
        vector_store=CountingInMemoryVectorStore(),
        reranker=SpyReranker(),
        llm_client=MockLLMClient(),
        warmup=False,
    )
    assert isinstance(rt_json.sparse_retriever, BM25Retriever)
    rt_json.close()


# =============================================================================
# Phase B Stage 3: Source Retention, Download & Re-indexing
# =============================================================================


def test_source_file_retention_download_reindex_and_delete_cleanup(tmp_path: Path):
    cfg = _make_settings(tmp_path, RETAIN_SOURCE_FILES=True)
    factory, _emb, store, _bm25, _rer = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    priv_bytes = b"Alice private architectural notes v1."
    shared_bytes = b"Shared team deployment runbook v1."

    with TestClient(app) as client:
        _, alice_hdrs = _register_user(client, "retain_alice@example.com")
        _, bob_hdrs = _register_user(client, "retain_bob@example.com")

        up_priv = client.post(
            "/api/ingest",
            headers=alice_hdrs,
            data={"visibility": "private"},
            files={"file": ("priv_notes.txt", priv_bytes, "text/plain")},
        )
        assert up_priv.status_code == 200
        priv_id = up_priv.json()["doc_id"]

        up_shared = client.post(
            "/api/ingest",
            headers=alice_hdrs,
            data={"visibility": "shared"},
            files={"file": ("shared_runbook.txt", shared_bytes, "text/plain")},
        )
        assert up_shared.status_code == 200
        shared_id = up_shared.json()["doc_id"]

        doc_info = client.get(f"/api/documents/{priv_id}", headers=alice_hdrs).json()
        assert doc_info["has_source_file"] is True

        # Owner downloads private doc; shared doc downloadable by Bob; Bob blocked from private doc
        dl_priv = client.get(f"/api/documents/{priv_id}/download", headers=alice_hdrs)
        assert dl_priv.status_code == 200
        assert dl_priv.content == priv_bytes

        dl_bob_shared = client.get(f"/api/documents/{shared_id}/download", headers=bob_hdrs)
        assert dl_bob_shared.status_code == 200
        assert dl_bob_shared.content == shared_bytes

        assert client.get(f"/api/documents/{priv_id}/download", headers=bob_hdrs).status_code == 403
        assert client.get("/api/documents/nonexistent/download", headers=alice_hdrs).status_code == 404

        # Simulate lost vectors -> reindex restores chunks from retained file
        store.chunks = {k: v for k, v in store.chunks.items() if v.metadata.doc_id != priv_id}
        assert client.get(f"/api/documents/{priv_id}", headers=alice_hdrs).json()["in_sync"] is False

        assert client.post(f"/api/documents/{priv_id}/reindex", headers=bob_hdrs).status_code == 403
        assert client.post(f"/api/documents/{shared_id}/reindex", headers=bob_hdrs).status_code == 403

        reidx = client.post(f"/api/documents/{priv_id}/reindex", headers=alice_hdrs)
        assert reidx.status_code == 200
        assert reidx.json()["doc_id"] == priv_id
        assert reidx.json()["chunks_indexed"] >= 1
        assert client.get(f"/api/documents/{priv_id}", headers=alice_hdrs).json()["in_sync"] is True

        # Delete removes retained file on disk cleanly
        retained_file = Path(cfg.UPLOAD_STORAGE_PATH) / "private" / doc_info["owner_id"] / "priv_notes.txt"
        assert retained_file.exists()
        assert client.delete(f"/api/documents/{priv_id}", headers=alice_hdrs).status_code == 200
        assert not retained_file.exists()
        assert client.get(f"/api/documents/{priv_id}/download", headers=alice_hdrs).status_code == 404


def test_cli_ingest_and_reindex_from_retained_object_after_original_removed(tmp_path: Path, capsys):
    cfg = _make_settings(tmp_path, RETAIN_SOURCE_FILES=True)
    factory, _emb, store, _bm25, _rer = _mock_runtime_factory(tmp_path, settings_override=cfg)

    src_dir = tmp_path / "external_docs"
    src_dir.mkdir()
    doc = src_dir / "cli_retained.txt"
    doc.write_text("CLI retained beacon telemetry payload.", encoding="utf-8")

    def cli_factory(**kwargs):
        store.closed = False
        return factory(**kwargs)

    assert cli_main(["ingest", str(doc)], runtime_factory=cli_factory, app_settings=cfg) == 0
    assert cli_main(["documents"], runtime_factory=cli_factory, app_settings=cfg) == 0
    doc_id = capsys.readouterr().out.strip().split("\n")[-1].split(" | ", 1)[0]

    # Delete original source outside uploads dir and clear vector store; CLI reindex still works!
    doc.unlink()
    store.chunks.clear()
    assert cli_main(["reindex", doc_id], runtime_factory=cli_factory, app_settings=cfg) == 0
    assert any(c.metadata.doc_id == doc_id for c in store.chunks.values())
    assert cli_main(["reindex", "--all"], runtime_factory=cli_factory, app_settings=cfg) == 0


def test_retain_source_files_false_disables_disk_retention(tmp_path: Path):
    cfg = _make_settings(tmp_path, RETAIN_SOURCE_FILES=False)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        _, hdrs = _register_user(client, "noretain@example.com")
        up = client.post(
            "/api/ingest",
            headers=hdrs,
            data={"visibility": "private"},
            files={"file": ("ephemeral.txt", b"Do not retain this file.", "text/plain")},
        )
        assert up.status_code == 200
        doc_id = up.json()["doc_id"]

        info = client.get(f"/api/documents/{doc_id}", headers=hdrs).json()
        assert info["has_source_file"] is False
        assert client.get(f"/api/documents/{doc_id}/download", headers=hdrs).status_code == 404
        assert client.post(f"/api/documents/{doc_id}/reindex", headers=hdrs).status_code == 404


# =============================================================================
# Phase B Stage 4: Durable Async Ingestion Jobs & Graceful Shutdown Drain
# =============================================================================


def test_async_ingest_202_job_polling_isolation_and_empty_failure(tmp_path: Path):
    cfg = _make_settings(tmp_path, RETAIN_SOURCE_FILES=True)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        _, alice_hdrs = _register_user(client, "async_alice@example.com")
        _, bob_hdrs = _register_user(client, "async_bob@example.com")

        r202 = client.post(
            "/api/ingest?async=true",
            headers=alice_hdrs,
            data={"visibility": "private"},
            files={"file": ("async_spec.txt", b"Async telemetry beacon is 960Hz.", "text/plain")},
        )
        assert r202.status_code == 202
        job_body = r202.json()
        job_id = job_body["job_id"]
        doc_id = job_body["doc_id"]

        # Non-owner cannot inspect Alice's job; unknown job is 404
        assert client.get(f"/api/jobs/{job_id}", headers=bob_hdrs).status_code == 403
        assert client.get("/api/jobs/nonexistent-job", headers=alice_hdrs).status_code == 404

        # Poll until background job finishes
        final_job = None
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            res = client.get(f"/api/jobs/{job_id}", headers=alice_hdrs)
            assert res.status_code == 200
            final_job = res.json()
            if final_job["status"] in {"ready", "failed"}:
                break
            time.sleep(0.02)

        assert final_job is not None and final_job["status"] == "ready"
        assert final_job["chunks_indexed"] >= 1
        assert any(d["doc_id"] == doc_id for d in client.get("/api/documents", headers=alice_hdrs).json()["documents"])

        # Empty async upload fails cleanly in background without polluting document catalog
        r_empty = client.post(
            "/api/ingest?async=true",
            headers=alice_hdrs,
            data={"visibility": "private"},
            files={"file": ("blank_async.txt", b"   \n\t ", "text/plain")},
        )
        assert r_empty.status_code == 202
        empty_job_id = r_empty.json()["job_id"]

        empty_job = None
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            empty_job = client.get(f"/api/jobs/{empty_job_id}", headers=alice_hdrs).json()
            if empty_job["status"] in {"ready", "failed"}:
                break
            time.sleep(0.02)

        assert empty_job is not None and empty_job["status"] == "failed"
        assert "no extractable text" in (empty_job["error_message"] or "").lower()
        assert len(client.get("/api/jobs", headers=alice_hdrs).json()["jobs"]) == 2
        assert len(client.get("/api/documents", headers=alice_hdrs).json()["documents"]) == 1
        assert not list((tmp_path / "uploads" / "jobs").glob("*"))


def test_runtime_shutdown_drains_active_async_job_before_closing_stores(tmp_path: Path):
    import threading

    cfg = _make_settings(tmp_path)
    factory, _emb, store, _bm25, _rer = _mock_runtime_factory(tmp_path, settings_override=cfg)
    runtime = factory(allowed_base_dir=tmp_path)
    assert runtime.app_db is not None

    user = runtime.app_db.create_user("drain_user@example.com", "pw")
    staged = tmp_path / "staged_drain.txt"
    staged.write_text("Drain shutdown integrity payload.", encoding="utf-8")

    started = threading.Event()
    release = threading.Event()
    orig_prep = runtime.ingestion_pipeline.prepare_chunks

    def slow_prep(path, **kwargs):
        started.set()
        release.wait(timeout=5)
        return orig_prep(path, **kwargs)

    runtime.ingestion_pipeline.prepare_chunks = slow_prep  # type: ignore[method-assign]
    job = runtime.submit_upload_job(staged, "drain_doc.txt", owner_id=user.id, visibility="private")
    assert started.wait(timeout=5)

    closer = threading.Thread(target=runtime.close)
    closer.start()
    time.sleep(0.05)
    # Vector store remains open until background worker finishes
    assert store.closed is False
    release.set()
    closer.join(timeout=5)
    assert store.closed is True

    # Reopen AppDatabase cleanly to inspect persisted job state
    from ragflow.storage.app_db import AppDatabase

    check_db = AppDatabase(cfg.app_db_path)
    try:
        persisted = check_db.get_ingestion_job(job.job_id)
        assert persisted is not None and persisted.status == "ready"
        assert persisted.chunks_indexed >= 1
    finally:
        check_db.close()


def test_overview_typos_chapter_hint_and_language_directive_followup(tmp_path: Path):
    from ragflow.api import _needs_followup_contextualization
    from ragflow.core.models import TokenTelemetry as _TokenTelemetry
    from ragflow.pipelines._shared import GROUNDING_SYSTEM_PROMPT
    from ragflow.runtime import is_overview_query

    assert "same language as the user's question" in GROUNDING_SYSTEM_PROMPT.lower()
    assert is_overview_query("sumerize the chp 3 but in english") is True
    assert _needs_followup_contextualization("no in english") is True
    assert _needs_followup_contextualization("shorter please") is True

    cfg = _make_settings(tmp_path, ENABLE_QUERY_REWRITING=True, LLM_PROVIDER="gemini")
    emb = DeterministicEmbedder()
    store = CountingInMemoryVectorStore()
    bm25 = BM25Retriever(storage_path=cfg.bm25_path)
    reranker = SpyReranker()

    captured_prompts: list[str] = []

    class SpyLanguageLLM:
        def generate(self, prompt: str, system_instruction: Optional[str] = None):
            captured_prompts.append(prompt)
            if "Standalone Question:" in prompt:
                return "What is image segmentation?", _TokenTelemetry(latency_ms=1.0)
            return "Image segmentation partitions an image into regions.", _TokenTelemetry(latency_ms=2.0)

    rt = create_runtime(
        app_settings=cfg,
        allowed_base_dir=tmp_path,
        embedder=emb,
        vector_store=store,
        sparse_retriever=bm25,
        reranker=reranker,
        llm_client=SpyLanguageLLM(),
        warmup=False,
    )
    app = create_app(runtime_factory=lambda: rt, app_settings=cfg)

    with TestClient(app) as client:
        _, hdrs = _register_user(client, "lang_fix@example.com")
        client.post(
            "/api/ingest",
            headers=hdrs,
            data={"visibility": "private"},
            files={"file": ("TAI_Chap1.txt", b"Chapter 1 pixel resolution fundamentals.", "text/plain")},
        )
        client.post(
            "/api/ingest",
            headers=hdrs,
            data={"visibility": "private"},
            files={
                "file": (
                    "TAI_Chap3.txt",
                    b"La segmentation d'images partitionne une image en regions.",
                    "text/plain",
                )
            },
        )

        # Typo 'sumerize the chp 3 but in english' enters overview mode & targets TAI_Chap3.txt
        ov = client.post(
            "/api/query",
            headers=hdrs,
            json={"question": "sumerize the chp 3 but in english"},
        )
        assert ov.status_code == 200
        assert ov.json()["evidence_found"] is True
        assert {c["file_name"] for c in ov.json()["citations"]} == {"TAI_Chap3.txt"}

        # Multi-turn directive follow-up: 'no in english' rewrites for search AND preserves instruction for LLM
        t1 = client.post(
            "/api/query",
            headers=hdrs,
            json={"question": "What is segmentation dimage?"},
        )
        assert t1.status_code == 200 and t1.json()["evidence_found"] is True
        conv_id = t1.json()["conversation_id"]

        captured_prompts.clear()
        t2 = client.post(
            "/api/query",
            headers=hdrs,
            json={"conversation_id": conv_id, "question": "no in english"},
        )
        assert t2.status_code == 200
        t2_body = t2.json()
        assert t2_body["evidence_found"] is True
        assert t2_body["rewritten_query"] == "What is image segmentation?"
        # Last LLM prompt received BOTH rewritten search query and user's 'no in english' instruction
        assert "no in english" in captured_prompts[-1]
        assert "What is image segmentation?" in captured_prompts[-1]


# =============================================================================
# Phase C: HttpOnly Cookies, CSRF, Security Headers, Rate Limits, Metrics & Admin
# =============================================================================


def test_httponly_cookie_auth_csrf_protection_and_logout(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": "cookie_user@example.com", "password": "StrongPass123!"},
        )
        assert reg.status_code == 201
        assert cfg.AUTH_COOKIE_NAME in client.cookies
        csrf_val = client.cookies.get(cfg.CSRF_COOKIE_NAME)
        assert csrf_val

        # Cookie auth works for GET without Bearer header
        me_resp = client.get("/api/auth/me")
        assert me_resp.status_code == 200
        assert me_resp.json()["email"] == "cookie_user@example.com"

        # Cookie-authenticated POST without X-CSRF-Token is rejected (403)
        no_csrf = client.post("/api/query", json={"question": "Hello?"})
        assert no_csrf.status_code == 403
        assert "csrf" in no_csrf.text.lower()

        # Cookie-authenticated POST WITH valid X-CSRF-Token succeeds
        with_csrf = client.post(
            "/api/query",
            headers={"X-CSRF-Token": csrf_val},
            json={"question": "Hello?"},
        )
        assert with_csrf.status_code == 200

        # Logout revokes session & clears cookies
        saved_cookie = client.cookies.get(cfg.AUTH_COOKIE_NAME)
        out = client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_val})
        assert out.status_code == 200
        assert client.get("/api/auth/me").status_code == 401
        # Replay of old cookie token still rejected due to bumped token_version
        client.cookies.set(cfg.AUTH_COOKIE_NAME, saved_cookie or "")
        assert client.get("/api/auth/me").status_code == 401


def test_security_headers_prod_cors_guard_and_auth_rate_limit(tmp_path: Path):
    bad_prod = _make_settings(
        tmp_path,
        ENVIRONMENT="production",
        AUTH_SECRET_KEY="P" * 32,
        CORS_ORIGINS="*",
    )
    with pytest.raises(RuntimeError, match="CORS_ORIGINS"):
        create_app(app_settings=bad_prod)

    cfg = _make_settings(
        tmp_path,
        ENVIRONMENT="production",
        AUTH_SECRET_KEY="S" * 32,
        CORS_ORIGINS="https://app.example.com",
        AUTH_RATE_LIMIT_PER_MINUTE=2,
        RATE_LIMIT_REQUESTS_PER_MINUTE=0,
        INGEST_RATE_LIMIT_PER_MINUTE=0,
    )
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.headers.get("X-Content-Type-Options") == "nosniff"
        assert h.headers.get("X-Frame-Options") == "DENY"
        assert "Strict-Transport-Security" in h.headers

        # Auth rate limiter caps repeated login/register bursts independently of query limiter
        client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "WrongPass123!"})
        client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "WrongPass123!"})
        blocked = client.post(
            "/api/auth/login",
            headers={"X-Forwarded-For": "10.0.0.99"},
            json={"email": "nobody@example.com", "password": "WrongPass123!"},
        )
        assert blocked.status_code == 429


def test_metrics_and_admin_user_session_revocation(tmp_path: Path):
    cfg = _make_settings(tmp_path, METRICS_PUBLIC=False)
    factory, *_ = _mock_runtime_factory(tmp_path, settings_override=cfg)
    app = create_app(runtime_factory=factory, app_settings=cfg)

    with TestClient(app) as client:
        # /metrics requires auth when METRICS_PUBLIC=False
        assert client.get("/metrics").status_code == 401

        alice, alice_hdrs = _register_user(client, "c_admin@example.com")
        bob, bob_hdrs = _register_user(client, "c_member@example.com")
        assert alice["role"] == "admin"
        assert bob["role"] == "user"

        client.post(
            "/api/ingest",
            headers=alice_hdrs,
            data={"visibility": "shared"},
            files={"file": ("ops_doc.txt", b"Alpha beacon frequency is 440Hz.", "text/plain")},
        )
        client.post("/api/query", headers=alice_hdrs, json={"question": "What is the alpha beacon frequency?"})
        client.post("/api/query", headers=alice_hdrs, json={"question": "What is the alpha beacon frequency?"})
        client.post("/api/query", headers=alice_hdrs, json={"question": "Unrelated medical ibuprofen question?"})

        m_json = client.get("/api/metrics", headers=alice_hdrs).json()
        assert m_json["ingest_commits_total"] == 1
        assert m_json["rag_queries_total"] == 3
        assert m_json["rag_cache_hits_total"] == 1
        assert m_json["rag_cache_misses_total"] == 2
        assert m_json["rag_evidence_rejections_total"] == 1

        prom = client.get("/metrics", headers=alice_hdrs)
        assert prom.status_code == 200
        assert "ragflow_rag_cache_hits_total 1" in prom.text

        # Non-admin blocked from admin user list / revocation
        assert client.get("/api/admin/users", headers=bob_hdrs).status_code == 403
        assert client.post(f"/api/admin/users/{alice['id']}/revoke", headers=bob_hdrs).status_code == 403

        users_res = client.get("/api/admin/users", headers=alice_hdrs)
        assert users_res.status_code == 200
        assert "password_hash" not in users_res.text
        assert users_res.json()["total_users"] == 2

        rev = client.post(f"/api/admin/users/{bob['id']}/revoke", headers=alice_hdrs)
        assert rev.status_code == 200
        assert rev.json()["token_version"] == 2
        assert client.get("/api/auth/me", headers=bob_hdrs).status_code == 401







