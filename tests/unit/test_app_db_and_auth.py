"""Unit tests for SQLite AppDatabase and auth primitives (Phase 05 Stage 1)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ragflow.auth import (
    InvalidTokenError,
    TokenManager,
    hash_password,
    resolve_auth_secret,
    verify_password,
)
from ragflow.config import Settings
from ragflow.storage.app_db import AppDatabase, DuplicateEmailError


def test_password_hashing_and_verification():
    pw = "SuperSecret123!"
    h1 = hash_password(pw)
    h2 = hash_password(pw)
    assert h1 != h2
    assert verify_password(pw, h1) is True
    assert verify_password("wrong-pass", h1) is False

    with pytest.raises(ValueError, match="at least 8"):
        hash_password("short")


def test_token_manager_issue_verify_tamper_and_expiry():
    mgr = TokenManager("unit-test-secret", default_ttl_minutes=60)
    token = mgr.create_access_token(
        user_id="u-1",
        email="alice@example.com",
        role="admin",
        token_version=1,
    )
    claims = mgr.verify_access_token(token)
    assert claims.sub == "u-1"
    assert claims.email == "alice@example.com"
    assert claims.role == "admin"
    assert claims.ver == 1

    # Tampered token must fail
    payload_part, sig_part = token.split(".", 1)
    tampered = f"{payload_part}.{'A' * len(sig_part)}"
    with pytest.raises(InvalidTokenError):
        mgr.verify_access_token(tampered)

    # Expired token must fail
    expired = mgr.create_access_token(
        user_id="u-1",
        email="alice@example.com",
        role="admin",
        token_version=1,
        ttl_minutes=-1,
    )
    with pytest.raises(InvalidTokenError, match="expired"):
        mgr.verify_access_token(expired)


def test_resolve_auth_secret_enforces_production_requirement():
    prod_cfg = Settings(ENVIRONMENT="production", AUTH_SECRET_KEY="")
    with pytest.raises(RuntimeError, match="AUTH_SECRET_KEY"):
        resolve_auth_secret(prod_cfg)

    dev_cfg = Settings(ENVIRONMENT="development", AUTH_SECRET_KEY="")
    dev_secret = resolve_auth_secret(dev_cfg)
    assert len(dev_secret) >= 24


def test_app_db_atomic_first_admin_and_duplicate_email(tmp_path: Path):
    db = AppDatabase(tmp_path / "app.db")
    try:
        def register(idx: int):
            return db.create_user(f"user{idx}@example.com", hash_password("Password123!"))

        with ThreadPoolExecutor(max_workers=6) as pool:
            users = list(pool.map(register, range(6)))

        admins = [u for u in users if u.role == "admin"]
        regulars = [u for u in users if u.role == "user"]
        assert len(admins) == 1
        assert len(regulars) == 5

        with pytest.raises(DuplicateEmailError):
            db.create_user("USER0@example.com", hash_password("Password123!"))

        new_ver = db.increment_token_version(admins[0].id)
        assert new_ver == 2
        reloaded = db.get_user_by_id(admins[0].id)
        assert reloaded is not None and reloaded.token_version == 2
    finally:
        db.close()


def test_app_db_documents_visibility_and_conversation_cascade(tmp_path: Path):
    db = AppDatabase(tmp_path / "app.db")
    try:
        alice = db.create_user("alice@example.com", hash_password("Password123!"))
        bob = db.create_user("bob@example.com", hash_password("Password123!"))

        db.upsert_document(
            doc_id="doc_shared",
            owner_id=alice.id,
            visibility="shared",
            file_name="company.pdf",
            checksum="chk1",
            file_size_bytes=1024,
            chunk_count=5,
        )
        db.upsert_document(
            doc_id="doc_alice_priv",
            owner_id=alice.id,
            visibility="private",
            file_name="alice_notes.txt",
            checksum="chk2",
            file_size_bytes=256,
            chunk_count=2,
        )
        db.upsert_document(
            doc_id="doc_bob_priv",
            owner_id=bob.id,
            visibility="private",
            file_name="bob_notes.txt",
            checksum="chk3",
            file_size_bytes=512,
            chunk_count=3,
        )

        alice_docs = {d.doc_id for d in db.list_accessible_documents(alice.id)}
        bob_docs = {d.doc_id for d in db.list_accessible_documents(bob.id)}
        bob_priv = {d.doc_id for d in db.list_accessible_documents(bob.id, visibility="private")}

        assert alice_docs == {"doc_shared", "doc_alice_priv"}
        assert bob_docs == {"doc_shared", "doc_bob_priv"}
        assert bob_priv == {"doc_bob_priv"}

        conv = db.create_conversation(bob.id, "Policy question")
        db.add_message(conversation_id=conv.id, role="user", content="What is the SLA?")
        db.add_message(
            conversation_id=conv.id,
            role="assistant",
            content="The SLA is 99.9%.",
            evidence_found=True,
            citations=[{"file_name": "company.pdf", "page_number": 1}],
            context_used=["SLA is 99.9%"],
            retrieval_scores=[3.2],
            telemetry={"latency_ms": 420.0},
        )
        msgs = db.list_messages(conv.id)
        assert len(msgs) == 2
        assert msgs[1].citations[0]["file_name"] == "company.pdf"

        # Non-owner cannot delete Bob's conversation
        assert db.delete_conversation(conv.id, alice.id) is False
        assert db.delete_conversation(conv.id, bob.id) is True
        assert db.list_messages(conv.id) == []
    finally:
        db.close()


def test_dev_secret_persists_across_restarts_and_cli_system_preserves_first_admin(tmp_path: Path):
    cfg1 = Settings(
        ENVIRONMENT="development",
        AUTH_SECRET_KEY="",
        APP_DB_PATH=str(tmp_path / "app.db"),
    )
    cfg2 = Settings(
        ENVIRONMENT="development",
        AUTH_SECRET_KEY="",
        APP_DB_PATH=str(tmp_path / "app.db"),
    )
    s1 = resolve_auth_secret(cfg1)
    s2 = resolve_auth_secret(cfg2)
    assert s1 == s2
    assert len(s1) >= 24

    mgr1 = TokenManager(s1)
    mgr2 = TokenManager(s2)
    tok = mgr1.create_access_token(user_id="u1", email="a@example.com", role="admin", token_version=1)
    assert mgr2.verify_access_token(tok).sub == "u1"

    db = AppDatabase(tmp_path / "app.db")
    try:
        sys_user = db.ensure_system_user()
        assert sys_user.role == "user"
        assert verify_password("!disabled-system-account", sys_user.password_hash) is False

        first_human = db.create_user("firsthuman@example.com", hash_password("Password123!"))
        assert first_human.role == "admin"
    finally:
        db.close()


def test_app_db_ingestion_jobs_and_stale_recovery(tmp_path: Path):
    db = AppDatabase(tmp_path / "jobs.db")
    try:
        u1 = db.create_user("jobs_owner@example.com", hash_password("Password123!"))
        j1 = db.create_ingestion_job(
            doc_id="doc_j1",
            owner_id=u1.id,
            visibility="private",
            file_name="queued.txt",
            status="queued",
        )
        j2 = db.create_ingestion_job(
            doc_id="doc_j2",
            owner_id=u1.id,
            visibility="shared",
            file_name="processing.txt",
            status="processing",
        )
        j3 = db.create_ingestion_job(
            doc_id="doc_j3",
            owner_id=u1.id,
            visibility="shared",
            file_name="done.txt",
            status="ready",
        )
        assert len(db.list_ingestion_jobs(u1.id)) == 3

        recovered = db.mark_stale_jobs_failed()
        assert recovered == 2

        assert db.get_ingestion_job(j1.job_id).status == "failed"  # type: ignore[union-attr]
        assert db.get_ingestion_job(j2.job_id).status == "failed"  # type: ignore[union-attr]
        assert db.get_ingestion_job(j3.job_id).status == "ready"  # type: ignore[union-attr]
    finally:
        db.close()


def test_production_secret_min_length_bounded_rate_limiter_and_list_users(tmp_path: Path):
    from ragflow.middleware import SlidingWindowRateLimiter

    weak_prod = Settings(ENVIRONMENT="production", AUTH_SECRET_KEY="short-weak-key")
    with pytest.raises(RuntimeError, match="32 characters"):
        resolve_auth_secret(weak_prod)

    strong_prod = Settings(ENVIRONMENT="production", AUTH_SECRET_KEY="A" * 32)
    assert resolve_auth_secret(strong_prod) == "A" * 32

    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0, max_buckets=2)
    assert limiter.check("ip1")[0] is True
    assert limiter.check("ip2")[0] is True
    assert limiter.check("ip3")[0] is True
    assert len(limiter._buckets) <= 2

    db = AppDatabase(tmp_path / "users_list.db")
    try:
        db.ensure_system_user()
        db.create_user("admin@example.com", hash_password("Password123!"))
        db.create_user("member@example.com", hash_password("Password123!"))
        listed = db.list_users()
        assert [u.email for u in listed] == ["admin@example.com", "member@example.com"]
    finally:
        db.close()


