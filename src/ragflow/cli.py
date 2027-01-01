"""Thin argparse CLI entrypoint for ragFlow ingestion, querying, and serving."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence

from ragflow.config import Settings, settings as default_settings
from ragflow.services.security.validator import SecurityError


def _collect_target_files(target: Path, allowed_extensions: set[str]) -> list[Path]:
    """Resolve a single file or recursively collect supported files under a directory."""
    if target.is_file():
        return [target]
    files = [
        p
        for p in sorted(target.rglob("*"))
        if p.is_file() and p.suffix.lower() in allowed_extensions
    ]
    return files


def _build_parser(cfg: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragflow",
        description="ragFlow CLI for document ingestion, hybrid RAG queries, and FastAPI serving.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_p = subparsers.add_parser("ingest", help="Ingest a document file or directory.")
    ingest_p.add_argument("path", help="Path to a supported document file or directory.")
    ingest_p.add_argument(
        "--visibility",
        choices=["shared", "private"],
        default="shared",
        help="Document visibility stored in SQLite catalog (default: shared).",
    )
    ingest_p.add_argument(
        "--owner",
        default=None,
        help="Optional registered user email to assign as document owner.",
    )

    subparsers.add_parser("documents", help="List indexed documents and catalog metadata.")

    delete_p = subparsers.add_parser("delete", help="Delete an indexed document by doc_id.")
    delete_p.add_argument("doc_id", help="Exact 64-character document ID to remove.")

    reindex_p = subparsers.add_parser(
        "reindex",
        help="Re-index one retained document or all retained documents from source.",
    )
    reindex_p.add_argument("doc_id", nargs="?", default=None, help="Document ID to re-index.")
    reindex_p.add_argument(
        "--all",
        action="store_true",
        help="Re-index every document with a retained source file.",
    )

    query_p = subparsers.add_parser("query", help="Ask a question against indexed documents.")
    query_p.add_argument("question", help="User question to answer.")
    query_p.add_argument(
        "--no-rerank",
        action="store_true",
        help="Bypass cross-encoder reranking and use RRF + cosine gate fallback.",
    )

    serve_p = subparsers.add_parser("serve", help="Start the FastAPI HTTP server.")
    serve_p.add_argument("--host", default=cfg.API_HOST, help=f"Bind host (default: {cfg.API_HOST}).")
    serve_p.add_argument(
        "--port",
        type=int,
        default=cfg.API_PORT,
        help=f"Bind port (default: {cfg.API_PORT}).",
    )
    serve_p.add_argument(
        "--workers",
        type=int,
        default=cfg.API_WORKERS,
        help=f"Uvicorn worker count (remote Qdrant allows >1; local forces 1, default: {cfg.API_WORKERS}).",
    )
    return parser


def _is_qdrant_lock_error(exc: Exception) -> bool:
    """Detect SQLite/portalocker contention when another process holds Qdrant Local storage."""
    msg = str(exc).lower()
    lock_markers = (
        "already accessed by another instance",
        "portalocker",
        "lock",
    )
    return isinstance(exc, BlockingIOError) or any(marker in msg for marker in lock_markers)


def _format_cli_error(action: str, exc: Exception) -> str:
    if _is_qdrant_lock_error(exc):
        return (
            f"Error: Qdrant local storage is locked by another process during {action} "
            "(for example, 'ragflow serve'). Stop the running server or use the HTTP API instead."
        )
    return f"{action} failed: {exc}"


def _cmd_ingest(
    path_str: str,
    visibility: str,
    owner_email: Optional[str],
    runtime_factory: Callable[..., object],
    cfg: Settings,
) -> int:
    target = Path(path_str).resolve()
    if not target.exists():
        print(f"Error: path does not exist: {target}", file=sys.stderr)
        return 1

    allowed = set(cfg.allowed_extensions_list)
    files = _collect_target_files(target, allowed)
    if not files:
        print(
            f"Error: no supported files found under '{target}' (allowed: {sorted(allowed)})",
            file=sys.stderr,
        )
        return 1

    base_dir = target if target.is_dir() else target.parent
    try:
        with runtime_factory(app_settings=cfg, allowed_base_dir=base_dir, warmup=False) as runtime:
            for file_path in files:
                outcome = runtime.ingest_file(
                    file_path,
                    visibility=visibility,
                    owner_email=owner_email,
                )
                status = "unchanged (skipped)" if outcome.skipped_unchanged else "indexed"
                print(
                    f"{outcome.file_name}: {outcome.chunks_indexed} chunks [{status}] "
                    f"(doc_id={outcome.doc_id[:12]}, visibility={visibility})"
                )
        return 0
    except (SecurityError, ValueError, FileNotFoundError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(_format_cli_error("Ingestion", exc), file=sys.stderr)
        return 1


def _cmd_documents(runtime_factory: Callable[..., object], cfg: Settings) -> int:
    try:
        with runtime_factory(app_settings=cfg, warmup=False) as runtime:
            docs = runtime.list_documents()
            db = getattr(runtime, "app_db", None)
            if not docs:
                print("No indexed documents.")
                return 0
            for doc in docs:
                db_rec = db.get_document(doc["doc_id"]) if db is not None else None
                vis = db_rec.visibility if db_rec else "untracked"
                owner = (db_rec.owner_email or db_rec.owner_id) if db_rec else "-"
                print(
                    f"{doc['doc_id']} | {doc['file_name']} | chunks={doc['chunk_count']} "
                    f"| visibility={vis} | owner={owner}"
                )
        return 0
    except Exception as exc:
        print(_format_cli_error("Listing documents", exc), file=sys.stderr)
        return 1


def _cmd_delete(doc_id: str, runtime_factory: Callable[..., object], cfg: Settings) -> int:
    try:
        with runtime_factory(app_settings=cfg, warmup=False) as runtime:
            runtime.delete_document(doc_id, actor_role="admin")
            print(f"Deleted document {doc_id}")
        return 0
    except Exception as exc:
        print(_format_cli_error("Delete", exc), file=sys.stderr)
        return 1


def _cmd_reindex(
    doc_id: Optional[str],
    all_docs: bool,
    runtime_factory: Callable[..., object],
    cfg: Settings,
) -> int:
    if not doc_id and not all_docs:
        print("Error: specify <doc_id> or --all.", file=sys.stderr)
        return 1
    try:
        with runtime_factory(app_settings=cfg, warmup=False) as runtime:
            if all_docs:
                docs = runtime.list_documents()
                for doc in docs:
                    out = runtime.reindex_document(doc["doc_id"], actor_role="admin")
                    print(f"Re-indexed {out.file_name}: {out.chunks_indexed} chunks (doc_id={out.doc_id[:12]})")
            else:
                assert doc_id is not None
                out = runtime.reindex_document(doc_id, actor_role="admin")
                print(f"Re-indexed {out.file_name}: {out.chunks_indexed} chunks (doc_id={out.doc_id[:12]})")
        return 0
    except Exception as exc:
        print(_format_cli_error("Re-index", exc), file=sys.stderr)
        return 1


def _cmd_query(
    question: str,
    no_rerank: bool,
    runtime_factory: Callable[..., object],
    cfg: Settings,
) -> int:
    cleaned = question.strip()
    if not cleaned:
        print("Error: question must not be empty.", file=sys.stderr)
        return 1

    try:
        with runtime_factory(
            app_settings=cfg,
            enable_reranking=False if no_rerank else None,
            warmup=True,
        ) as runtime:
            resp = runtime.query(cleaned)
    except Exception as exc:
        print(_format_cli_error("Query", exc), file=sys.stderr)
        return 1

    print(f"Evidence Found: {resp.evidence_found}")
    print(f"Answer:\n{resp.answer}")
    if resp.citations:
        cite_labels = [
            f"{c.file_name}" + (f" (Page {c.page_number})" if c.page_number is not None else "")
            for c in resp.citations
        ]
        print(f"Citations: {', '.join(cite_labels)}")
    print(
        f"Telemetry: latency={resp.telemetry.latency_ms}ms, "
        f"tokens={resp.telemetry.total_tokens}"
    )
    return 0


def _cmd_serve(host: str, port: int, cfg: Settings, workers: Optional[int] = None) -> int:
    if port <= 0 or port > 65535:
        print(f"Error: invalid port {port}. Must be between 1 and 65535.", file=sys.stderr)
        return 1
    mode = cfg.VECTOR_STORE_MODE.strip().lower()
    requested_workers = max(1, workers if workers is not None else cfg.API_WORKERS)
    if mode == "local":
        effective_workers = 1
    elif mode == "remote":
        effective_workers = requested_workers
    else:
        print(
            f"Error: unsupported VECTOR_STORE_MODE '{cfg.VECTOR_STORE_MODE}'. "
            "Expected 'local' or 'remote'.",
            file=sys.stderr,
        )
        return 1

    import uvicorn

    # Qdrant Local SQLite requires single-worker mode (workers=1)
    uvicorn.run("ragflow.api:app", host=host, port=port, workers=effective_workers)
    return 0


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    runtime_factory: Optional[Callable[..., object]] = None,
    app_settings: Optional[Settings] = None,
) -> int:
    """CLI entrypoint parsing subcommands before touching heavy runtime dependencies."""
    cfg = app_settings or default_settings
    parser = _build_parser(cfg)
    args = parser.parse_args(argv)

    def default_factory(**kwargs):
        from ragflow.runtime import create_runtime

        return create_runtime(**kwargs)

    factory = runtime_factory or default_factory

    if args.command == "ingest":
        return _cmd_ingest(args.path, args.visibility, args.owner, factory, cfg)
    if args.command == "documents":
        return _cmd_documents(factory, cfg)
    if args.command == "delete":
        return _cmd_delete(args.doc_id, factory, cfg)
    if args.command == "reindex":
        return _cmd_reindex(args.doc_id, args.all, factory, cfg)
    if args.command == "query":
        return _cmd_query(args.question, args.no_rerank, factory, cfg)
    if args.command == "serve":
        return _cmd_serve(args.host, args.port, cfg, getattr(args, "workers", None))

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
