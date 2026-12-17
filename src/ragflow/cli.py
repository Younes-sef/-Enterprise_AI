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


def _cmd_ingest(path_str: str, runtime_factory: Callable[..., object], cfg: Settings) -> int:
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
                outcome = runtime.ingest_file(file_path)
                status = "unchanged (skipped)" if outcome.skipped_unchanged else "indexed"
                print(
                    f"{outcome.file_name}: {outcome.chunks_indexed} chunks [{status}] "
                    f"(doc_id={outcome.doc_id[:12]})"
                )
        return 0
    except (SecurityError, ValueError, FileNotFoundError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(_format_cli_error("Ingestion", exc), file=sys.stderr)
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


def _cmd_serve(host: str, port: int, cfg: Settings) -> int:
    if port <= 0 or port > 65535:
        print(f"Error: invalid port {port}. Must be between 1 and 65535.", file=sys.stderr)
        return 1
    if cfg.VECTOR_STORE_MODE.lower() != "local":
        print(
            f"Error: unsupported VECTOR_STORE_MODE '{cfg.VECTOR_STORE_MODE}'. "
            "Only 'local' Qdrant storage is implemented in Phase 04.",
            file=sys.stderr,
        )
        return 1

    import uvicorn

    # Qdrant Local SQLite requires single-worker mode (workers=1)
    uvicorn.run("ragflow.api:app", host=host, port=port, workers=1)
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
        return _cmd_ingest(args.path, factory, cfg)
    if args.command == "query":
        return _cmd_query(args.question, args.no_rerank, factory, cfg)
    if args.command == "serve":
        return _cmd_serve(args.host, args.port, cfg)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
