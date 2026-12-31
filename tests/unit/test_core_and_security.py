import pytest
from ragflow.core.models import ChunkMetadata, DocumentChunk, RetrievalResult
from ragflow.services.security.validator import PathValidator, SecurityError


def test_chunk_metadata_and_document_chunk_validation():
    metadata = ChunkMetadata(
        doc_id="doc_abc123",
        source="data/sample.txt",
        file_name="sample.txt",
        chunk_index=0,
        token_count=150,
        checksum="hash_sha256_mock",
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    chunk = DocumentChunk(
        chunk_id="chunk_001",
        content="This is sample content for testing.",
        metadata=metadata,
        embedding=[0.1, 0.2, 0.3],
    )
    assert chunk.chunk_id == "chunk_001"
    assert chunk.metadata.doc_id == "doc_abc123"
    assert chunk.metadata.tenant_id == "default"


def test_retrieval_result_score_bounds():
    metadata = ChunkMetadata(
        doc_id="doc_1",
        source="file.txt",
        file_name="file.txt",
        chunk_index=0,
        token_count=50,
        checksum="sha_val",
        embedding_model="model",
    )
    chunk = DocumentChunk(chunk_id="c1", content="Text", metadata=metadata)
    
    # Valid score
    res = RetrievalResult(chunk=chunk, similarity_score=0.85)
    assert res.similarity_score == 0.85

    # Invalid score out of bounds
    with pytest.raises(Exception):
        RetrievalResult(chunk=chunk, similarity_score=1.5)


def test_path_validator_security_guards(tmp_path):
    # Setup allowed base directory
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    
    secret_dir = tmp_path / "secret"
    secret_dir.mkdir()
    secret_file = secret_dir / "secret.txt"
    secret_file.write_text("classified content")

    valid_file = allowed_dir / "doc.txt"
    valid_file.write_text("hello enterprise rag")

    validator = PathValidator(allowed_base_dir=allowed_dir)

    # 1. Valid file passes
    resolved = validator.validate_file_path(valid_file)
    assert resolved == valid_file.resolve()

    # 2. Path traversal outside boundary raises SecurityError
    with pytest.raises(SecurityError, match="Path traversal detected"):
        validator.validate_file_path(secret_file)

    # 3. Disallowed extension raises SecurityError
    bad_ext_file = allowed_dir / "script.exe"
    bad_ext_file.write_text("binary")
    with pytest.raises(SecurityError, match="Unsupported file extension"):
        validator.validate_file_path(bad_ext_file)

    # 4. Checksum computation
    checksum = PathValidator.compute_sha256(valid_file)
    assert len(checksum) == 64

    # 5. Source doc_id stability across path representations and change on rename
    doc_id_1 = PathValidator.compute_doc_id(valid_file)
    doc_id_2 = PathValidator.compute_doc_id(str(valid_file.resolve()))
    assert doc_id_1 == doc_id_2
    assert len(doc_id_1) == 64

    renamed_file = allowed_dir / "doc_renamed.txt"
    assert PathValidator.compute_doc_id(renamed_file) != doc_id_1
    assert PathValidator.compute_doc_id("https://example.com/spec.pdf") != PathValidator.compute_doc_id(
        "https://example.com/other.pdf"
    )


def test_fastembed_service_tries_local_files_only_before_network(monkeypatch):
    from ragflow.services.embeddings import fastembed_service

    calls = []

    class FakeTextEmbedding:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            if kwargs.get("local_files_only") and len(calls) == 1:
                raise FileNotFoundError("not cached")

    monkeypatch.setattr(fastembed_service, "TextEmbedding", FakeTextEmbedding)

    svc = fastembed_service.FastEmbedService(model_name="BAAI/bge-small-en-v1.5", threads=2)
    _ = svc.model
    assert len(calls) == 2
    assert calls[0]["local_files_only"] is True
    assert "local_files_only" not in calls[1]
    assert calls[1]["threads"] == 2


def test_gemini_client_thinking_budget_and_400_fallback(monkeypatch):
    from types import SimpleNamespace
    from ragflow.services.llms import gemini_client

    seen_configs = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            seen_configs.append(config)
            if getattr(config, "thinking_config", None) is not None:
                raise RuntimeError("400 INVALID_ARGUMENT: thinking_config is not supported")
            return SimpleNamespace(
                text="OK",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=5,
                    candidates_token_count=1,
                    total_token_count=6,
                ),
            )

    class FakeClient:
        def __init__(self, api_key, http_options=None):
            self.api_key = api_key
            self.http_options = http_options
            self.models = FakeModels()

    monkeypatch.setattr(gemini_client.genai, "Client", FakeClient)

    llm = gemini_client.GeminiLLMClient(
        api_key="fake-key",
        model_name="gemini-3.5-flash-lite",
        temperature=0.0,
        thinking_budget=0,
    )
    assert llm.client.http_options is not None
    assert llm.client.http_options.timeout == 30000
    text1, telemetry1 = llm.generate("Reply OK")
    assert text1 == "OK"
    assert telemetry1.total_tokens == 6
    assert len(seen_configs) == 2
    assert seen_configs[0].thinking_config is not None
    assert seen_configs[0].thinking_config.thinking_budget == 0
    assert seen_configs[1].thinking_config is None

    # Subsequent calls skip thinking_config without another failed attempt.
    text2, _ = llm.generate("Reply OK again")
    assert text2 == "OK"
    assert len(seen_configs) == 3
    assert seen_configs[2].thinking_config is None

    assert gemini_client._is_retryable_gemini_error(RuntimeError("503 UNAVAILABLE")) is True
    assert gemini_client._is_retryable_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED")) is True
    assert gemini_client._is_retryable_gemini_error(RuntimeError("400 INVALID_ARGUMENT")) is False
    assert gemini_client._is_retryable_gemini_error(RuntimeError("404 NOT_FOUND")) is False


def test_overview_query_detection_and_followup_gating():
    from ragflow.api import _filter_grounded_history, _needs_followup_contextualization
    from ragflow.runtime import is_overview_query
    from ragflow.storage.app_db import MessageRecord

    # Positive overview queries
    assert is_overview_query("Summarize my documents") is True
    assert is_overview_query("What are these files about?") is True
    assert is_overview_query("What are my uploaded documents about?") is True
    assert is_overview_query("What is this uploaded file about?") is True
    assert is_overview_query("What are the main topics covered in my files?") is True
    assert is_overview_query("List the topics of my uploaded documents") is True
    assert is_overview_query("Give me an overview of the uploaded PDFs") is True
    assert is_overview_query("De quoi parle ce document ?") is True

    # Negative factual / OOD queries must stay on strict retrieval + Evidence Gate
    assert is_overview_query("Who won the 2022 World Cup?") is False
    assert is_overview_query("What is the resolution of TIFF?") is False
    assert is_overview_query("What is the secret password in alpha-notes?") is False
    assert is_overview_query("service overview section heading") is False

    # Follow-up rewrite gating
    assert _needs_followup_contextualization("What is the resolution of TIFF?") is False
    assert _needs_followup_contextualization("Summarize my documents") is False
    assert _needs_followup_contextualization("What does this document say about Qdrant?") is False
    assert _needs_followup_contextualization("What about its bit depth?") is True
    assert _needs_followup_contextualization("And JPEG?") is True

    # Refused Q&A turns are stripped from rewrite history
    history = [
        MessageRecord(
            id="m1", conversation_id="c1", role="user", content="Bad OOD question",
            rewritten_query=None, evidence_found=True, citations=[], context_used=[],
            retrieval_scores=[], telemetry={}, created_at="t1",
        ),
        MessageRecord(
            id="m2", conversation_id="c1", role="assistant",
            content="No relevant reference documents were found.",
            rewritten_query=None, evidence_found=False, citations=[], context_used=[],
            retrieval_scores=[], telemetry={}, created_at="t2",
        ),
        MessageRecord(
            id="m3", conversation_id="c1", role="user", content="Explain PNG",
            rewritten_query=None, evidence_found=True, citations=[], context_used=[],
            retrieval_scores=[], telemetry={}, created_at="t3",
        ),
        MessageRecord(
            id="m4", conversation_id="c1", role="assistant",
            content="PNG is lossless.",
            rewritten_query=None, evidence_found=True, citations=[], context_used=[],
            retrieval_scores=[], telemetry={}, created_at="t4",
        ),
    ]
    filtered = _filter_grounded_history(history)
    assert [m.id for m in filtered] == ["m3", "m4"]


def test_gemini_client_generate_stream_and_400_fallback(monkeypatch):
    from types import SimpleNamespace
    from ragflow.services.llms import gemini_client

    seen_configs = []

    class FakeModels:
        def generate_content_stream(self, model, contents, config):
            seen_configs.append(config)
            if getattr(config, "thinking_config", None) is not None:
                raise RuntimeError("400 INVALID_ARGUMENT: thinking_config is not supported")
            yield SimpleNamespace(text="Hello ", usage_metadata=None)
            yield SimpleNamespace(
                text="world!",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=4,
                    candidates_token_count=2,
                    total_token_count=6,
                ),
            )

    class FakeClient:
        def __init__(self, api_key, http_options=None):
            self.models = FakeModels()

    monkeypatch.setattr(gemini_client.genai, "Client", FakeClient)

    llm = gemini_client.GeminiLLMClient(
        api_key="fake-key",
        model_name="gemini-3.5-flash-lite",
        thinking_budget=0,
    )
    events = list(llm.generate_stream("Greet", system_instruction="Be brief"))
    deltas = [d for d, tel in events if d is not None]
    telems = [tel for d, tel in events if tel is not None]
    assert "".join(deltas) == "Hello world!"
    assert len(telems) == 1 and telems[0].total_tokens == 6
    assert len(seen_configs) == 2
    assert seen_configs[1].thinking_config is None
