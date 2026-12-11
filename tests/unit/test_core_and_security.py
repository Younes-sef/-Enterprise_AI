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
