import uuid
import tiktoken
from typing import Iterator, List
from ragflow.core.models import ChunkMetadata, DocumentChunk
from ragflow.interfaces.contracts import TextSplitter
from ragflow.services.security.validator import PathValidator


class RecursiveTokenSplitter(TextSplitter):
    """Token-aware recursive text splitter with overlap and deterministic hashing."""

    def __init__(
        self,
        chunk_size_tokens: int = 500,
        chunk_overlap_tokens: int = 50,
        encoding_name: str = "cl100k_base",
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
    ):
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be strictly smaller than chunk_size_tokens")

        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self._encoding_name = encoding_name
        self._tokenizer = None
        self.embedding_model_name = embedding_model_name
        self.separators = ["\n\n", "\n", " ", ""]

    @property
    def tokenizer(self):
        """Lazily load tiktoken encoding on first tokenization use."""
        if self._tokenizer is None:
            self._tokenizer = tiktoken.get_encoding(self._encoding_name)
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, value) -> None:
        self._tokenizer = value

    def _split_text_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using hierarchical delimiters."""
        if not separators:
            return [text]

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            splits = list(text)
        else:
            splits = text.split(separator)

        results = []
        for s in splits:
            if not s:
                continue
            token_len = len(self.tokenizer.encode(s))
            if token_len > self.chunk_size_tokens and remaining_separators:
                results.extend(self._split_text_recursive(s, remaining_separators))
            else:
                results.append(s)

        return results

    def split(self, text: str, doc_metadata: dict) -> Iterator[DocumentChunk]:
        """Stream chunks from text using token-aware splitting with deterministic IDs."""
        if not text.strip():
            return

        raw_splits = self._split_text_recursive(text, self.separators)
        
        # Merge splits into target chunk sizes with overlap
        chunks: List[str] = []
        current_chunk_tokens: List[int] = []
        current_chunk_text = ""

        for piece in raw_splits:
            piece_tokens = self.tokenizer.encode(piece)
            
            if len(current_chunk_tokens) + len(piece_tokens) <= self.chunk_size_tokens:
                current_chunk_tokens.extend(piece_tokens)
                current_chunk_text += (" " if current_chunk_text else "") + piece
            else:
                if current_chunk_text:
                    chunks.append(current_chunk_text)
                
                # Overlap: keep the trailing tokens from previous chunk
                overlap_tokens = current_chunk_tokens[-self.chunk_overlap_tokens:] if self.chunk_overlap_tokens > 0 else []
                current_chunk_tokens = overlap_tokens + piece_tokens
                current_chunk_text = self.tokenizer.decode(current_chunk_tokens)

        if current_chunk_text and (not chunks or chunks[-1] != current_chunk_text):
            chunks.append(current_chunk_text)

        # Yield chunks with stable source doc_id and deterministic versioned chunk_ids
        checksum = doc_metadata.get("checksum", "")
        source = doc_metadata.get("source", "unknown_source")
        file_name = doc_metadata.get("file_name", "unknown_file")
        doc_id = doc_metadata.get("doc_id") or (
            PathValidator.compute_doc_id(source)
            if source and source != "unknown_source"
            else (checksum or "unknown_doc")
        )

        for idx, chunk_text in enumerate(chunks):
            token_count = len(self.tokenizer.encode(chunk_text))

            # Deterministic versioned chunk ID: UUID5 from source doc_id, content checksum, index, and text
            unique_key = f"{doc_id}:{checksum}:{idx}:{chunk_text}"
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_key))

            metadata = ChunkMetadata(
                doc_id=doc_id,
                source=source,
                file_name=file_name,
                chunk_index=idx,
                token_count=token_count,
                checksum=checksum,
                embedding_model=self.embedding_model_name,
            )

            yield DocumentChunk(
                chunk_id=chunk_id,
                content=chunk_text,
                metadata=metadata,
            )
