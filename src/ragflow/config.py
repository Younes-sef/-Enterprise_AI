from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Unified application configuration validated with Pydantic Settings."""

    # --- Environment ---
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"

    # --- Storage & Vector Database ---
    VECTOR_STORE_MODE: str = "local"
    QDRANT_STORAGE_PATH: str = "./data/qdrant_storage"
    QDRANT_COLLECTION_NAME: str = "ragflow_documents"

    # --- Ingestion & Batching ---
    EMBEDDING_BATCH_SIZE: int = 64
    MAX_FILE_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: str = ".txt,.md,.pdf,.docx"

    # --- Text Cleaning & Structural Chunking ---
    MIN_FOOTER_REPEAT_PAGES: int = 3
    MAX_FOOTER_PHRASE_TOKENS: int = 20
    STRUCTURE_CHUNK_MAX_TOKENS: int = 500
    STRUCTURE_CHUNK_OVERLAP: int = 50
    DOCX_EXTENSION: str = ".docx"

    # --- Embedding Provider ---
    EMBEDDING_PROVIDER: str = "fastembed"
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"

    # --- Generation LLM Provider ---
    LLM_PROVIDER: str = "mock"
    GEMINI_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    LLM_MODEL_NAME: str = "gemini-1.5-flash"
    LLM_TEMPERATURE: float = 0.0

    # --- Basic Retrieval & Evidence Threshold ---
    DEFAULT_TOP_K: int = 5
    SCORE_THRESHOLD: float = 0.60

    # --- Sparse Retrieval (BM25) ---
    BM25_STORAGE_PATH: str = "./data/bm25_storage"
    BM25_K1: float = 1.5
    BM25_B: float = 0.75

    # --- Hybrid Candidate Pools & RRF ---
    DENSE_TOP_K: int = 25
    SPARSE_TOP_K: int = 25
    RRF_K: int = 60
    RRF_TOP_K: int = 4

    # --- Cross-Encoder Re-ranking & Calibrated Evidence Gate ---
    ENABLE_RERANKING: bool = True
    RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3-int8"
    RERANK_TOP_K: int = 5
    RERANKER_SCORE_THRESHOLD: float = -4.0

    # --- Sibling Window Context Expansion ---
    ENABLE_CONTEXT_EXPANSION: bool = True
    CONTEXT_EXPANSION_WINDOW: int = 2

    # --- FastAPI & Upload Service ---
    UPLOAD_STORAGE_PATH: str = "./data/uploads"
    API_HOST: str = "127.0.0.1"
    API_PORT: int = 8000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def allowed_extensions_list(self) -> list[str]:
        return [ext.strip().lower() for ext in self.ALLOWED_EXTENSIONS.split(",") if ext.strip()]

    @property
    def qdrant_path(self) -> Path:
        return Path(self.QDRANT_STORAGE_PATH).resolve()

    @property
    def bm25_path(self) -> Path:
        return Path(self.BM25_STORAGE_PATH).resolve()

    @property
    def upload_path(self) -> Path:
        return Path(self.UPLOAD_STORAGE_PATH).resolve()


# Singleton instance for system-wide configuration
settings = Settings()
