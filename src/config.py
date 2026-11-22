import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Qdrant Vector DB Configuration
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    VECTOR_BACKEND: str = "local"  # 'local' (disk persistence) or 'server' (host/port)
    QDRANT_PATH: str = "./qdrant_data"

    # PostgreSQL Audit Database Configuration
    DATABASE_URL: str = "sqlite:///./reglens.db"

    # Document Ingestion Parser Configuration
    PARSER_TYPE: str = "local"  # 'local' (pdfplumber) or 'unstructured_api'
    UNSTRUCTURED_API_KEY: Optional[str] = ""
    UNSTRUCTURED_API_URL: str = "https://api.unstructured.io/general/v0/general"

    # Embedding Model settings
    EMBEDDING_PROVIDER: str = "fastembed"
    DENSE_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
    SPARSE_MODEL_NAME: str = "prithivida/Splade_PP_en_v1"

    # Reranker settings (none, fastembed, cohere)
    RERANKER_PROVIDER: str = "none"
    COHERE_API_KEY: Optional[str] = ""

    # LLM Configuration
    LLM_PROVIDER: str = "ollama"  # 'ollama' or 'openai_compatible'
    LLM_MODEL: str = "llama3.2:1b"
    LLM_API_KEY: Optional[str] = ""
    LLM_API_BASE: str = "http://localhost:11434/v1"

    # FastAPI server options
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # Versioned, article-level EUR-Lex corpus.
    CORPUS_VERSION: str = "v1"
    RAW_DATA_DIR: str = "data/raw"

    # Pydantic Configuration
    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
