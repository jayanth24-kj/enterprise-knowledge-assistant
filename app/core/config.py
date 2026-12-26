from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Enterprise Knowledge Assistant"
    app_env: Literal["development", "testing", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = "http://localhost:5173"

    # Microsoft Entra ID authentication
    entra_tenant_id: str | None = None
    entra_api_client_id: str | None = None
    entra_frontend_client_id: str | None = None
    entra_required_scope: str = "access_as_user"

    # LLM provider configuration
    llm_primary_provider: Literal["nvidia", "groq", "gemini"] = "nvidia"
    llm_fallback_providers: str = "groq,gemini"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=45, ge=5, le=180)
    llm_external_data_enabled: bool = False
    # Allows only extraction instructions to be sent for field-schema generation.
    extraction_schema_external_data_enabled: bool = False

    nvidia_api_key: str | None = None
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str | None = None

    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str | None = None

    gemini_api_key: str | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model: str | None = None

    # Optional Azure OpenAI compatibility
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: str | None = None
    azure_openai_api_version: str | None = None
    azure_openai_chat_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None

    # Embedding provider configuration
    embedding_provider: Literal["local_onnx", "nvidia"] = "local_onnx"
    embedding_external_data_enabled: bool = False
    local_embedding_model_repo: str = "sentence-transformers/all-MiniLM-L6-v2"
    local_embedding_max_length: int = Field(default=256, ge=8, le=512)
    local_chroma_collection_name: str = "enterprise_documents_minilm_l6_v2"
    embedding_timeout_seconds: int = Field(default=45, ge=5, le=180)
    embedding_batch_size: int = Field(default=16, ge=1, le=64)
    embedding_max_retries: int = Field(default=2, ge=0, le=5)
    # Vector database and embeddings
    chroma_persist_directory: Path = Path("./data/chroma")
    chroma_collection_name: str = "enterprise_documents"
    embedding_model: str = "nvidia/nemotron-3.5-embed-1b"
    embedding_dimension: int = Field(default=2048, ge=1, le=8192)

    # Document processing
    max_upload_size_mb: int = Field(default=25, ge=1, le=100)
    chunk_size: int = Field(default=1000, ge=100, le=10000)
    chunk_overlap: int = Field(default=150, ge=0)
    ingestion_batch_size: int = Field(default=64, ge=1, le=512)

    # Retrieval quality
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    relevance_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    pdf_max_pages: int = Field(default=500, ge=1, le=5000)
    pdf_max_page_chars: int = Field(default=250000, ge=1000, le=2000000)
    pdf_max_extracted_chars: int = Field(default=5000000, ge=1000, le=20000000)

    # Optional local ONNX cross-encoder reranking
    local_reranker_min_relevance_score: float = Field(
        default=0.30, ge=0.0, le=1.0
    )
    local_reranker_enabled: bool = False
    local_reranker_model_repo: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    local_reranker_max_length: int = Field(default=256, ge=32, le=512)
    local_reranker_batch_size: int = Field(default=8, ge=1, le=32)
    local_reranker_score_threshold: float = Field(default=0.0, ge=-100.0, le=100.0)

    @property
    def entra_auth_configured(self) -> bool:
        """Return whether all required Entra application identifiers exist."""
        return all(
            value and value.strip()
            for value in (
                self.entra_tenant_id,
                self.entra_api_client_id,
                self.entra_frontend_client_id,
            )
        )

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def provider_order(self) -> list[str]:
        candidates = [
            self.llm_primary_provider,
            *[provider.strip().lower() for provider in self.llm_fallback_providers.split(",")],
        ]

        return list(
            dict.fromkeys(
                provider for provider in candidates if provider in {"nvidia", "groq", "gemini"}
            )
        )

    @property
    def azure_chat_configured(self) -> bool:
        return all(
            [
                self.azure_openai_endpoint,
                self.azure_openai_api_key,
                self.azure_openai_api_version,
                self.azure_openai_chat_deployment,
            ]
        )

    @model_validator(mode="after")
    def validate_chunk_overlap(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
