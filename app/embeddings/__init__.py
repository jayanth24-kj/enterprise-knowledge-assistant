"""Embedding provider integrations."""

from app.embeddings.nvidia import EmbeddingError, NvidiaEmbeddings

__all__ = ["EmbeddingError", "NvidiaEmbeddings"]
