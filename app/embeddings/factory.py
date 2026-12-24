"""Create a consistent embedding provider and matching vector settings."""

from app.core.config import Settings
from app.embeddings.local_onnx import LocalONNXEmbeddings
from app.embeddings.nvidia import EmbeddingError, NvidiaEmbeddings


def create_embedding_runtime(settings: Settings):
    """Return the selected provider and its matching Chroma settings."""

    if settings.embedding_provider == "local_onnx":
        embeddings = LocalONNXEmbeddings(settings=settings)

        vector_settings = settings.model_copy(
            update={
                "embedding_dimension": LocalONNXEmbeddings.EXPECTED_DIMENSION,
                "chroma_collection_name": (settings.local_chroma_collection_name),
            }
        )

        return embeddings, vector_settings

    if settings.embedding_provider == "nvidia":
        if not settings.embedding_external_data_enabled:
            raise EmbeddingError("External embedding transmission is disabled.")

        embeddings = NvidiaEmbeddings(settings=settings)
        return embeddings, settings

    raise EmbeddingError("Unsupported embedding provider.")
