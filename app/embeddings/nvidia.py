"""NVIDIA-hosted text embedding integration."""

import math
import time

import httpx

from app.core.config import Settings, get_settings


class EmbeddingError(RuntimeError):
    """Raised when an embedding request or response is invalid."""


class NvidiaEmbeddings:
    """Generate text embeddings using NVIDIA's OpenAI-compatible API."""

    EXPECTED_DIMENSION = 2048
    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        if not self.settings.embedding_external_data_enabled:
            raise EmbeddingError("External embedding transmission is disabled.")

        if not self.settings.nvidia_api_key:
            raise EmbeddingError("NVIDIA embedding credentials are not configured.")

        if self.settings.embedding_model != "nvidia/nemotron-3.5-embed-1b":
            raise EmbeddingError("Unsupported NVIDIA embedding model.")

        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self.settings.nvidia_base_url.rstrip("/"),
            timeout=self.settings.embedding_timeout_seconds,
        )

    def close(self) -> None:
        """Close only clients created by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "NvidiaEmbeddings":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    @staticmethod
    def _validate_text(text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError("Embedding input must be a non-empty string.")
        return text.strip()

    def _validate_response(
        self,
        payload: object,
        expected_count: int,
    ) -> list[list[float]]:
        if not isinstance(payload, dict):
            raise EmbeddingError("Invalid embedding response.")

        data = payload.get("data")
        if not isinstance(data, list) or len(data) != expected_count:
            raise EmbeddingError("Embedding response count mismatch.")

        ordered: list[list[float] | None] = [None] * expected_count

        for item in data:
            if not isinstance(item, dict):
                raise EmbeddingError("Invalid embedding response item.")

            index = item.get("index")
            vector = item.get("embedding")

            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= expected_count
                or ordered[index] is not None
            ):
                raise EmbeddingError("Invalid embedding response index.")

            if not isinstance(vector, list) or len(vector) != self.EXPECTED_DIMENSION:
                raise EmbeddingError("Embedding dimension mismatch.")

            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in vector
            ):
                raise EmbeddingError("Embedding contains invalid numeric values.")

            ordered[index] = [float(value) for value in vector]

        if any(vector is None for vector in ordered):
            raise EmbeddingError("Embedding response contains missing indexes.")

        return [vector for vector in ordered if vector is not None]

    def _request_batch(
        self,
        texts: list[str],
        input_type: str,
    ) -> list[list[float]]:
        if input_type not in {"passage", "query"}:
            raise EmbeddingError("Unsupported embedding input type.")

        payload = {
            "model": self.settings.embedding_model,
            "input": texts,
            "input_type": input_type,
            "encoding_format": "float",
            "truncate": "END",
        }

        headers = {
            "Authorization": f"Bearer {self.settings.nvidia_api_key}",
            "Content-Type": "application/json",
        }

        attempts = self.settings.embedding_max_retries + 1

        for attempt in range(attempts):
            try:
                response = self._client.post(
                    "/embeddings",
                    json=payload,
                    headers=headers,
                )

                if response.status_code in self.RETRYABLE_STATUS_CODES and attempt < attempts - 1:
                    time.sleep(min(2**attempt, 4))
                    continue

                response.raise_for_status()

                try:
                    result = response.json()
                except ValueError as exc:
                    raise EmbeddingError("Embedding provider returned invalid JSON.") from exc

                return self._validate_response(result, len(texts))

            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                raise EmbeddingError(f"Embedding provider returned HTTP status {status}.") from None

            except httpx.RequestError:
                if attempt < attempts - 1:
                    time.sleep(min(2**attempt, 4))
                    continue
                raise EmbeddingError("Embedding provider is currently unreachable.") from None

        raise EmbeddingError("Embedding request failed.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents using NVIDIA's passage input type."""
        if not isinstance(texts, list):
            raise EmbeddingError("Document input must be a list.")

        if not texts:
            return []

        validated = [self._validate_text(text) for text in texts]
        batch_size = self.settings.embedding_batch_size
        results: list[list[float]] = []

        for start in range(0, len(validated), batch_size):
            batch = validated[start : start + batch_size]
            results.extend(self._request_batch(batch, "passage"))

        return results

    def embed_query(self, text: str) -> list[float]:
        """Embed a query using NVIDIA's query input type."""
        validated = self._validate_text(text)
        return self._request_batch([validated], "query")[0]
