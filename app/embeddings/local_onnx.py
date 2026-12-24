"""Privacy-preserving local ONNX text embeddings."""

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from app.core.config import Settings, get_settings
from app.embeddings.nvidia import EmbeddingError


class LocalONNXEmbeddings:
    """Generate normalized MiniLM embeddings locally on the CPU."""

    EXPECTED_DIMENSION = 384
    MODEL_FILE = "onnx/model.onnx"
    TOKENIZER_FILE = "tokenizer.json"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

        try:
            model_path = hf_hub_download(
                repo_id=self.settings.local_embedding_model_repo,
                filename=self.MODEL_FILE,
            )
            tokenizer_path = hf_hub_download(
                repo_id=self.settings.local_embedding_model_repo,
                filename=self.TOKENIZER_FILE,
            )

            options = ort.SessionOptions()
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

            self._session = ort.InferenceSession(
                model_path,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )

            if self._session.get_providers() != ["CPUExecutionProvider"]:
                raise EmbeddingError("Local embedding provider did not initialize on CPU only.")

            self._tokenizer = Tokenizer.from_file(tokenizer_path)
            self._tokenizer.enable_truncation(max_length=self.settings.local_embedding_max_length)

            pad_id = self._tokenizer.token_to_id("[PAD]")
            if pad_id is None:
                raise EmbeddingError("Local tokenizer has no padding token.")

            self._tokenizer.enable_padding(
                direction="right",
                pad_id=pad_id,
                pad_token="[PAD]",
            )

            self._input_names = {item.name for item in self._session.get_inputs()}
            self._output_name = self._session.get_outputs()[0].name

            required = {"input_ids", "attention_mask"}
            if not required.issubset(self._input_names):
                raise EmbeddingError("Local ONNX model has an unsupported input signature.")

        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Unable to initialize the local ONNX embedding model.") from exc

    @staticmethod
    def _validate_text(text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError("Embedding input must be a non-empty string.")
        return text.strip()

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        try:
            encoded = self._tokenizer.encode_batch(texts)

            inputs = {
                "input_ids": np.asarray(
                    [item.ids for item in encoded],
                    dtype=np.int64,
                ),
                "attention_mask": np.asarray(
                    [item.attention_mask for item in encoded],
                    dtype=np.int64,
                ),
            }

            if "token_type_ids" in self._input_names:
                inputs["token_type_ids"] = np.asarray(
                    [item.type_ids for item in encoded],
                    dtype=np.int64,
                )

            hidden = self._session.run(
                [self._output_name],
                inputs,
            )[0]

            if (
                hidden.ndim != 3
                or hidden.shape[0] != len(texts)
                or hidden.shape[2] != self.EXPECTED_DIMENSION
            ):
                raise EmbeddingError("Local ONNX model returned an invalid output shape.")

            mask = inputs["attention_mask"].astype(np.float32)[..., None]

            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)

            norms = np.linalg.norm(pooled, axis=1, keepdims=True)

            if (
                not np.isfinite(pooled).all()
                or not np.isfinite(norms).all()
                or np.any(norms <= 1e-12)
            ):
                raise EmbeddingError("Local model returned invalid embedding values.")

            normalized = pooled / norms

            if normalized.shape != (
                len(texts),
                self.EXPECTED_DIMENSION,
            ):
                raise EmbeddingError("Local embedding dimension mismatch.")

            return normalized.astype(np.float32).tolist()

        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Local ONNX embedding inference failed.") from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document passages in deterministic batches."""

        if not isinstance(texts, list):
            raise EmbeddingError("Document input must be a list.")

        if not texts:
            return []

        validated = [self._validate_text(text) for text in texts]
        batch_size = self.settings.embedding_batch_size

        results = []

        for start in range(0, len(validated), batch_size):
            results.extend(self._embed_batch(validated[start : start + batch_size]))

        return results

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query using the same local model."""

        validated = self._validate_text(text)
        return self._embed_batch([validated])[0]
