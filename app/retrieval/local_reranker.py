"""Local CPU ONNX cross-encoder for document candidate reranking."""

import logging
import math
from functools import lru_cache

from app.core.config import Settings

logger = logging.getLogger(__name__)


class RerankerError(RuntimeError):
    """Raised when local reranking cannot be completed."""


class LocalONNXReranker:
    """Score query-passage pairs using a local ONNX cross-encoder."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            model_path = hf_hub_download(
                repo_id=settings.local_reranker_model_repo,
                filename="onnx/model_quint8_avx2.onnx",
            )
            tokenizer_path = hf_hub_download(
                repo_id=settings.local_reranker_model_repo,
                filename="tokenizer.json",
            )

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2

            self.session = ort.InferenceSession(
                model_path,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )

            if "CPUExecutionProvider" not in self.session.get_providers():
                raise RerankerError("CPU ONNX execution provider is unavailable.")

            self.tokenizer = Tokenizer.from_file(tokenizer_path)

            pad_id = self.tokenizer.token_to_id("[PAD]")
            if pad_id is None:
                raise RerankerError("Reranker tokenizer has no padding token.")

            self.pad_id = pad_id
            self.output_name = self.session.get_outputs()[0].name

            self.input_names = {item.name for item in self.session.get_inputs()}

            required_inputs = {
                "input_ids",
                "attention_mask",
                "token_type_ids",
            }

            if not required_inputs.issubset(self.input_names):
                raise RerankerError("Reranker model input signature is invalid.")

            logger.info("Local ONNX reranker initialized | provider=CPUExecutionProvider")

        except RerankerError:
            raise
        except Exception as exc:
            raise RerankerError("Unable to initialize the local ONNX reranker.") from exc

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return raw cross-encoder logits for query-passage pairs."""

        if not isinstance(query, str) or not query.strip():
            raise RerankerError("Reranker query must not be empty.")

        if not isinstance(passages, list):
            raise RerankerError("Reranker passages must be a list.")

        if any(not isinstance(item, str) for item in passages):
            raise RerankerError("Reranker passage content is invalid.")

        if not passages:
            return []

        try:
            import numpy as np

            scores = []

            for start in range(
                0,
                len(passages),
                self.settings.local_reranker_batch_size,
            ):
                batch = passages[start : start + self.settings.local_reranker_batch_size]

                self.tokenizer.enable_truncation(max_length=self.settings.local_reranker_max_length)
                self.tokenizer.enable_padding(
                    pad_id=self.pad_id,
                    pad_token="[PAD]",
                )

                encoded = self.tokenizer.encode_batch(
                    [(query.strip(), passage) for passage in batch]
                )

                inputs = {
                    "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
                    "attention_mask": np.asarray(
                        [item.attention_mask for item in encoded], dtype=np.int64
                    ),
                    "token_type_ids": np.asarray(
                        [item.type_ids for item in encoded], dtype=np.int64
                    ),
                }

                outputs = self.session.run([self.output_name], inputs)
                batch_scores = np.asarray(outputs[0]).reshape(-1).tolist()

                if len(batch_scores) != len(batch):
                    raise RerankerError("Reranker returned an invalid score count.")

                if any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in batch_scores
                ):
                    raise RerankerError("Reranker returned invalid scores.")

                scores.extend(float(value) for value in batch_scores)

            return scores

        except RerankerError:
            raise
        except Exception as exc:
            raise RerankerError("Local ONNX reranking failed.") from exc


@lru_cache(maxsize=2)
def get_local_reranker(
    model_repo: str,
    max_length: int,
    batch_size: int,
) -> LocalONNXReranker:
    """Initialize and reuse a reranker for the configured model."""

    settings = Settings(
        _env_file=None,
        local_reranker_model_repo=model_repo,
        local_reranker_max_length=max_length,
        local_reranker_batch_size=batch_size,
    )

    return LocalONNXReranker(settings)
