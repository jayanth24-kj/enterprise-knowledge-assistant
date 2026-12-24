"""Isolated tests for the local ONNX cross-encoder reranker."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.core.config import Settings
from app.retrieval.local_reranker import LocalONNXReranker, RerankerError


class FakeEncoding:
    def __init__(self, index):
        self.ids = [101, 102 + index, 103]
        self.attention_mask = [1, 1, 1]
        self.type_ids = [0, 0, 1]


class FakeTokenizer:
    def __init__(self):
        self.truncation_lengths = []
        self.padding_calls = []
        self.encoded_pairs = []

    @classmethod
    def from_file(cls, path):
        return cls()

    def token_to_id(self, token):
        return 0 if token == "[PAD]" else None

    def enable_truncation(self, max_length):
        self.truncation_lengths.append(max_length)

    def enable_padding(self, **kwargs):
        self.padding_calls.append(kwargs)

    def encode_batch(self, pairs):
        self.encoded_pairs.extend(pairs)
        return [FakeEncoding(i) for i in range(len(pairs))]


class FakeSession:
    def __init__(self, scores=None, providers=None):
        self.scores = scores if scores is not None else [1.5, -2.0]
        self.providers = providers or ["CPUExecutionProvider"]
        self.calls = []
        self.score_offset = 0

    def get_providers(self):
        return self.providers

    def get_outputs(self):
        return [SimpleNamespace(name="logits")]

    def get_inputs(self):
        return [
            SimpleNamespace(name="input_ids"),
            SimpleNamespace(name="attention_mask"),
            SimpleNamespace(name="token_type_ids"),
        ]

    def run(self, output_names, inputs):
        self.calls.append((output_names, inputs))
        batch_size = len(inputs["input_ids"])
        scores = self.scores[self.score_offset : self.score_offset + batch_size]
        self.score_offset += batch_size
        return [np.asarray(scores, dtype=np.float32).reshape(-1, 1)]


def install_fake_dependencies(monkeypatch, session=None):
    session = session or FakeSession()

    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions = lambda: SimpleNamespace(intra_op_num_threads=0)
    ort.InferenceSession = MagicMock(return_value=session)

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = MagicMock(side_effect=["fake-model.onnx", "fake-tokenizer.json"])

    tokenizers = types.ModuleType("tokenizers")
    tokenizers.Tokenizer = FakeTokenizer

    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "tokenizers", tokenizers)

    return session, ort, hub


def make_settings(**overrides):
    values = {
        "_env_file": None,
        "local_reranker_model_repo": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "local_reranker_max_length": 128,
        "local_reranker_batch_size": 2,
    }
    values.update(overrides)
    return Settings(**values)


def test_initializes_local_cpu_onnx_model(monkeypatch):
    session, ort, hub = install_fake_dependencies(monkeypatch)

    reranker = LocalONNXReranker(make_settings())

    assert reranker.session is session
    assert reranker.pad_id == 0
    assert reranker.output_name == "logits"
    assert "input_ids" in reranker.input_names

    ort.InferenceSession.assert_called_once()
    assert ort.InferenceSession.call_args.kwargs["providers"] == ["CPUExecutionProvider"]

    assert hub.hf_hub_download.call_count == 2


def test_scores_query_passage_pairs_in_batches(monkeypatch):
    session, _, _ = install_fake_dependencies(
        monkeypatch,
        FakeSession(scores=[2.5, 1.25, -3.0]),
    )

    reranker = LocalONNXReranker(make_settings(local_reranker_batch_size=2))

    scores = reranker.score(
        "What are the operating hours?",
        ["Passage one", "Passage two", "Passage three"],
    )

    assert scores == [2.5, 1.25, -3.0]
    assert len(session.calls) == 2

    first_inputs = session.calls[0][1]
    second_inputs = session.calls[1][1]

    assert first_inputs["input_ids"].shape[0] == 2
    assert second_inputs["input_ids"].shape[0] == 1
    assert set(first_inputs) == {
        "input_ids",
        "attention_mask",
        "token_type_ids",
    }


def test_returns_empty_list_for_empty_passages(monkeypatch):
    session, _, _ = install_fake_dependencies(monkeypatch)

    reranker = LocalONNXReranker(make_settings())

    assert reranker.score("Valid question", []) == []
    assert session.calls == []


@pytest.mark.parametrize(
    ("query", "passages"),
    [
        ("", ["passage"]),
        ("   ", ["passage"]),
        (None, ["passage"]),
        ("valid question", "not a list"),
        ("valid question", ["valid", None]),
    ],
)
def test_rejects_invalid_inputs(monkeypatch, query, passages):
    install_fake_dependencies(monkeypatch)

    reranker = LocalONNXReranker(make_settings())

    with pytest.raises(RerankerError):
        reranker.score(query, passages)


def test_rejects_unavailable_cpu_provider(monkeypatch):
    install_fake_dependencies(
        monkeypatch,
        FakeSession(providers=["AzureExecutionProvider"]),
    )

    with pytest.raises(RerankerError, match="CPU ONNX execution provider"):
        LocalONNXReranker(make_settings())


def test_rejects_missing_tokenizer_padding_token(monkeypatch):
    install_fake_dependencies(monkeypatch)

    class NoPaddingTokenizer(FakeTokenizer):
        def token_to_id(self, token):
            return None

    tokenizers = sys.modules["tokenizers"]
    tokenizers.Tokenizer = NoPaddingTokenizer

    with pytest.raises(RerankerError, match="padding token"):
        LocalONNXReranker(make_settings())


def test_rejects_invalid_model_input_signature(monkeypatch):
    session, _, _ = install_fake_dependencies(monkeypatch)

    session.get_inputs = lambda: [
        SimpleNamespace(name="input_ids"),
        SimpleNamespace(name="attention_mask"),
    ]

    with pytest.raises(RerankerError, match="input signature"):
        LocalONNXReranker(make_settings())


def test_rejects_non_finite_model_scores(monkeypatch):
    install_fake_dependencies(
        monkeypatch,
        FakeSession(scores=[float("nan")]),
    )

    reranker = LocalONNXReranker(make_settings())

    with pytest.raises(RerankerError, match="invalid scores"):
        reranker.score("Question", ["Passage"])


def test_rejects_model_score_count_mismatch(monkeypatch):
    install_fake_dependencies(
        monkeypatch,
        FakeSession(scores=[1.0]),
    )

    reranker = LocalONNXReranker(make_settings())

    with pytest.raises(RerankerError, match="score count"):
        reranker.score("Question", ["Passage one", "Passage two"])


def test_wraps_onnx_inference_failures(monkeypatch):
    session, _, _ = install_fake_dependencies(monkeypatch)

    def fail_inference(output_names, inputs):
        raise RuntimeError("simulated inference failure")

    session.run = fail_inference

    reranker = LocalONNXReranker(make_settings())

    with pytest.raises(RerankerError, match="reranking failed"):
        reranker.score("Question", ["Passage"])
