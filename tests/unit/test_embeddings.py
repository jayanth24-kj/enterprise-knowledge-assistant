"""Unit tests for NVIDIA embedding integration."""

import httpx
import pytest

from app.core.config import Settings
from app.embeddings.nvidia import EmbeddingError, NvidiaEmbeddings

MODEL = "nvidia/nemotron-3.5-embed-1b"
DIMENSION = 2048


def make_settings(**overrides):
    values = {
        "embedding_external_data_enabled": True,
        "embedding_model": MODEL,
        "embedding_batch_size": 2,
        "embedding_max_retries": 0,
        "nvidia_api_key": "test-secret-key",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_response(texts):
    return {
        "data": [
            {"index": index, "embedding": [float(index)] * DIMENSION}
            for index, _ in enumerate(texts)
        ]
    }


def make_client(handler):
    return httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://test.invalid/v1",
    )


def make_embeddings(handler, **settings):
    return NvidiaEmbeddings(
        settings=make_settings(**settings),
        client=make_client(handler),
    )


def test_external_transmission_disabled_by_default():
    settings = make_settings(embedding_external_data_enabled=False)
    with pytest.raises(EmbeddingError, match="disabled"):
        NvidiaEmbeddings(settings=settings)


def test_missing_credentials_rejected():
    with pytest.raises(EmbeddingError, match="credentials"):
        NvidiaEmbeddings(settings=make_settings(nvidia_api_key=None))


def test_unsupported_model_rejected():
    with pytest.raises(EmbeddingError, match="Unsupported"):
        NvidiaEmbeddings(settings=make_settings(embedding_model="unsupported-model"))


def test_query_uses_query_input_type():
    def handler(request):
        body = __import__("json").loads(request.content)
        assert body["input_type"] == "query"
        return httpx.Response(200, json=make_response(body["input"]))

    embeddings = make_embeddings(handler)
    assert len(embeddings.embed_query("What is the policy?")) == DIMENSION


def test_documents_use_passage_input_type():
    def handler(request):
        body = __import__("json").loads(request.content)
        assert body["input_type"] == "passage"
        return httpx.Response(200, json=make_response(body["input"]))

    embeddings = make_embeddings(handler)
    result = embeddings.embed_documents(["First document"])
    assert len(result) == 1
    assert len(result[0]) == DIMENSION


def test_documents_are_batched():
    batch_lengths = []

    def handler(request):
        body = __import__("json").loads(request.content)
        batch_lengths.append(len(body["input"]))
        return httpx.Response(200, json=make_response(body["input"]))

    embeddings = make_embeddings(handler)
    result = embeddings.embed_documents(["one", "two", "three", "four", "five"])

    assert batch_lengths == [2, 2, 1]
    assert len(result) == 5


def test_empty_documents_return_empty_list():
    embeddings = make_embeddings(lambda request: httpx.Response(200, json={"data": []}))
    assert embeddings.embed_documents([]) == []


@pytest.mark.parametrize("value", ["", "  ", None, 123])
def test_invalid_query_rejected(value):
    embeddings = make_embeddings(lambda request: httpx.Response(200, json={"data": []}))
    with pytest.raises(EmbeddingError):
        embeddings.embed_query(value)


def test_non_list_documents_rejected():
    embeddings = make_embeddings(lambda request: httpx.Response(200, json={"data": []}))
    with pytest.raises(EmbeddingError, match="list"):
        embeddings.embed_documents("not a list")


def test_response_count_mismatch():
    embeddings = make_embeddings(lambda request: httpx.Response(200, json={"data": []}))
    with pytest.raises(EmbeddingError, match="count"):
        embeddings.embed_query("test")


def test_embedding_dimension_mismatch():
    def handler(request):
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]},
        )

    embeddings = make_embeddings(handler)
    with pytest.raises(EmbeddingError, match="dimension"):
        embeddings.embed_query("test")


def test_non_finite_vector_rejected():
    def handler(request):
        vector = b"NaN," * (DIMENSION - 1) + b"NaN"
        body = b'{"data":[{"index":0,"embedding":[' + vector + b"]}]}"
        return httpx.Response(200, content=body)

    embeddings = make_embeddings(handler)
    with pytest.raises(EmbeddingError, match="numeric"):
        embeddings.embed_query("test")


def test_duplicate_response_index_rejected():
    def handler(request):
        vector = [0.1] * DIMENSION
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": vector},
                    {"index": 0, "embedding": vector},
                ]
            },
        )

    embeddings = make_embeddings(handler)
    with pytest.raises(EmbeddingError, match="index"):
        embeddings.embed_documents(["first", "second"])


def test_response_vectors_are_returned_in_input_order():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [2.0] * DIMENSION},
                    {"index": 0, "embedding": [1.0] * DIMENSION},
                ]
            },
        )

    embeddings = make_embeddings(
        handler,
        embedding_batch_size=2,
    )
    result = embeddings.embed_documents(["first", "second"])

    assert result[0][0] == 1.0
    assert result[1][0] == 2.0


def test_provider_error_does_not_expose_api_key():
    def handler(request):
        return httpx.Response(401, json={"error": "unauthorized"})

    embeddings = make_embeddings(handler)

    with pytest.raises(EmbeddingError) as error:
        embeddings.embed_query("test")

    assert "test-secret-key" not in str(error.value)


def test_invalid_json_rejected():
    def handler(request):
        return httpx.Response(200, content=b"not-json")

    embeddings = make_embeddings(handler)
    with pytest.raises(EmbeddingError, match="JSON"):
        embeddings.embed_query("test")
