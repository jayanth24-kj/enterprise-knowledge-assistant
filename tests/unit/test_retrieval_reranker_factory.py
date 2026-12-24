"""Isolated tests for retrieval API reranker initialization."""

import importlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def retrieval_route(monkeypatch):
    """Import retrieval API with ChromaDB native dependencies isolated."""

    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = MagicMock()

    chroma_config = types.ModuleType("chromadb.config")

    class FakeChromaSettings:
        def __init__(self, **kwargs):
            self.values = kwargs

    chroma_config.Settings = FakeChromaSettings

    monkeypatch.setitem(sys.modules, "chromadb", chromadb)
    monkeypatch.setitem(sys.modules, "chromadb.config", chroma_config)

    return importlib.import_module("app.api.routes.retrieval")


@pytest.fixture
def factory_context(retrieval_route, monkeypatch):
    from app.core.config import Settings

    settings = Settings(
        _env_file=None,
        local_reranker_enabled=False,
        local_reranker_model_repo="cross-encoder/ms-marco-MiniLM-L6-v2",
        local_reranker_max_length=128,
        local_reranker_batch_size=4,
    )

    embeddings = object()
    vector_settings = settings
    created_services = []

    def fake_embedding_runtime(received_settings):
        assert received_settings.local_embedding_model_repo == (settings.local_embedding_model_repo)
        assert received_settings.local_reranker_model_repo == (settings.local_reranker_model_repo)
        return embeddings, vector_settings

    def fake_vector_store(**kwargs):
        service = SimpleNamespace(**kwargs)
        created_services.append(service)
        return service

    monkeypatch.setattr(
        retrieval_route,
        "create_embedding_runtime",
        fake_embedding_runtime,
    )

    monkeypatch.setattr(
        retrieval_route,
        "ChromaVectorStore",
        fake_vector_store,
    )

    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                settings=settings,
                retrieval_service=None,
            )
        )
    )

    return SimpleNamespace(
        route=retrieval_route,
        settings=settings,
        embeddings=embeddings,
        vector_settings=vector_settings,
        request=request,
        created_services=created_services,
    )


def test_disabled_reranker_is_not_initialized(
    factory_context,
    monkeypatch,
):
    context = factory_context
    reranker_factory = MagicMock()

    monkeypatch.setattr(
        context.route,
        "get_local_reranker",
        reranker_factory,
    )

    service = context.route.get_retrieval_service(context.request)

    reranker_factory.assert_not_called()

    assert service.reranker is None
    assert service.embedding_provider is context.embeddings
    assert context.request.app.state.retrieval_service is service


def test_enabled_reranker_is_injected(
    factory_context,
    monkeypatch,
):
    context = factory_context

    context.request.app.state.settings = context.settings.model_copy(
        update={"local_reranker_enabled": True}
    )

    expected_reranker = object()

    reranker_factory = MagicMock(return_value=expected_reranker)

    monkeypatch.setattr(
        context.route,
        "get_local_reranker",
        reranker_factory,
    )

    service = context.route.get_retrieval_service(context.request)

    reranker_factory.assert_called_once_with(
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        128,
        4,
    )

    assert service.reranker is expected_reranker
    assert service.embedding_provider is context.embeddings
    assert context.request.app.state.retrieval_service is service


def test_initialized_service_is_reused(
    factory_context,
    monkeypatch,
):
    context = factory_context

    existing_service = object()

    context.request.app.state.retrieval_service = existing_service

    embedding_factory = MagicMock()
    reranker_factory = MagicMock()

    monkeypatch.setattr(
        context.route,
        "create_embedding_runtime",
        embedding_factory,
    )

    monkeypatch.setattr(
        context.route,
        "get_local_reranker",
        reranker_factory,
    )

    result = context.route.get_retrieval_service(context.request)

    assert result is existing_service
    embedding_factory.assert_not_called()
    reranker_factory.assert_not_called()


def test_reranker_initialization_failure_returns_503(
    factory_context,
    monkeypatch,
):
    from app.retrieval.local_reranker import RerankerError

    context = factory_context

    context.request.app.state.settings = context.settings.model_copy(
        update={"local_reranker_enabled": True}
    )

    def fail_initialization(*args):
        raise RerankerError("Simulated initialization failure.")

    monkeypatch.setattr(
        context.route,
        "get_local_reranker",
        fail_initialization,
    )

    with pytest.raises(context.route.HTTPException) as exc_info:
        context.route.get_retrieval_service(context.request)

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "Retrieval provider is not configured or unavailable."
    assert context.request.app.state.retrieval_service is None


def test_vector_store_initialization_failure_returns_503(
    factory_context,
    monkeypatch,
):
    context = factory_context

    def fail_store(**kwargs):
        raise context.route.VectorStoreError("Simulated vector store failure.")

    monkeypatch.setattr(
        context.route,
        "ChromaVectorStore",
        fail_store,
    )

    with pytest.raises(context.route.HTTPException) as exc_info:
        context.route.get_retrieval_service(context.request)

    assert exc_info.value.status_code == 503
    assert context.request.app.state.retrieval_service is None
