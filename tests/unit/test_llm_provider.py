import pytest

from app.core.config import Settings
from app.llm.provider import (
    LLMConfigurationError,
    build_chat_model,
    get_configured_providers,
)


def test_nvidia_is_primary_provider():
    settings = Settings(
        _env_file=None,
        nvidia_api_key="nvidia-test",
        nvidia_model="nvidia-test-model",
        groq_api_key="groq-test",
        groq_model="groq-test-model",
        gemini_api_key="gemini-test",
        gemini_model="gemini-test-model",
    )

    providers = get_configured_providers(settings)

    assert [provider.name for provider in providers] == [
        "nvidia",
        "groq",
        "gemini",
    ]


def test_unconfigured_provider_is_skipped():
    settings = Settings(
        _env_file=None,
        nvidia_api_key="nvidia-test",
        nvidia_model="nvidia-test-model",
        groq_api_key=None,
        groq_model="groq-test-model",
        gemini_api_key="gemini-test",
        gemini_model="gemini-test-model",
    )

    providers = get_configured_providers(settings)

    assert [provider.name for provider in providers] == [
        "nvidia",
        "gemini",
    ]


def test_fallback_order_can_be_configured():
    settings = Settings(
        _env_file=None,
        llm_primary_provider="groq",
        llm_fallback_providers="gemini,nvidia",
        nvidia_api_key="nvidia-test",
        nvidia_model="nvidia-test-model",
        groq_api_key="groq-test",
        groq_model="groq-test-model",
        gemini_api_key="gemini-test",
        gemini_model="gemini-test-model",
    )

    providers = get_configured_providers(settings)

    assert [provider.name for provider in providers] == [
        "groq",
        "gemini",
        "nvidia",
    ]


def test_duplicate_fallback_providers_are_removed():
    settings = Settings(
        _env_file=None,
        llm_fallback_providers="nvidia,groq,nvidia,gemini",
    )

    assert settings.provider_order == ["nvidia", "groq", "gemini"]


def test_no_configured_provider_raises_clear_error():
    settings = Settings(_env_file=None)

    with pytest.raises(LLMConfigurationError, match="No LLM provider"):
        build_chat_model(settings)


def test_provider_specs_do_not_expose_api_keys_in_repr():
    settings = Settings(
        _env_file=None,
        nvidia_api_key="secret-test-key",
        nvidia_model="test-model",
    )

    providers = get_configured_providers(settings)

    assert len(providers) == 1
    assert "secret-test-key" not in repr(providers[0])


def test_nvidia_reasoning_configuration(monkeypatch):
    import app.llm.provider as provider_module

    captured = {}

    class FakeChatModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def invoke(self, input_value, config=None):
            return "nvidia-response"

    monkeypatch.setattr(provider_module, "ChatOpenAI", FakeChatModel)

    settings = Settings(
        _env_file=None,
        nvidia_api_key="nvidia-test",
        nvidia_model="nvidia-test-model",
    )

    spec = get_configured_providers(settings)[0]
    runnable = provider_module._create_provider_runnable(spec, settings)

    assert runnable.invoke("test") == "nvidia-response"
    assert captured["extra_body"] == {"reasoning_effort": "none"}


def test_non_nvidia_provider_has_no_nvidia_reasoning_options(monkeypatch):
    import app.llm.provider as provider_module

    captured = {}

    class FakeChatModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def invoke(self, input_value, config=None):
            return "groq-response"

    monkeypatch.setattr(provider_module, "ChatOpenAI", FakeChatModel)

    settings = Settings(
        _env_file=None,
        llm_primary_provider="groq",
        groq_api_key="groq-test",
        groq_model="groq-test-model",
    )

    spec = get_configured_providers(settings)[0]
    runnable = provider_module._create_provider_runnable(spec, settings)

    assert runnable.invoke("test") == "groq-response"
    assert "extra_body" not in captured


def test_nvidia_failure_automatically_uses_groq(monkeypatch):
    from langchain_core.runnables import RunnableLambda

    import app.llm.provider as provider_module

    settings = Settings(
        _env_file=None,
        nvidia_api_key="nvidia-test",
        nvidia_model="nvidia-test-model",
        groq_api_key="groq-test",
        groq_model="groq-test-model",
    )

    calls = []

    def fake_create(spec, active_settings):
        calls.append(spec.name)

        if spec.name == "nvidia":

            def fail(_):
                raise RuntimeError("Simulated NVIDIA failure")

            return RunnableLambda(fail)

        return RunnableLambda(lambda _: "groq-fallback-response")

    monkeypatch.setattr(
        provider_module,
        "_create_provider_runnable",
        fake_create,
    )

    model = build_chat_model(settings)
    result = model.invoke("test")

    assert result == "groq-fallback-response"
    assert calls == ["nvidia", "groq"]


def test_provider_configures_transient_retries(monkeypatch):
    import app.llm.provider as provider_module

    captured = {}

    class FakeChatModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def invoke(self, input_value, config=None):
            return "ok"

    monkeypatch.setattr(provider_module, "ChatOpenAI", FakeChatModel)

    settings = Settings(
        _env_file=None,
        nvidia_api_key="nvidia-test",
        nvidia_model="nvidia-test-model",
    )
    spec = get_configured_providers(settings)[0]
    runnable = provider_module._create_provider_runnable(spec, settings)

    assert runnable.invoke("ping") == "ok"
    assert captured["max_retries"] == 2
