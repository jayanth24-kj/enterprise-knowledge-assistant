from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.services.extraction_schema_generator import (
    ExtractionSchemaGenerationError,
    generate_extraction_fields,
)

VALID_SCHEMA = (
    '{"fields":[{"name":"Opening time",'
    '"description":"The desk opening time",'
    '"value_type":"time","aliases":["opening time"]}]}'
)


def make_settings():
    return Settings(
        _env_file=None,
        llm_primary_provider="nvidia",
        llm_fallback_providers="groq,gemini",
        nvidia_api_key="nvidia-test",
        nvidia_model="nvidia-test-model",
        groq_api_key="groq-test",
        groq_model="groq-test-model",
        gemini_api_key="gemini-test",
        gemini_model="gemini-test-model",
    )


def test_schema_generation_uses_nvidia_only(monkeypatch):
    import app.llm.provider as provider_module

    calls = []
    captured_messages = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            calls.append(kwargs["model"])

        def invoke(self, messages, config=None):
            captured_messages.extend(messages)
            return SimpleNamespace(content=VALID_SCHEMA)

    monkeypatch.setattr(provider_module, "ChatOpenAI", FakeChatOpenAI)

    settings = make_settings()
    fields = generate_extraction_fields("Extract the opening time.", settings)

    assert [field.name for field in fields] == ["Opening time"]
    assert calls == ["nvidia-test-model"]
    assert "Extract the opening time." in captured_messages[1].content
    assert settings.provider_order == ["nvidia", "groq", "gemini"]


def test_schema_generation_does_not_fallback_when_nvidia_fails(monkeypatch):
    import app.llm.provider as provider_module

    calls = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]

        def invoke(self, messages, config=None):
            calls.append(self.model)
            raise RuntimeError("Simulated NVIDIA failure")

    monkeypatch.setattr(provider_module, "ChatOpenAI", FakeChatOpenAI)

    with pytest.raises(
        ExtractionSchemaGenerationError,
        match="Extraction schema generation failed",
    ):
        generate_extraction_fields("Extract the opening time.", make_settings())

    assert calls == ["nvidia-test-model"]


def test_schema_generation_fails_if_nvidia_is_not_configured():
    settings = Settings(
        _env_file=None,
        llm_primary_provider="groq",
        llm_fallback_providers="gemini",
        groq_api_key="groq-test",
        groq_model="groq-test-model",
        gemini_api_key="gemini-test",
        gemini_model="gemini-test-model",
    )

    with pytest.raises(
        ExtractionSchemaGenerationError,
        match="Extraction schema generation failed",
    ):
        generate_extraction_fields("Extract the opening time.", settings)


def test_schema_generation_deduplicates_and_caps_excess_aliases(monkeypatch):
    import json

    import app.llm.provider as provider_module

    schema_with_14_aliases = json.dumps(
        {
            "fields": [
                {
                    "name": "All requirements",
                    "description": "Every lettered requirement",
                    "value_type": "text",
                    "aliases": [f"req {ch}" for ch in "abcdefghijklmn"],
                }
            ]
        }
    )

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            pass

        def invoke(self, messages, config=None):
            return SimpleNamespace(content=schema_with_14_aliases)

    monkeypatch.setattr(provider_module, "ChatOpenAI", FakeChatOpenAI)
    fields = generate_extraction_fields("Extract requirements a through n.", make_settings())

    assert len(fields) == 1
    assert len(fields[0].aliases) == 10
