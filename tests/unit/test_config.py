import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_default_settings_are_valid():
    settings = Settings(_env_file=None)

    assert settings.app_name == "Enterprise Knowledge Assistant"
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 150
    assert settings.retrieval_top_k == 5


def test_allowed_origins_are_split_and_trimmed():
    settings = Settings(
        _env_file=None,
        cors_origins="http://localhost:5173, https://example.com",
    )

    assert settings.allowed_origins == [
        "http://localhost:5173",
        "https://example.com",
    ]


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            chunk_size=500,
            chunk_overlap=500,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("api_port", 70000),
        ("max_upload_size_mb", 0),
        ("retrieval_top_k", 0),
        ("relevance_threshold", 1.5),
    ],
)
def test_invalid_configuration_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})


def test_azure_chat_configuration_requires_all_fields():
    settings = Settings(
        _env_file=None,
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_api_key="test-key",
    )

    assert settings.azure_chat_configured is False


def test_extraction_schema_external_data_is_disabled_by_default():
    settings = Settings(_env_file=None)
    assert settings.extraction_schema_external_data_enabled is False


def test_extraction_schema_external_data_can_be_explicitly_enabled():
    settings = Settings(
        _env_file=None,
        extraction_schema_external_data_enabled=True,
    )
    assert settings.extraction_schema_external_data_enabled is True
