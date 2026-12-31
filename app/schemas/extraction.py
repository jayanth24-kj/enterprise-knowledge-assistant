"""Validated request and response schemas for structured extraction."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)


class ExtractionField(BaseModel):
    """A requested field and its plain-text matching aliases."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=300)
    value_type: Literal["text", "date", "time", "number", "currency", "email", "phone"] = "text"
    aliases: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Field name cannot be blank.")
        return value

    @field_validator("aliases")
    @classmethod
    def validate_aliases(cls, values: list[str]) -> list[str]:
        cleaned = []
        for value in values:
            if not isinstance(value, str):
                raise ValueError("Aliases must be strings.")
            value = value.strip()
            if not value or len(value) > 80:
                raise ValueError("Each alias must contain 1 to 80 characters.")
            if value.casefold() not in {item.casefold() for item in cleaned}:
                cleaned.append(value)
        return cleaned


class ExtractionRequest(BaseModel):
    """Request for extracting named fields from authorized documents."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    fields: list[ExtractionField] | None = Field(default=None, min_length=1, max_length=20)
    top_k: int = Field(default=5, ge=1, le=20)
    allow_external_processing: StrictBool = False
    document_id: str | None = Field(default=None, max_length=256)

    @field_validator("document_id")
    @classmethod
    def normalize_document_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Extraction query cannot be blank.")
        return value

    @model_validator(mode="after")
    def validate_unique_names(self):
        if self.fields is not None:
            names = [item.name.casefold() for item in self.fields]
            if len(names) != len(set(names)):
                raise ValueError("Extraction field names must be unique.")
        return self
