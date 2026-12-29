import pytest
from pydantic import ValidationError

from app.schemas.extraction import ExtractionRequest


@pytest.mark.parametrize(
    "names",
    [
        ("Employee name", "Employee name"),
        ("Employee name", "employee NAME"),
    ],
)
def test_extraction_request_rejects_duplicate_field_names(names):
    with pytest.raises(ValidationError, match="Extraction field names must be unique"):
        ExtractionRequest(
            query="Extract employee details",
            fields=[{"name": name} for name in names],
        )
