"""Regression tests for deterministic structured extraction."""

from types import SimpleNamespace

import pytest

from app.schemas.extraction import ExtractionField
from app.services.structured_extraction import extract_structured_fields

OPERATING_HOURS = (
    "The fictional Knowledge Operations desk is available Monday through "
    "Friday, from 9:00 AM to 5:30 PM India Standard Time. "
    "The desk is closed on Saturdays, Sundays, and published company holidays."
)


def make_chunk(content):
    return SimpleNamespace(
        content=content,
        metadata={
            "document_id": "document-1",
            "source": "operations.pdf",
            "file_type": "pdf",
            "chunk_id": "chunk-1",
            "page_number": 1,
        },
        relevance_score=0.82,
    )


def test_extracts_opening_time_from_operating_hours_range():
    fields = [
        ExtractionField(
            name="Opening time",
            value_type="time",
            aliases=["opening time"],
        )
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk(OPERATING_HOURS)],
    )

    assert result["fields"][0]["value"] == "9:00 AM"
    assert result["fields"][0]["status"] == "found"


def test_extracts_closing_time_from_operating_hours_range():
    fields = [
        ExtractionField(
            name="Closing time",
            value_type="time",
            aliases=["closing time"],
        )
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk(OPERATING_HOURS)],
    )

    assert result["fields"][0]["value"] == "5:30 PM"
    assert result["fields"][0]["status"] == "found"


def test_extracts_working_day_range_without_literal_alias():
    fields = [
        ExtractionField(
            name="Working days",
            value_type="text",
            aliases=["working days"],
        )
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk(OPERATING_HOURS)],
    )

    assert result["fields"][0]["value"] == "Monday through Friday"
    assert result["fields"][0]["status"] == "found"


def test_extracts_all_three_operating_hours_fields():
    fields = [
        ExtractionField(
            name="Opening time",
            value_type="time",
            aliases=["opening time"],
        ),
        ExtractionField(
            name="Closing time",
            value_type="time",
            aliases=["closing time"],
        ),
        ExtractionField(
            name="Working days",
            value_type="text",
            aliases=["working days"],
        ),
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk(OPERATING_HOURS)],
    )

    assert result["status"] == "complete"
    assert result["fields_found"] == 3
    assert result["missing_fields"] == []
    assert [item["value"] for item in result["fields"]] == [
        "9:00 AM",
        "5:30 PM",
        "Monday through Friday",
    ]

    for item in result["fields"]:
        assert item["evidence"]
        assert OPERATING_HOURS.split(". ")[0] in item["evidence"][0]["text"]


def test_preserves_existing_alias_based_opening_time_extraction():
    fields = [
        ExtractionField(
            name="Opening time",
            value_type="time",
            aliases=["opens"],
        )
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk("Test fact A: The desk opens at 9:00 AM IST.")],
    )

    assert result["fields"][0]["value"] == "9:00 AM"
    assert result["fields"][0]["evidence"][0]["matched_alias"] == "opens"


def test_does_not_invent_working_days_when_no_day_range_exists():
    fields = [
        ExtractionField(
            name="Working days",
            value_type="text",
            aliases=["working days"],
        )
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk("The desk opens at 9:00 AM and closes at 5:30 PM.")],
    )

    assert result["fields"][0]["value"] is None
    assert result["fields"][0]["status"] == "not_found"


def test_detects_conflicting_values_in_different_passages():
    fields = [
        ExtractionField(
            name="Closing time",
            value_type="time",
            aliases=["closing time"],
        )
    ]

    chunks = [
        make_chunk("The desk closing time is 5:30 PM."),
        make_chunk("The desk closing time is 6:00 PM."),
    ]

    result = extract_structured_fields(fields, chunks)
    item = result["fields"][0]

    assert result["status"] == "conflict"
    assert result["conflicting_fields"] == ["Closing time"]
    assert item["status"] == "conflict"
    assert item["value"] is None
    assert set(item["conflicting_values"]) == {"5:30 PM", "6:00 PM"}
    assert len(item["candidate_values"]) == 2
    assert len(item["evidence"]) == 2


def test_preserves_multiple_supporting_passages_for_same_value():
    fields = [
        ExtractionField(
            name="Closing time",
            value_type="time",
            aliases=["closing time"],
        )
    ]

    chunks = [
        make_chunk("The desk closing time is 5:30 PM."),
        make_chunk("The official closing time is 5:30 PM."),
    ]

    result = extract_structured_fields(fields, chunks)
    item = result["fields"][0]

    assert result["status"] == "complete"
    assert item["status"] == "found"
    assert item["value"] == "5:30 PM"
    assert len(item["candidate_values"]) == 1
    assert item["candidate_values"][0]["evidence_count"] == 2
    assert len(item["evidence"]) == 2


def test_merges_deterministic_and_llm_text_candidates_and_preserves_conflict():
    field = ExtractionField(
        name="Renewal term",
        value_type="text",
        aliases=["renewal"],
    )
    chunk = make_chunk("Renewal: twelve months.")
    model_evidence = {
        "text": chunk.content,
        "document_id": chunk.metadata["document_id"],
        "source": chunk.metadata["source"],
        "file_type": chunk.metadata["file_type"],
        "chunk_id": chunk.metadata["chunk_id"],
        "page_number": chunk.metadata["page_number"],
        "relevance_score": chunk.relevance_score,
        "matched_alias": None,
    }

    result = extract_structured_fields(
        [field],
        [chunk],
        model_candidates={
            field.name: [{"value": "twelve months", "evidence": model_evidence}]
        },
    )

    item = result["fields"][0]
    assert item["status"] == "conflict"
    assert item["value"] is None
    assert set(item["conflicting_values"]) == {
        "Renewal: twelve months.",
        "twelve months",
    }
    assert len(item["candidate_values"]) == 2
    assert len(item["evidence"]) == 2


def test_deduplicates_equivalent_deterministic_and_llm_evidence():
    field = ExtractionField(
        name="Renewal term",
        value_type="text",
        aliases=["renewal"],
    )
    chunk = make_chunk("Renewal: twelve months.")
    evidence = {
        "text": chunk.content,
        "document_id": chunk.metadata["document_id"],
        "source": chunk.metadata["source"],
        "file_type": chunk.metadata["file_type"],
        "chunk_id": chunk.metadata["chunk_id"],
        "page_number": chunk.metadata["page_number"],
        "relevance_score": chunk.relevance_score,
        "matched_alias": None,
    }

    result = extract_structured_fields(
        [field],
        [chunk],
        model_candidates={
            field.name: [{"value": "Renewal: twelve months.", "evidence": evidence}]
        },
    )

    item = result["fields"][0]
    assert item["status"] == "found"
    assert item["value"] == "Renewal: twelve months."
    assert len(item["candidate_values"]) == 1
    assert item["candidate_values"][0]["evidence_count"] == 1
    assert item["duplicate_evidence_count"] == 1


def test_rejects_case_insensitive_duplicate_fields_before_result_mapping():
    fields = [
        ExtractionField(name="Annual allowance"),
        ExtractionField(name="annual ALLOWANCE"),
    ]

    with pytest.raises(ValueError, match="Extraction field names must be unique"):
        extract_structured_fields(fields, [])


def test_deduplicates_identical_evidence_from_overlapping_chunks():
    fields = [
        ExtractionField(
            name="Closing time",
            value_type="time",
            aliases=["closing time"],
        )
    ]

    sentence = "The desk closing time is 5:30 PM."
    first = make_chunk(sentence)
    second = make_chunk(sentence)
    second.metadata["chunk_id"] = "chunk-2"

    result = extract_structured_fields(fields, [first, second])
    item = result["fields"][0]

    assert item["status"] == "found"
    assert item["value"] == "5:30 PM"
    assert len(item["evidence"]) == 1
    assert item["duplicate_evidence_count"] == 1


def test_ranks_candidate_evidence_by_relevance():
    fields = [
        ExtractionField(
            name="Closing time",
            value_type="time",
            aliases=["closing time"],
        )
    ]

    low = make_chunk("The desk closing time is 5:30 PM.")
    low.relevance_score = 0.55

    high = make_chunk("The official closing time is 5:30 PM.")
    high.relevance_score = 0.91

    result = extract_structured_fields(fields, [low, high])
    evidence = result["fields"][0]["evidence"]

    assert evidence[0]["relevance_score"] == 0.91


def test_conflict_in_one_field_does_not_hide_other_found_fields():
    fields = [
        ExtractionField(
            name="Opening time",
            value_type="time",
            aliases=["opening time"],
        ),
        ExtractionField(
            name="Closing time",
            value_type="time",
            aliases=["closing time"],
        ),
    ]

    chunks = [
        make_chunk("The opening time is 9:00 AM."),
        make_chunk("The closing time is 5:30 PM."),
        make_chunk("The closing time is 6:00 PM."),
    ]

    result = extract_structured_fields(fields, chunks)

    assert result["status"] == "conflict"
    assert result["fields"][0]["status"] == "found"
    assert result["fields"][0]["value"] == "9:00 AM"
    assert result["fields"][1]["status"] == "conflict"
    assert result["fields"][1]["value"] is None


def test_extracts_complete_opening_hours_range():
    fields = [
        ExtractionField(
            name="Opening Hours",
            value_type="time",
            aliases=["opening hours"],
        )
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk(OPERATING_HOURS)],
    )

    item = result["fields"][0]
    assert item["value"] == "9:00 AM to 5:30 PM"
    assert item["status"] == "found"
    assert item["evidence"]


def test_extracts_opening_hours_with_generated_heading_alias():
    fields = [
        ExtractionField(
            name="Opening Hours",
            value_type="text",
            aliases=["Knowledge desk operating hours"],
        )
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk(OPERATING_HOURS)],
    )

    item = result["fields"][0]
    assert item["status"] == "found"
    assert item["value"] == "9:00 AM to 5:30 PM"


def test_extracts_explicit_time_zone_from_operating_hours():
    fields = [
        ExtractionField(
            name="Time Zone",
            value_type="text",
            aliases=["time zone"],
        )
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk(OPERATING_HOURS)],
    )

    item = result["fields"][0]
    assert item["status"] == "found"
    assert item["value"] == "India Standard Time"
    assert item["evidence"]


def test_does_not_treat_document_heading_as_opening_hours():
    fields = [
        ExtractionField(
            name="Opening Hours",
            value_type="text",
            aliases=["Knowledge desk operating hours"],
        )
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk("Knowledge desk operating hours")],
    )

    item = result["fields"][0]
    assert item["status"] == "not_found"
    assert item["value"] is None


def test_does_not_invent_time_zone_when_not_present():
    fields = [
        ExtractionField(
            name="Time Zone",
            value_type="text",
            aliases=["time zone"],
        )
    ]

    result = extract_structured_fields(
        fields,
        [make_chunk("The desk operates from 9:00 AM to 5:30 PM.")],
    )

    item = result["fields"][0]
    assert item["status"] == "not_found"
    assert item["value"] is None


def test_same_value_supported_by_two_documents_preserves_both_sources():
    fields = [
        ExtractionField(
            name="Closing time",
            value_type="time",
            aliases=["closing time"],
        )
    ]

    first = make_chunk("The desk closing time is 5:30 PM.")
    first.metadata.update(
        document_id="document-1",
        source="operations-policy.pdf",
        chunk_id="chunk-1",
    )

    second = make_chunk("The official desk closing time is 5:30 PM.")
    second.metadata.update(
        document_id="document-2",
        source="employee-handbook.pdf",
        chunk_id="chunk-2",
    )

    result = extract_structured_fields(fields, [first, second])
    item = result["fields"][0]

    assert result["status"] == "complete"
    assert item["status"] == "found"
    assert item["value"] == "5:30 PM"
    assert len(item["candidate_values"]) == 1
    assert item["candidate_values"][0]["evidence_count"] == 2
    assert {evidence["document_id"] for evidence in item["evidence"]} == {
        "document-1",
        "document-2",
    }
    assert {evidence["source"] for evidence in item["evidence"]} == {
        "operations-policy.pdf",
        "employee-handbook.pdf",
    }


def test_conflicting_values_across_two_documents_preserves_both_sources():
    fields = [
        ExtractionField(
            name="Closing time",
            value_type="time",
            aliases=["closing time"],
        )
    ]

    first = make_chunk("The desk closing time is 5:30 PM.")
    first.metadata.update(
        document_id="document-1",
        source="operations-policy.pdf",
        chunk_id="chunk-1",
    )

    second = make_chunk("The desk closing time is 6:00 PM.")
    second.metadata.update(
        document_id="document-2",
        source="employee-handbook.pdf",
        chunk_id="chunk-2",
    )

    result = extract_structured_fields(fields, [first, second])
    item = result["fields"][0]

    assert result["status"] == "conflict"
    assert result["conflicting_fields"] == ["Closing time"]
    assert item["status"] == "conflict"
    assert item["value"] is None
    assert set(item["conflicting_values"]) == {"5:30 PM", "6:00 PM"}
    assert len(item["candidate_values"]) == 2
    assert {evidence["document_id"] for evidence in item["evidence"]} == {
        "document-1",
        "document-2",
    }
    assert {evidence["source"] for evidence in item["evidence"]} == {
        "operations-policy.pdf",
        "employee-handbook.pdf",
    }


def test_extracts_adjacent_label_value_pairs():
    fields = [
        ExtractionField(
            name="Standard Request Processing Target",
            aliases=["Standard request target"],
        ),
        ExtractionField(
            name="Document Access Request Processing Target",
            aliases=["Document access request target"],
        ),
        ExtractionField(name="Supported Document Formats", aliases=["Supported formats"]),
        ExtractionField(name="Classification Level", aliases=["Sample document classification"]),
    ]
    content = (
        "Standard request target\nOne business day\n"
        "Document access request target\nTwo business days\n"
        "Supported formats\nPDF, TXT, Markdown\n"
        "Sample document classification\nInternal"
    )
    result = extract_structured_fields(fields, [make_chunk(content)])

    assert [item["value"] for item in result["fields"]] == [
        "One business day",
        "Two business days",
        "PDF, TXT, Markdown",
        "Internal",
    ]
    assert result["fields_found"] == 4
    assert result["fields"][0]["evidence"][0]["text"] == (
        "Standard request target\nOne business day"
    )


def test_normalizes_equivalent_working_day_ranges():
    field = ExtractionField(name="Working Days", aliases=["working days"])
    result = extract_structured_fields(
        [field],
        [
            make_chunk("The desk is available Monday through Friday."),
            make_chunk("Monday\u2013Friday, 9:00 AM\u20135:30 PM IST"),
        ],
    )

    assert result["fields"][0]["status"] == "found"
    assert result["fields"][0]["value"] == "Monday through Friday"
    assert result["conflicting_fields"] == []
    assert result["fields"][0]["candidate_values"][0]["evidence_count"] == 2


def test_ignores_testing_note_when_extracting_desk_name():
    field = ExtractionField(
        name="Desk Name",
        description="Name of the Knowledge Operations desk",
        aliases=["Knowledge Operations desk"],
    )
    result = extract_structured_fields(
        [field],
        [
            make_chunk(
                "Testing note: A useful retrieval question for this document is: "
                "What are the Knowledge Operations desk opening hours?\n"
                "Knowledge Operations Desk"
            )
        ],
    )

    assert result["fields"][0]["status"] == "found"
    assert result["fields"][0]["value"] == "Knowledge Operations Desk"
    assert len(result["fields"][0]["candidate_values"]) == 1


def test_does_not_confuse_processing_duration_with_working_days():
    field = ExtractionField(name="Working Days", aliases=["working days"])
    result = extract_structured_fields(
        [field],
        [make_chunk("Document access request target\nTwo business days")],
    )

    assert result["fields"][0]["status"] == "not_found"
    assert result["fields"][0]["value"] is None

def test_extracts_complete_budget_amount_with_scale():
    field = ExtractionField(
        name="Budget amount",
        value_type="number",
        aliases=["budget amount", "budget"],
    )
    result = extract_structured_fields(
        [field],
        [make_chunk("Project Orion budget is 5 million dollars.")],
    )
    assert result["fields"][0]["value"] == "5 million"
    assert result["fields"][0]["status"] == "found"


def test_extracts_currency_suffix():
    field = ExtractionField(
        name="Currency",
        value_type="currency",
        aliases=["currency", "budget"],
    )
    result = extract_structured_fields(
        [field],
        [make_chunk("Project Orion budget is 5 million dollars.")],
    )
    assert result["fields"][0]["value"] == "dollars"
    assert result["fields"][0]["status"] == "found"


def test_extracts_inline_document_classification():
    field = ExtractionField(
        name="Document classification",
        value_type="text",
        aliases=["classification"],
    )
    result = extract_structured_fields(
        [field],
        [make_chunk("Classification: Confidential")],
    )
    assert result["fields"][0]["value"] == "Confidential"
    assert result["fields"][0]["status"] == "found"


def test_extracts_document_purpose_across_wrapped_lines():
    field = ExtractionField(
        name="Document purpose",
        value_type="text",
        aliases=["document purpose"],
    )
    result = extract_structured_fields(
        [field],
        [
            make_chunk(
                "Document purpose: This fictional document is created solely "
                "to test document-level authorization and\nretrieval."
            )
        ],
    )
    assert result["fields"][0]["value"] == (
        "This fictional document is created solely to test "
        "document-level authorization and retrieval"
    )
    assert result["fields"][0]["status"] == "found"

def test_classification_evidence_contains_only_classification_label_and_value():
    field = ExtractionField(
        name="Document Classification",
        value_type="text",
        aliases=["Document classification", "classification"],
    )
    content = (
        "Confidential Access Test Classification: Confidential "
        "Document purpose: This fictional document is created solely "
        "to test document-level authorization and retrieval."
    )

    result = extract_structured_fields([field], [make_chunk(content)])
    item = result["fields"][0]

    assert item["value"] == "Confidential"
    assert item["status"] == "found"
    assert item["evidence"][0]["text"] == "Classification: Confidential"
    assert "Document purpose" not in item["evidence"][0]["text"]


def test_purpose_evidence_contains_only_purpose_label_and_value():
    field = ExtractionField(
        name="Document Purpose",
        value_type="text",
        aliases=["Document purpose", "purpose"],
    )
    content = (
        "Confidential Access Test Classification: Confidential "
        "Document purpose: This fictional document is created solely "
        "to test document-level authorization and retrieval."
    )

    result = extract_structured_fields([field], [make_chunk(content)])
    item = result["fields"][0]

    assert item["value"] == (
        "This fictional document is created solely "
        "to test document-level authorization and retrieval"
    )
    assert item["status"] == "found"
    assert item["evidence"][0]["text"].startswith("Document purpose:")
    assert "Classification:" not in item["evidence"][0]["text"]
