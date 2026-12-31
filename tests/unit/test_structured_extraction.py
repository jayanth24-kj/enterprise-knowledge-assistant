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


def test_morphological_alias_matching_handles_noun_verb_variants():
    """Nominalized field aliases match inflected verbs across varied documents."""
    cases = [
        (
            ExtractionField(
                name="Archive retention period",
                value_type="number",
                aliases=["archive retention", "retention"],
            ),
            "Regional archive retains completed vendor evaluations for 7 years after closure.",
            "7",
        ),
        (
            ExtractionField(
                name="maximum_export_retries",
                value_type="number",
                aliases=["maximum export retries", "export retries"],
            ),
            "Nightly export pipeline allows a maximum of exactly 4 retries.",
            "4",
        ),
        (
            ExtractionField(
                name="vendor_onboarding_risk_score_threshold",
                value_type="number",
                aliases=["vendor onboarding risk score threshold", "risk score threshold"],
            ),
            "Vendor onboarding risk scores of 72 points or higher require director approval.",
            "72",
        ),
        (
            ExtractionField(
                name="high_risk_supplier_review_interval",
                value_type="number",
                aliases=["high-risk supplier review interval", "review interval"],
            ),
            "High-risk supplier reviews must occur every 45 calendar days.",
            "45",
        ),
        (
            ExtractionField(
                name="Employee badge expiration",
                value_type="number",
                aliases=["badge expiration"],
            ),
            "Temporary contractor badges expire after 30 days.",
            "30",
        ),
    ]

    for field, text, expected in cases:
        result = extract_structured_fields([field], [make_chunk(text)])
        item = result["fields"][0]
        assert item["status"] == "found", f"Failed to extract {field.name!r} from {text!r}"
        assert item["value"] == expected


def test_number_extraction_prefers_value_nearest_alias_over_section_prefix():
    field = ExtractionField(
        name="Data retention period",
        value_type="number",
        aliases=["retention"],
    )
    chunk = make_chunk(
        "Section 12. Audit logs retention requires storage for 36 months."
    )

    result = extract_structured_fields([field], [chunk])
    item = result["fields"][0]

    assert item["status"] == "found"
    assert item["value"] == "36"


def test_prefer_llm_suppresses_false_conflict_with_full_sentence_dump():
    field = ExtractionField(
        name="Archive retention period",
        value_type="text",
        aliases=["archive retention", "completed supplier assessments"],
    )
    sentence = (
        "Atlas archive retains completed supplier assessments "
        "exactly 7 years after contract closure."
    )
    chunk = make_chunk(sentence)
    llm_evidence = {
        "text": sentence,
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
            field.name: [
                {"value": "7 years after contract closure", "evidence": llm_evidence}
            ]
        },
        prefer_llm_for_free_text=True,
    )

    item = result["fields"][0]
    assert item["status"] == "found"
    assert item["value"] == "7 years after contract closure"
    assert item["conflicting_values"] == []


def test_prefer_llm_suppresses_bare_number_subsumed_by_unit_value():
    field = ExtractionField(
        name="Archive retention period",
        value_type="number",
        aliases=["archive retention", "retention"],
    )
    sentence = "Legal archive retains signed contracts for 7 years after termination."
    chunk = make_chunk(sentence)
    llm_evidence = {
        "text": sentence,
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
        model_candidates={field.name: [{"value": "7 years", "evidence": llm_evidence}]},
        prefer_llm_for_free_text=True,
    )

    item = result["fields"][0]
    assert item["status"] == "found"
    assert item["value"] == "7 years"
    assert item["conflicting_values"] == []


def test_prefer_llm_preserves_real_cross_document_numeric_unit_conflict():
    field = ExtractionField(
        name="Archive retention period",
        value_type="number",
        aliases=["archive retention", "retention"],
    )
    chunk_a = make_chunk("Archive retains contracts for 7 years after closure.")
    chunk_b = make_chunk("Archive retains contracts for 7 months after closure.")
    chunk_b.metadata.update(document_id="document-2", source="addendum.pdf", page_number=2)

    ev_a = {
        "text": chunk_a.content,
        "document_id": "document-1",
        "source": "operations.pdf",
        "file_type": "pdf",
        "chunk_id": "chunk-1",
        "page_number": 1,
        "relevance_score": 0.9,
        "matched_alias": None,
    }
    ev_b = {
        "text": chunk_b.content,
        "document_id": "document-2",
        "source": "addendum.pdf",
        "file_type": "pdf",
        "chunk_id": "chunk-2",
        "page_number": 2,
        "relevance_score": 0.85,
        "matched_alias": None,
    }

    result = extract_structured_fields(
        [field],
        [chunk_a, chunk_b],
        model_candidates={
            field.name: [
                {"value": "7 years", "evidence": ev_a},
                {"value": "7 months", "evidence": ev_b},
            ]
        },
        prefer_llm_for_free_text=True,
    )

    item = result["fields"][0]
    assert item["status"] == "conflict"
    assert set(item["conflicting_values"]) == {"7 years", "7 months"}


def test_multi_word_alias_does_not_false_match_single_generic_word():
    field = ExtractionField(
        name="Annual audit interval",
        value_type="number",
        aliases=["audit interval"],
    )
    chunk = make_chunk("The quarterly audit completed 3 checklist items.")

    result = extract_structured_fields([field], [chunk])
    assert result["fields"][0]["status"] == "not_found"


def test_same_page_region_conflict_ap_does_not_subsume_apac():
    field = ExtractionField(name="Region", value_type="text", aliases=["region"])
    sentence_a = "Primary region is APAC."
    sentence_b = "Backup region is AP."
    chunk_a = make_chunk(sentence_a)
    chunk_b = make_chunk(sentence_b)
    chunk_b.metadata["chunk_id"] = "chunk-2"
    ev_b = {
        "text": sentence_b,
        "document_id": chunk_b.metadata["document_id"],
        "source": chunk_b.metadata["source"],
        "file_type": chunk_b.metadata["file_type"],
        "chunk_id": chunk_b.metadata["chunk_id"],
        "page_number": chunk_b.metadata["page_number"],
        "relevance_score": chunk_b.relevance_score,
        "matched_alias": None,
    }

    result = extract_structured_fields(
        [field],
        [chunk_a, chunk_b],
        model_candidates={field.name: [{"value": "AP", "evidence": ev_b}]},
        prefer_llm_for_free_text=True,
    )

    item = result["fields"][0]
    assert item["status"] == "conflict"
    assert item["value"] is None
    assert set(item["conflicting_values"]) == {sentence_a, "AP"}


def test_numeric_boundary_7_years_vs_17_years_preserves_conflict():
    field = ExtractionField(name="Retention", value_type="number", aliases=["retention"])
    sentence_a = "Retention is 7 years."
    sentence_b = "Retention is 17 years."
    chunk_a = make_chunk(sentence_a)
    chunk_b = make_chunk(sentence_b)
    chunk_b.metadata["chunk_id"] = "chunk-2"
    ev_a = {
        "text": sentence_a,
        "document_id": chunk_a.metadata["document_id"],
        "source": chunk_a.metadata["source"],
        "file_type": chunk_a.metadata["file_type"],
        "chunk_id": chunk_a.metadata["chunk_id"],
        "page_number": chunk_a.metadata["page_number"],
        "relevance_score": chunk_a.relevance_score,
        "matched_alias": None,
    }
    ev_b = {
        "text": sentence_b,
        "document_id": chunk_b.metadata["document_id"],
        "source": chunk_b.metadata["source"],
        "file_type": chunk_b.metadata["file_type"],
        "chunk_id": chunk_b.metadata["chunk_id"],
        "page_number": chunk_b.metadata["page_number"],
        "relevance_score": chunk_b.relevance_score,
        "matched_alias": None,
    }

    result = extract_structured_fields(
        [field],
        [chunk_a, chunk_b],
        model_candidates={
            field.name: [
                {"value": "7 years", "evidence": ev_a},
                {"value": "17 years", "evidence": ev_b},
            ]
        },
        prefer_llm_for_free_text=True,
    )

    item = result["fields"][0]
    assert item["status"] == "conflict"
    assert set(item["conflicting_values"]) == {"7 years", "17 years"}


def test_cross_sentence_same_page_7_years_vs_7_days_preserves_conflict():
    field = ExtractionField(name="Retention", value_type="number", aliases=["retention"])
    sentence_a = "Retention is 7 years."
    sentence_b = "Retention is 7 days."
    chunk_a = make_chunk(sentence_a)
    chunk_b = make_chunk(sentence_b)
    chunk_b.metadata["chunk_id"] = "chunk-2"
    ev_b = {
        "text": sentence_b,
        "document_id": chunk_b.metadata["document_id"],
        "source": chunk_b.metadata["source"],
        "file_type": chunk_b.metadata["file_type"],
        "chunk_id": chunk_b.metadata["chunk_id"],
        "page_number": chunk_b.metadata["page_number"],
        "relevance_score": chunk_b.relevance_score,
        "matched_alias": None,
    }

    result = extract_structured_fields(
        [field],
        [chunk_a, chunk_b],
        model_candidates={field.name: [{"value": "7 days", "evidence": ev_b}]},
        prefer_llm_for_free_text=True,
    )

    item = result["fields"][0]
    assert item["status"] == "conflict"
    assert set(item["conflicting_values"]) == {"7", "7 days"}


def test_short_exact_alias_does_not_match_inside_unrelated_word():
    field = ExtractionField(name="Retention code", value_type="number", aliases=["ret"])
    result = extract_structured_fields([field], [make_chunk("Secret code is 999.")])
    assert result["fields"][0]["status"] == "not_found"


def test_stopword_only_alias_does_not_trigger_match():
    field = ExtractionField(name="Test field", value_type="number", aliases=["period"])
    result = extract_structured_fields([field], [make_chunk("Grace period is 14 days.")])
    assert result["fields"][0]["status"] == "not_found"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("retried", "retry"),
        ("approval", "approved"),
        ("closure", "close"),
        ("storage", "store"),
        ("expiry", "expire"),
        ("suspension", "suspend"),
    ],
)
def test_shared_stemmer_matches_enterprise_noun_verb_pairs(first, second):
    from app.core.text_normalization import stem_word

    assert stem_word(first) == stem_word(second)


def test_shared_stemmer_does_not_collapse_unit_onto_united():
    from app.core.text_normalization import stem_word

    assert stem_word("unit") != stem_word("united")


def _make_paged_chunk(content, doc_id="doc-policy", source="policy.pdf", page=46, idx=0, score=0.9):
    return SimpleNamespace(
        content=content,
        metadata={
            "document_id": doc_id,
            "source": source,
            "file_type": "pdf",
            "chunk_id": f"{doc_id}-p{page}-c{idx}",
            "page_number": page,
            "chunk_index": idx,
        },
        relevance_score=score,
    )


def _synthetic_outline_chunks():
    c0 = _make_paged_chunk(
        "SAMPLE ENTERPRISE STANDARD\n"
        "This publication is available at: https://doi.org/10.6028/SAMPLE.STD.2026\n"
        "POL-7 ACCESS MANAGEMENT\n"
        "Control:\n"
        "a. Define and document allowed and prohibited account types;\n"
        "b. Assign account managers;\n"
        "c. Require defined prerequisites for group and role membership;\n"
        "d. Specify:\n"
        "1. Authorized users of the system;\n"
        "2. Group and role membership; and\n"
        "3. Access authorizations for each account;",
        page=46,
        idx=0,
        score=-1.5,
    )
    c1 = _make_paged_chunk(
        "3. Access authorizations for each account;\n"
        "e. Require approvals for account creation requests;\n"
        "f. Create, enable, modify, disable, and remove accounts;\n"
        "g. Monitor the use of accounts;\n"
        "h. Notify account managers within:\n"
        "1. Defined period when accounts are no longer required;\n"
        "2. Defined period when users are terminated or transferred; and\n"
        "3. Defined period when usage or need-to-know changes;\n"
        "i. Authorize access to the system based on:\n"
        "1. A valid access authorization;\n"
        "2. Intended system usage; and",
        page=46,
        idx=1,
        score=0.0,
    )
    c2 = _make_paged_chunk(
        "2. Intended system usage; and\n"
        "3. Defined attributes for each account;\n"
        "j. Review accounts for compliance periodically;\n"
        "k. Change shared or group account authenticators on removal; and\n"
        "l. Align account management with termination and transfer processes.\n"
        "Discussion: Additional explanatory text that must not become requirement m.",
        page=46,
        idx=2,
        score=0.0,
    )
    return [c0, c1, c2]


def test_extracts_all_lettered_requirements_a_through_l_and_nested_items():
    chunks = _synthetic_outline_chunks()
    fields = [
        ExtractionField(name=f"Requirement {ch}", value_type="text", aliases=[f"{ch}."])
        for ch in "abcdefghijkl"
    ] + [
        ExtractionField(
            name="Nested Numbered Requirement",
            value_type="text",
            aliases=["nested numbered requirement", "numbered sub-requirement"],
        ),
        ExtractionField(
            name="Source Page Number",
            value_type="number",
            aliases=["page number"],
        ),
        ExtractionField(
            name="Evidence Text",
            value_type="text",
            aliases=["evidence text"],
        ),
    ]

    result = extract_structured_fields(fields, chunks)

    assert result["fields_count"] == 15
    assert result["fields_found"] == 15
    assert result["conflicting_fields_count"] == 0
    assert result["missing_fields_count"] == 0
    assert result["conflicting_fields"] == []
    assert result["missing_fields"] == []
    assert (
        result["fields_found"]
        + result["conflicting_fields_count"]
        + result["missing_fields_count"]
        == result["fields_count"]
    )

    by_name = {item["field"]: item for item in result["fields"]}
    for ch in "abcdefghijkl":
        assert by_name[f"Requirement {ch}"]["status"] == "found"
        assert by_name[f"Requirement {ch}"]["value"].startswith(f"{ch}.")
        assert by_name[f"Requirement {ch}"]["evidence"][0]["page_number"] == 46

    # Nested items preserved with parent relationship for d, h, i
    nested = by_name["Nested Numbered Requirement"]["value"]
    for parent in ("d", "h", "i"):
        for num in (1, 2, 3):
            assert f"{parent}({num})." in nested

    # Requirement d includes its nested 1-3 items
    req_d = by_name["Requirement d"]["value"]
    assert "1. Authorized users" in req_d
    assert "2. Group and role membership" in req_d
    assert "3. Access authorizations" in req_d
    # Discussion text must not leak into requirement l
    assert "Discussion:" not in by_name["Requirement l"]["value"]

    # Source Page Number comes from trusted metadata, never DOI 10.6028
    assert by_name["Source Page Number"]["value"] == "46"
    assert by_name["Source Page Number"]["value"] != "10.6028"
    assert by_name["Evidence Text"]["status"] == "found"


def test_numeric_extraction_never_extracts_doi_or_url_fragments():
    chunk = _make_paged_chunk(
        "Available free of charge at https://doi.org/10.6028/SAMPLE.DOC.2026 "
        "and doi:10.1234/example. Standard retention is 7 years."
    )
    field = ExtractionField(
        name="Reference retention",
        value_type="number",
        aliases=["retention"],
    )
    result = extract_structured_fields([field], [chunk])
    assert result["fields"][0]["value"] == "7"

    doi_only = _make_paged_chunk(
        "Source available at https://doi.org/10.6028/SAMPLE.DOC.2026."
    )
    page_field = ExtractionField(
        name="Source Page Number",
        value_type="number",
        aliases=["page"],
    )
    doi_result = extract_structured_fields([page_field], [doi_only])
    assert doi_result["fields"][0]["value"] == "46"


def test_genuine_cross_document_outline_conflict_is_preserved():
    doc_a = _make_paged_chunk(
        "POL-7 ACCESS MANAGEMENT\na. Review accounts every 30 days;\nb. Assign owners.",
        doc_id="doc-a",
        source="policy-v1.pdf",
        page=1,
    )
    doc_b = _make_paged_chunk(
        "POL-7 ACCESS MANAGEMENT\na. Review accounts every 90 days;\nb. Assign owners.",
        doc_id="doc-b",
        source="policy-v2.pdf",
        page=1,
    )
    field = ExtractionField(name="Requirement a", value_type="text", aliases=["a."])
    result = extract_structured_fields([field], [doc_a, doc_b])

    assert result["status"] == "conflict"
    assert result["conflicting_fields_count"] == 1
    assert result["fields"][0]["status"] == "conflict"
    assert len(result["fields"][0]["conflicting_values"]) == 2
