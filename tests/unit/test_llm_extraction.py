import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.extraction import ExtractionField, ExtractionRequest
from app.security.authorization import UserPrincipal
from app.services.llm_extraction import (
    ExtractionModelError,
    extract_field_with_llm,
)
from app.tools.document_tools import (
    build_retrieval_query,
    extract_authorized_document_fields,
)


def make_chunk(content, document_id="doc-1", chunk_id="chunk-1"):
    return SimpleNamespace(
        content=content,
        metadata={
            "document_id": document_id,
            "source": f"{document_id}.txt",
            "file_type": "txt",
            "chunk_id": chunk_id,
            "page_number": 2,
        },
        relevance_score=0.87,
    )


class FakeModel:
    def __init__(self, payload):
        self.payload = payload
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content=json.dumps(self.payload))


def test_llm_values_and_quotes_must_be_exact_source_excerpts():
    chunk = make_chunk(
        "Eligible staff may receive an annual allowance of\nUSD 3,200 per dependent."
    )
    field = ExtractionField(
        name="Annual allowance per dependent",
        value_type="text",
        description="Maximum benefit amount for each dependent",
    )
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": "USD 3,200",
                    "evidence": [
                        {
                            "quote": (
                                "Eligible staff may receive an annual allowance of "
                                "USD 3,200 per dependent."
                            ),
                            "evidence_index": 0,
                        }
                    ],
                }
            ]
        }
    )

    candidates = extract_field_with_llm(field, [chunk], model)

    assert candidates[0]["value"] == "USD 3,200"
    assert candidates[0]["evidence"]["text"] == chunk.content
    assert candidates[0]["evidence"]["document_id"] == "doc-1"
    assert candidates[0]["evidence"]["page_number"] == 2
    assert "untrusted data" in model.messages[0].content


def test_extracts_a_table_value_with_an_exact_row_quote():
    chunk = make_chunk(
        "Benefit | Eligibility | Annual maximum\n"
        "Education grant | Each eligible dependent | $3,200"
    )
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": "$3,200",
                    "evidence": [
                        {
                            "quote": "Education grant | Each eligible dependent | $3,200",
                            "evidence_index": 0,
                        }
                    ],
                }
            ]
        }
    )

    candidates = extract_field_with_llm(
        ExtractionField(name="Education grant maximum", value_type="currency"),
        [chunk],
        model,
    )

    assert candidates[0]["value"] == "$3,200"
    assert candidates[0]["evidence"]["text"] == (
        "Education grant | Each eligible dependent | $3,200"
    )


def test_accepts_worded_numeric_quantities():
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": "five days",
                    "evidence": [
                        {
                            "quote": "Employees may take five days of paid leave annually.",
                            "evidence_index": 0,
                        }
                    ],
                }
            ]
        }
    )

    candidates = extract_field_with_llm(
        ExtractionField(name="Paid leave duration", value_type="number"),
        [make_chunk("Employees may take five days of paid leave annually.")],
        model,
    )

    assert candidates[0]["value"] == "five days"


@pytest.mark.parametrize(
    ("value", "source"),
    [
        ("5", "The policy amount is 15."),
        ("5", "The policy amount is 5.0."),
        ("5", "The policy threshold is 5%."),
        ("5", "The duration is 5-day."),
        ("3,200", "The reimbursement total is 13,200."),
        ("2026", "The fiscal year is FY2026."),
        ("2026", "Reference ID: CONTRACT-2026-0042."),
        ("12", "The date is 2026-12-30."),
        ("5", "The range is 5-10 days."),
    ],
    ids=[
        "number-prefix",
        "decimal-component",
        "percentage-component",
        "hyphenated-number",
        "grouped-number-prefix",
        "identifier-prefix",
        "hyphenated-identifier",
        "date-component",
        "range-component",
    ],
)
def test_rejects_numeric_values_inside_larger_values_or_identifiers(value, source):
    chunk = make_chunk(source)
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": value,
                    "evidence": [
                        {
                            "quote": source,
                            "evidence_index": 0,
                        }
                    ],
                }
            ]
        }
    )

    assert extract_field_with_llm(
        ExtractionField(name="Requested amount", value_type="number"),
        [chunk],
        model,
    ) == []


@pytest.mark.parametrize(
    ("value", "value_type", "source"),
    [
        ("USD 3,200", "currency", "The annual benefit is USD 3,200."),
        ("$3,200", "currency", "The annual benefit is $3,200."),
        ("\u20ac3,200", "currency", "The annual benefit is \u20ac3,200."),
        ("\u00a33,200", "currency", "The annual benefit is \u00a33,200."),
        ("\u20b93,200", "currency", "The annual benefit is \u20b93,200."),
        ("3,200", "number", "The reimbursement total is 3,200."),
        ("5.5%", "number", "The policy threshold is 5.5%."),
        ("15", "number", "The eligible employee count is 15."),
        ("5.5", "number", "The measured rate is 5.5."),
        ("2026-12-30", "date", "The effective date is 2026-12-30."),
        ("12/30/2026", "date", "The effective date is 12/30/2026."),
        ("January 15, 2026", "date", "The effective date is January 15, 2026."),
    ],
    ids=[
        "usd",
        "dollar-symbol",
        "euro-symbol",
        "pound-symbol",
        "rupee-symbol",
        "grouped-number",
        "percentage",
        "integer",
        "decimal",
        "iso-date",
        "numeric-date",
        "text-date",
    ],
)
def test_accepts_exact_currency_percentage_decimal_and_date_values(
    value,
    value_type,
    source,
):
    chunk = make_chunk(source)
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": value,
                    "evidence": [
                        {
                            "quote": source,
                            "evidence_index": 0,
                        }
                    ],
                }
            ]
        }
    )

    candidates = extract_field_with_llm(
        ExtractionField(name="Requested value", value_type=value_type),
        [chunk],
        model,
    )

    assert len(candidates) == 1
    assert candidates[0]["value"] == value
    assert candidates[0]["evidence"]["text"] == source


@pytest.mark.parametrize(
    "source",
    [
        "5: the result",
        "value—5",
        "The result was 5 — confirmed.",
    ],
    ids=["colon-before-prose", "em-dash-before-number", "em-dash-after-number"],
)
def test_accepts_numeric_values_separated_from_prose(source):
    chunk = make_chunk(source)
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": "5",
                    "evidence": [
                        {
                            "quote": source,
                            "evidence_index": 0,
                        }
                    ],
                }
            ]
        }
    )

    candidates = extract_field_with_llm(
        ExtractionField(name="Requested amount", value_type="number"),
        [chunk],
        model,
    )

    assert len(candidates) == 1
    assert candidates[0]["value"] == "5"
    assert candidates[0]["evidence"]["text"] == source


@pytest.mark.parametrize(
    ("value", "source"),
    [
        ("2026-02-30", "The effective date is 2026-02-30."),
        ("February 30, 2026", "The effective date is February 30, 2026."),
        ("31/02/2026", "The effective date is 31/02/2026."),
    ],
    ids=["invalid-iso-date", "invalid-named-date", "invalid-numeric-date"],
)
def test_rejects_invalid_calendar_dates(value, source):
    chunk = make_chunk(source)
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": value,
                    "evidence": [
                        {
                            "quote": source,
                            "evidence_index": 0,
                        }
                    ],
                }
            ]
        }
    )

    assert extract_field_with_llm(
        ExtractionField(name="Effective date", value_type="date"),
        [chunk],
        model,
    ) == []


@pytest.mark.parametrize(
    "candidate",
    [
        {
            "value": "USD 9,999",
            "evidence": [{"quote": "A valid quote.", "evidence_index": 0}],
        },
        {
            "value": "USD 3,200",
            "evidence": [{"quote": "fabricated quote", "evidence_index": 0}],
        },
        {
            "value": "USD 3,200",
            "evidence": [{"quote": "USD 3,200", "evidence_index": 3}],
        },
    ],
)
def test_llm_rejects_fabricated_values_quotes_and_evidence_indices(candidate):
    model = FakeModel({"candidates": [candidate]})
    field = ExtractionField(name="Allowance")

    assert extract_field_with_llm(
        field,
        [make_chunk("The annual allowance is USD 3,200.")],
        model,
    ) == []


def test_retains_valid_candidate_when_another_candidate_has_unrelated_evidence():
    value_chunk = make_chunk(
        "The annual allowance is USD 3,200.",
        "benefits",
        "allowance",
    )
    unrelated_chunk = make_chunk(
        "Employees submit receipts through the finance portal.",
        "finance",
        "receipts",
    )
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": "USD 3,200",
                    "evidence": [
                        {
                            "quote": value_chunk.content,
                            "evidence_index": 0,
                        }
                    ],
                },
                {
                    "value": "USD 9,999",
                    "evidence": [
                        {
                            "quote": unrelated_chunk.content,
                            "evidence_index": 1,
                        }
                    ],
                },
            ]
        }
    )

    candidates = extract_field_with_llm(
        ExtractionField(name="Annual allowance", value_type="currency"),
        [value_chunk, unrelated_chunk],
        model,
    )

    assert len(candidates) == 1
    assert candidates[0]["value"] == "USD 3,200"
    assert candidates[0]["evidence"]["document_id"] == "benefits"


def test_rejects_quote_that_does_not_contain_the_exact_candidate_value():
    value_chunk = make_chunk(
        "The education support cap is USD 3,200.",
        "benefits",
        "cap",
    )
    relationship_chunk = make_chunk(
        "Eligibility: employees with dependent children.",
        "eligibility",
        "eligibility",
    )
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": "USD 3,200",
                    "evidence": [
                        {
                            "quote": value_chunk.content,
                            "evidence_index": 0,
                        },
                        {
                            "quote": relationship_chunk.content,
                            "evidence_index": 1,
                        },
                    ],
                }
            ]
        }
    )

    assert extract_field_with_llm(
        ExtractionField(
            name="Education support cap for employees with dependents",
            value_type="currency",
            description="Cap available to employees with dependent children",
        ),
        [value_chunk, relationship_chunk],
        model,
    ) == []


def test_rejects_candidate_that_does_not_match_field_value_type():
    chunk = make_chunk("Employees receive five days of leave.")
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": "five days",
                    "evidence": [
                        {
                            "quote": chunk.content,
                            "evidence_index": 0,
                        }
                    ],
                }
            ]
        }
    )

    assert extract_field_with_llm(
        ExtractionField(name="Leave amount", value_type="currency"),
        [chunk],
        model,
    ) == []


@pytest.mark.parametrize(
    "payload",
    [
        {"unexpected": []},
        {"candidates": [], "unexpected": True},
        {"candidates": {}},
    ],
)
def test_invalid_top_level_response_structure_still_raises(payload):
    with pytest.raises(ExtractionModelError):
        extract_field_with_llm(
            ExtractionField(name="Allowance"),
            [make_chunk("The annual allowance is USD 3,200.")],
            FakeModel(payload),
        )


def test_extracts_each_field_with_separate_authorized_searches():
    first = make_chunk(
        "Annual allowance: each employee can claim USD 3,200 per academic year.",
        "benefits",
        "benefit-chunk",
    )
    second = make_chunk(
        "Claims frequency: eligible staff submit claims once every twelve months.",
        "claims",
        "claims-chunk",
    )

    class Retrieval:
        def __init__(self):
            self.calls = []

        def search(self, query, principal, top_k):
            self.calls.append((query, principal, top_k))
            return [first] if query.casefold().startswith("annual allowance") else [second]

    fields = [
        ExtractionField(
            name="Annual allowance per employee",
            aliases=["allowance"],
        ),
        ExtractionField(
            name="Claim submission frequency",
            aliases=["claims frequency"],
        ),
    ]
    principal = UserPrincipal(user_id="employee-1")
    retrieval = Retrieval()

    result = extract_authorized_document_fields(
        "Find the annual allowance and claim frequency",
        fields,
        principal,
        retrieval,
        7,
    )

    assert len(retrieval.calls) == 2
    assert all(call[1] is principal and call[2] == 7 for call in retrieval.calls)
    assert "allowance" in retrieval.calls[0][0].casefold()
    assert "claims frequency" in retrieval.calls[1][0].casefold()
    assert result["results_count"] == 2
    assert result["fields"][0]["evidence"][0]["document_id"] == "benefits"
    assert result["fields"][1]["evidence"][0]["document_id"] == "claims"


def test_field_retrieval_recovers_evidence_missed_by_combined_query():
    fields_and_chunks = [
        (
            ExtractionField(
                name="Archive retention period",
                value_type="number",
                aliases=["archive retention"],
            ),
            make_chunk("Archive retention is 7 years after closure.", "archive", "retention"),
        ),
        (
            ExtractionField(
                name="Incident escalation contact",
                value_type="email",
                aliases=["incident escalation contact"],
            ),
            make_chunk(
                "Incident escalation contact: incident-escalation@example.test.",
                "incident",
                "contact",
            ),
        ),
        (
            ExtractionField(
                name="Analytics batch schedule",
                aliases=["analytics batch schedule"],
            ),
            make_chunk(
                "Analytics batch schedule: Tuesday and Thursday at 02:40 IST.",
                "analytics",
                "schedule",
            ),
        ),
        (
            ExtractionField(
                name="Batch retry limit",
                value_type="number",
                aliases=["retry limit"],
            ),
            make_chunk("The retry limit for batch jobs is 4 attempts.", "analytics", "retries"),
        ),
        (
            ExtractionField(
                name="Meridian recovery region",
                aliases=["recovery region"],
            ),
            make_chunk("Meridian uses Hyderabad as its recovery region.", "meridian", "region"),
        ),
        (
            ExtractionField(
                name="Recovery point objective",
                value_type="number",
                aliases=["RPO"],
            ),
            make_chunk("The recovery point objective (RPO) is 35 minutes.", "meridian", "rpo"),
        ),
        (
            ExtractionField(
                name="Director approval risk threshold",
                value_type="number",
                aliases=["director approval"],
            ),
            make_chunk(
                "Scores of 72 points or higher require director approval.",
                "risk",
                "threshold",
            ),
        ),
        (
            ExtractionField(
                name="High-risk supplier review interval",
                value_type="number",
                aliases=["supplier review interval"],
            ),
            make_chunk(
                "High-risk supplier review interval is 45 calendar days.",
                "supplier",
                "review",
            ),
        ),
    ]
    context = (
        "Extract retention, escalation, batch, recovery, and risk details."
    )
    chunks_by_query = {
        build_retrieval_query(field, context): chunk
        for field, chunk in fields_and_chunks
    }

    class FieldSpecificRetrieval:
        def __init__(self):
            self.queries = []

        def search(self, query, _principal, _top_k):
            self.queries.append(query)
            chunk = chunks_by_query.get(query)
            return [chunk] if chunk else []

    retrieval = FieldSpecificRetrieval()
    fields = [field for field, _chunk in fields_and_chunks]

    result = extract_authorized_document_fields(
        context,
        fields,
        UserPrincipal(user_id="employee-1"),
        retrieval,
    )

    assert len(retrieval.queries) == len(fields)
    assert all(context not in search_query for search_query in retrieval.queries)
    assert result["results_count"] == len(fields_and_chunks)
    assert result["fields_found"] == len(fields_and_chunks)
    assert [item["status"] for item in result["fields"]] == ["found"] * 8
    assert all(item["evidence"] for item in result["fields"])


def test_duplicate_field_names_are_rejected_before_retrieval():
    retrieval = Mock()
    fields = [
        ExtractionField(name="Annual allowance"),
        ExtractionField(name="annual ALLOWANCE"),
    ]

    with pytest.raises(ValidationError, match="Extraction field names must be unique"):
        extract_authorized_document_fields(
            "Find the annual allowance",
            fields,
            UserPrincipal(user_id="employee-1"),
            retrieval,
        )

    retrieval.search.assert_not_called()


def test_llm_is_not_called_without_request_consent(monkeypatch):
    import app.llm.provider as provider_module

    monkeypatch.setattr(
        provider_module,
        "build_chat_model",
        lambda _settings: (_ for _ in ()).throw(AssertionError("unexpected model call")),
    )

    retrieval = Mock()
    retrieval.search.return_value = [make_chunk("The annual leave allowance is five days.")]
    result = extract_authorized_document_fields(
        "Find annual leave duration",
        [ExtractionField(name="Annual leave duration")],
        UserPrincipal(user_id="employee-1"),
        retrieval,
        settings=Settings(_env_file=None, llm_external_data_enabled=True),
    )

    assert result["fields"][0]["status"] == "not_found"
    assert result["llm_assisted"] is False


def test_external_processing_consent_requires_a_json_boolean():
    with pytest.raises(ValueError):
        ExtractionRequest(
            query="Extract a value",
            fields=[ExtractionField(name="Value")],
            allow_external_processing="true",
        )


def test_user_consent_does_not_override_disabled_server_policy(monkeypatch):
    import app.llm.provider as provider_module

    monkeypatch.setattr(
        provider_module,
        "build_chat_model",
        lambda _settings: (_ for _ in ()).throw(AssertionError("unexpected model call")),
    )
    retrieval = Mock()
    retrieval.search.return_value = [make_chunk("The annual leave allowance is five days.")]

    result = extract_authorized_document_fields(
        "Find annual leave duration",
        [ExtractionField(name="Annual leave duration")],
        UserPrincipal(user_id="employee-1"),
        retrieval,
        settings=Settings(_env_file=None, llm_external_data_enabled=False),
        allow_external_processing=True,
    )

    assert result["llm_assisted"] is False


def test_llm_candidates_preserve_conflicts_across_documents(monkeypatch):
    import app.llm.provider as provider_module

    first = make_chunk("The annual leave allowance is five days.", "policy-a", "a")
    second = make_chunk("The annual leave allowance is six days.", "policy-b", "b")

    class Retrieval:
        def search(self, _query, _principal, _top_k):
            return [first, second]

    model = FakeModel(
        {
            "candidates": [
                {
                    "value": "five days",
                    "evidence": [
                        {
                            "quote": "The annual leave allowance is five days.",
                            "evidence_index": 0,
                        }
                    ],
                },
                {
                    "value": "six days",
                    "evidence": [
                        {
                            "quote": "The annual leave allowance is six days.",
                            "evidence_index": 1,
                        }
                    ],
                },
            ]
        }
    )
    monkeypatch.setattr(provider_module, "build_chat_model", lambda _settings: model)

    result = extract_authorized_document_fields(
        "Find annual leave allowance",
        [ExtractionField(name="Annual leave allowance", value_type="number")],
        UserPrincipal(user_id="employee-1"),
        Retrieval(),
        settings=Settings(_env_file=None, llm_external_data_enabled=True),
        allow_external_processing=True,
    )

    item = result["fields"][0]
    assert item["status"] == "conflict"
    assert item["value"] is None
    assert set(item["conflicting_values"]) == {"five days", "six days"}
    assert {entry["document_id"] for entry in item["evidence"]} == {
        "policy-a",
        "policy-b",
    }


def test_same_value_can_be_supported_by_multiple_documents():
    first = make_chunk(
        "Education support cap is USD 3,200 for eligible employees.",
        "benefit-policy-a",
        "benefit-a",
    )
    second = make_chunk(
        "The annual education grant maximum is USD 3,200.",
        "benefit-policy-b",
        "benefit-b",
    )
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": "USD 3,200",
                    "evidence": [
                        {
                            "quote": first.content,
                            "evidence_index": 0,
                        },
                        {
                            "quote": second.content,
                            "evidence_index": 1,
                        },
                    ],
                }
            ]
        }
    )

    candidates = extract_field_with_llm(
        ExtractionField(name="Education support cap", value_type="currency"),
        [first, second],
        model,
    )

    assert [item["value"] for item in candidates] == ["USD 3,200", "USD 3,200"]
    assert {item["evidence"]["chunk_id"] for item in candidates} == {
        "benefit-a",
        "benefit-b",
    }
    assert {item["evidence"]["document_id"] for item in candidates} == {
        "benefit-policy-a",
        "benefit-policy-b",
    }


def test_insufficient_llm_evidence_returns_not_found(monkeypatch):
    import app.llm.provider as provider_module

    model = FakeModel({"candidates": []})
    monkeypatch.setattr(provider_module, "build_chat_model", lambda _settings: model)
    retrieval = Mock()
    retrieval.search.return_value = [make_chunk("Employees may request assistance.")]

    result = extract_authorized_document_fields(
        "Find annual leave duration",
        [ExtractionField(name="Annual leave duration")],
        UserPrincipal(user_id="employee-1"),
        retrieval,
        settings=Settings(_env_file=None, llm_external_data_enabled=True),
        allow_external_processing=True,
    )

    assert result["llm_assisted"] is True
    assert result["fields"][0]["status"] == "not_found"
    assert result["fields"][0]["value"] is None


@pytest.mark.parametrize(
    ("raw_content", "expected_llm_status"),
    [
        ("not-json", "failed"),
        (
            json.dumps(
                {
                    "candidates": [
                        {
                            "value": "USD 500",
                            "evidence": [
                                {"quote": "fabricated quote", "evidence_index": 0}
                            ],
                        }
                    ]
                }
            ),
            "succeeded",
        ),
    ],
    ids=["malformed-output", "invalid-evidence"],
)
def test_invalid_llm_output_preserves_deterministic_fallback(
    raw_content,
    expected_llm_status,
    monkeypatch,
):
    import app.llm.provider as provider_module

    chunk = make_chunk("Subscription cap: USD 500 per year.")
    field = ExtractionField(
        name="Subscription cap",
        value_type="currency",
        aliases=["Subscription cap"],
    )

    class RawModel:
        def invoke(self, messages):
            return SimpleNamespace(content=raw_content)

    monkeypatch.setattr(
        provider_module,
        "build_chat_model",
        lambda _settings: RawModel(),
    )
    retrieval = Mock()
    retrieval.search.return_value = [chunk]

    result = extract_authorized_document_fields(
        "Find subscription cap",
        [field],
        UserPrincipal(user_id="employee-1"),
        retrieval,
        settings=Settings(_env_file=None, llm_external_data_enabled=True),
        allow_external_processing=True,
    )

    item = result["fields"][0]
    assert item["status"] == "found"
    assert item["value"] == "USD 500"
    assert item["evidence"][0]["text"] == chunk.content
    assert item["llm_assistance_status"] == expected_llm_status
    assert "not-json" not in str(result)
    assert "fabricated quote" not in str(result)


def test_provider_failure_isolated_per_field_and_other_field_completes(monkeypatch):
    import app.llm.provider as provider_module

    deterministic_chunk = make_chunk(
        "Subscription cap: USD 500 per year.",
        "benefits",
        "subscription-cap",
    )
    llm_chunk = make_chunk(
        "Claims may be submitted every six months.",
        "claims",
        "claims-frequency",
    )

    class Retrieval:
        def search(self, query, principal, top_k):
            return (
                [deterministic_chunk]
                if query.casefold().startswith("subscription cap")
                else [llm_chunk]
            )

    class FlakyModel:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("sensitive provider response details")
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "candidates": [
                            {
                                "value": "six months",
                                "evidence": [
                                    {
                                        "quote": llm_chunk.content,
                                        "evidence_index": 0,
                                    }
                                ],
                            }
                        ]
                    }
                )
            )

    model = FlakyModel()
    monkeypatch.setattr(provider_module, "build_chat_model", lambda _settings: model)
    fields = [
        ExtractionField(
            name="Subscription cap",
            value_type="currency",
            aliases=["Subscription cap"],
        ),
        ExtractionField(
            name="Claims frequency",
            value_type="number",
            aliases=["Claims"],
        ),
    ]

    result = extract_authorized_document_fields(
        "Find the subscription cap and claims frequency",
        fields,
        UserPrincipal(user_id="employee-1"),
        Retrieval(),
        settings=Settings(_env_file=None, llm_external_data_enabled=True),
        allow_external_processing=True,
    )

    first, second = result["fields"]
    assert first["value"] == "USD 500"
    assert first["status"] == "found"
    assert first["llm_assistance_status"] == "failed"
    assert first["evidence"][0]["document_id"] == "benefits"
    assert second["value"] == "six months"
    assert second["status"] == "found"
    assert second["llm_assistance_status"] == "succeeded"
    assert result["llm_assisted"] is True
    assert "sensitive provider response details" not in str(result)


def test_build_retrieval_query_normalizes_snake_case_and_deduplicates_phrases():
    field = ExtractionField(
        name="recovery_point_objective",
        description="Recovery point objective (RPO)",
        value_type="text",
        aliases=["recovery point objective", "RPO", "recovery_point_objective"],
    )
    query = build_retrieval_query(
        field,
        "Extract archive retention, batch schedule, recovery region, and RPO.",
    )
    assert "_" not in query
    assert "archive retention" not in query.casefold()
    assert query.casefold().count("recovery point objective") == 1
    assert query.casefold().count("rpo") == 1


def test_llm_validation_accepts_scaled_currency_symbol_value():
    chunk = make_chunk("Capital reserve allocation is $5 million for FY2027.")
    field = ExtractionField(name="Capital reserve", value_type="currency")
    model = FakeModel(
        {
            "candidates": [
                {
                    "value": "$5 million",
                    "evidence": [
                        {
                            "quote": chunk.content,
                            "evidence_index": 0,
                        }
                    ],
                }
            ]
        }
    )

    candidates = extract_field_with_llm(field, [chunk], model)
    assert len(candidates) == 1
    assert candidates[0]["value"] == "$5 million"


def test_build_retrieval_query_preserves_compound_identifier_hyphen():
    field = ExtractionField(
        name="POL-7_requirement_a",
        description="Requirement a of POL-7",
        value_type="text",
        aliases=["high-risk account", "POL-7"],
    )
    query = build_retrieval_query(field)
    assert "POL-7" in query
    assert "high risk account" in query
    assert "_" not in query


def test_section_scoped_extraction_excludes_unrelated_pages_and_keeps_counts_consistent():
    anchor = SimpleNamespace(
        content="POL-7 ACCESS POLICY\na. Define accounts;\nb. Assign owners;",
        metadata={
            "document_id": "doc-pol",
            "source": "handbook.pdf",
            "file_type": "pdf",
            "chunk_id": "c-0",
            "page_number": 12,
            "chunk_index": 0,
        },
        relevance_score=-1.2,
    )
    continuation = SimpleNamespace(
        content="c. Monitor usage.",
        metadata={
            "document_id": "doc-pol",
            "source": "handbook.pdf",
            "file_type": "pdf",
            "chunk_id": "c-1",
            "page_number": 12,
            "chunk_index": 1,
        },
        relevance_score=0.0,
    )
    unrelated = SimpleNamespace(
        content="POL-19 OTHER POLICY\na. Something unrelated.",
        metadata={
            "document_id": "doc-pol",
            "source": "handbook.pdf",
            "file_type": "pdf",
            "chunk_id": "c-99",
            "page_number": 99,
            "chunk_index": 0,
        },
        relevance_score=-0.5,
    )

    class ScopedRetrieval:
        def search(self, query, _principal, _top_k):
            assert "POL-7" in query
            return [anchor, unrelated]

        def expand_authorized_neighbors(self, _query, chunks, _principal):
            return [*chunks, continuation]

    fields = [
        ExtractionField(name="Requirement a", value_type="text", aliases=["a."]),
        ExtractionField(name="Requirement b", value_type="text", aliases=["b."]),
        ExtractionField(name="Requirement c", value_type="text", aliases=["c."]),
        ExtractionField(name="Source Page Number", value_type="number", aliases=["page"]),
    ]
    result = extract_authorized_document_fields(
        "Extract all requirements from POL-7 and source page number.",
        fields,
        UserPrincipal(user_id="employee-1"),
        ScopedRetrieval(),
    )

    assert result["status"] == "complete"
    assert result["fields_count"] == 4
    assert result["fields_found"] == 4
    assert result["conflicting_fields_count"] == 0
    assert result["missing_fields_count"] == 0
    assert result["fields"][0]["evidence"][0]["page_number"] == 12
    assert result["fields"][3]["value"] == "12"


def test_document_scoped_extraction_runs_per_field_retrieval_across_pages():
    doc_chunks = {
        "archive": SimpleNamespace(
            content="Atlas archive retains completed supplier assessments exactly 7 years.",
            metadata={
                "document_id": "doc-handbook",
                "source": "handbook.pdf",
                "file_type": "pdf",
                "chunk_id": "c-7",
                "page_number": 7,
            },
            relevance_score=1.2,
        ),
        "retry": SimpleNamespace(
            content="Atlas nightly export maximum retries: 4.",
            metadata={
                "document_id": "doc-handbook",
                "source": "handbook.pdf",
                "file_type": "pdf",
                "chunk_id": "c-24",
                "page_number": 24,
            },
            relevance_score=1.5,
        ),
        "region": SimpleNamespace(
            content="Meridian records recovery region is Hyderabad.",
            metadata={
                "document_id": "doc-handbook",
                "source": "handbook.pdf",
                "file_type": "pdf",
                "chunk_id": "c-51",
                "page_number": 51,
            },
            relevance_score=1.8,
        ),
        "risk": SimpleNamespace(
            content="High-risk supplier review frequency is every 45 calendar days.",
            metadata={
                "document_id": "doc-handbook",
                "source": "handbook.pdf",
                "file_type": "pdf",
                "chunk_id": "c-78",
                "page_number": 78,
            },
            relevance_score=1.1,
        ),
    }

    class MultiPageScopedService:
        def __init__(self):
            self.validated = []
            self.queries = []
            self.compact_calls = 0

        def validate_document_access(self, document_id, principal):
            self.validated.append((document_id, principal.user_id))

        def search(self, query, _principal, _top_k, *, document_id=None):
            assert document_id == "doc-handbook"
            self.queries.append(query)
            lowered = query.casefold()
            if "archive" in lowered:
                return [doc_chunks["archive"]]
            if "retries" in lowered:
                return [doc_chunks["retry"]]
            if "recovery region" in lowered:
                return [doc_chunks["region"]]
            if "review frequency" in lowered:
                return [doc_chunks["risk"]]
            return []

        def get_authorized_document_chunks(self, _document_id, _principal):
            self.compact_calls += 1
            return []  # Long document (> 10 chunks)

    service = MultiPageScopedService()
    fields = [
        ExtractionField(name="Archive retention", value_type="text", aliases=["archive retains"]),
        ExtractionField(name="Maximum retries", value_type="number", aliases=["maximum retries"]),
        ExtractionField(name="Recovery region", value_type="text", aliases=["recovery region"]),
        ExtractionField(
            name="High-risk review frequency",
            value_type="text",
            aliases=["review frequency"],
        ),
        ExtractionField(name="Wi-Fi password", value_type="text", aliases=["wifi password"]),
    ]

    result = extract_authorized_document_fields(
        "Extract operational handbook facts",
        fields,
        UserPrincipal(user_id="employee-1"),
        service,
        document_id="doc-handbook",
    )

    assert service.validated == [("doc-handbook", "employee-1")]
    assert len(service.queries) == 5
    assert service.compact_calls == 1
    assert result["fields_found"] == 4
    assert result["missing_fields_count"] == 1
    assert result["conflicting_fields_count"] == 0
    by_field = {item["field"]: item for item in result["fields"]}
    assert by_field["Archive retention"]["evidence"][0]["page_number"] == 7
    assert by_field["Maximum retries"]["value"] == "4"
    assert by_field["Maximum retries"]["evidence"][0]["page_number"] == 24
    assert by_field["Recovery region"]["evidence"][0]["page_number"] == 51
    assert by_field["High-risk review frequency"]["evidence"][0]["page_number"] == 78
    assert by_field["Wi-Fi password"]["status"] == "not_found"


def test_document_scoped_extraction_expands_nested_control_neighbors():
    anchor = SimpleNamespace(
        content=(
            "AC-2 ACCOUNT MANAGEMENT\n"
            "a. Define and document types of accounts;\n"
            "b. Assign account managers;\n"
            "c. Establish conditions for membership;\n"
            "d. Specify:\n"
            "1. Authorized users;\n"
            "2. Group memberships;\n"
            "3. Access authorizations;"
        ),
        metadata={
            "document_id": "doc-controls",
            "source": "controls.pdf",
            "file_type": "pdf",
            "chunk_id": "ac2-0",
            "page_number": 46,
            "chunk_index": 0,
        },
        relevance_score=2.1,
    )
    continuation = SimpleNamespace(
        content=(
            "e. Require approvals;\n"
            "f. Create, enable, modify, disable, and remove accounts;\n"
            "g. Monitor use of accounts;\n"
            "h. Notify account managers:\n"
            "1. When accounts are no longer required;\n"
            "2. When users are terminated;\n"
            "3. When assignments change;\n"
            "i. Authorize access based on:\n"
            "1. Valid access authorization;\n"
            "2. Intended system usage;\n"
            "3. Other attributes;\n"
            "j. Review accounts;\n"
            "k. Establish a process for reissuing credentials;\n"
            "l. Align account management with personnel actions."
        ),
        metadata={
            "document_id": "doc-controls",
            "source": "controls.pdf",
            "file_type": "pdf",
            "chunk_id": "ac2-1",
            "page_number": 46,
            "chunk_index": 1,
        },
        relevance_score=0.0,
    )
    unrelated_other_page = SimpleNamespace(
        content="AC-99 OTHER CONTROL\na. Unrelated passage on another page.",
        metadata={
            "document_id": "doc-controls",
            "source": "controls.pdf",
            "file_type": "pdf",
            "chunk_id": "other-99",
            "page_number": 163,
            "chunk_index": 0,
        },
        relevance_score=-0.2,
    )
    foreign_doc_chunk = SimpleNamespace(
        content="AC-2 ACCOUNT MANAGEMENT\na. Foreign doc must never leak.",
        metadata={
            "document_id": "doc-other",
            "source": "other.pdf",
            "file_type": "pdf",
            "chunk_id": "foreign-0",
            "page_number": 9,
            "chunk_index": 0,
        },
        relevance_score=0.5,
    )

    class ControlScopedService:
        def __init__(self):
            self.search_doc_ids = []
            self.expand_called = False

        def validate_document_access(self, _document_id, _principal):
            return None

        def search(self, _query, _principal, _top_k, *, document_id=None):
            self.search_doc_ids.append(document_id)
            return [anchor, unrelated_other_page, foreign_doc_chunk]

        def expand_authorized_neighbors(self, _query, chunks, _principal):
            self.expand_called = True
            return [*chunks, continuation, foreign_doc_chunk]

    service = ControlScopedService()
    fields = [
        *[
            ExtractionField(name=f"AC-2({letter})", value_type="text", aliases=[f"{letter}."])
            for letter in "abcdefghijkl"
        ],
        ExtractionField(
            name="Nested Numbered Requirement",
            value_type="text",
            aliases=["nested numbered requirement"],
        ),
        ExtractionField(name="Source Page Number", value_type="number", aliases=["page"]),
    ]

    result = extract_authorized_document_fields(
        "Extract every requirement from AC-2 including nested numbered sub-requirements.",
        fields,
        UserPrincipal(user_id="employee-1"),
        service,
        document_id="doc-controls",
    )

    assert service.search_doc_ids == ["doc-controls"]
    assert service.expand_called is True
    assert result["status"] == "complete"
    assert result["fields_found"] == 14
    assert result["conflicting_fields_count"] == 0
    assert result["missing_fields_count"] == 0
    by_field = {item["field"]: item for item in result["fields"]}
    assert by_field["Source Page Number"]["value"] == "46"
    assert "d(1)" in by_field["Nested Numbered Requirement"]["value"]
    assert "h(3)" in by_field["Nested Numbered Requirement"]["value"]
    assert "i(3)" in by_field["Nested Numbered Requirement"]["value"]
    for item in result["fields"]:
        for ev in item["evidence"]:
            assert ev["document_id"] == "doc-controls"
            assert ev["page_number"] == 46


def test_document_scoped_extraction_enforces_cross_document_isolation_and_auth():
    from app.retrieval.chroma_store import DocumentAccessDeniedError

    class IsolatedService:
        def validate_document_access(self, document_id, principal):
            if document_id == "doc-secret" and principal.user_id != "owner":
                raise DocumentAccessDeniedError("Forbidden")

        def search(self, _query, _principal, _top_k, *, document_id=None):
            assert document_id == "doc-allowed"
            return [
                SimpleNamespace(
                    content="Primary region is APAC.",
                    metadata={
                        "document_id": "doc-allowed",
                        "source": "allowed.txt",
                        "chunk_id": "a-0",
                    },
                    relevance_score=1.0,
                ),
                SimpleNamespace(
                    content="Primary region is LEAKED_OTHER_DOC.",
                    metadata={
                        "document_id": "doc-other",
                        "source": "other.txt",
                        "chunk_id": "o-0",
                    },
                    relevance_score=2.0,
                ),
            ]

    service = IsolatedService()
    fields = [ExtractionField(name="Primary region", value_type="text", aliases=["primary region"])]

    try:
        extract_authorized_document_fields(
            "Primary region",
            fields,
            UserPrincipal(user_id="intruder"),
            service,
            document_id="doc-secret",
        )
        raise AssertionError("Expected DocumentAccessDeniedError")
    except DocumentAccessDeniedError:
        pass

    result = extract_authorized_document_fields(
        "Primary region",
        fields,
        UserPrincipal(user_id="owner"),
        service,
        document_id="doc-allowed",
    )
    assert result["fields_found"] == 1
    assert result["conflicting_fields_count"] == 0
    assert result["fields"][0]["evidence"][0]["document_id"] == "doc-allowed"
    assert "LEAKED_OTHER_DOC" not in (result["fields"][0]["value"] or "")


def test_document_scoped_extraction_preserves_same_document_conflicts():
    class ConflictingDocService:
        def validate_document_access(self, _document_id, _principal):
            return None

        def search(self, _query, _principal, _top_k, *, document_id=None):
            assert document_id == "doc-conflict"
            return [
                SimpleNamespace(
                    content="Primary region is APAC.",
                    metadata={
                        "document_id": "doc-conflict",
                        "source": "policy.pdf",
                        "file_type": "pdf",
                        "chunk_id": "c-1",
                        "page_number": 3,
                    },
                    relevance_score=1.0,
                ),
                SimpleNamespace(
                    content="Primary region is EMEA.",
                    metadata={
                        "document_id": "doc-conflict",
                        "source": "policy.pdf",
                        "file_type": "pdf",
                        "chunk_id": "c-2",
                        "page_number": 19,
                    },
                    relevance_score=0.9,
                ),
            ]

    result = extract_authorized_document_fields(
        "Primary region",
        [ExtractionField(name="Primary region", value_type="text", aliases=["primary region"])],
        UserPrincipal(user_id="employee-1"),
        ConflictingDocService(),
        document_id="doc-conflict",
    )
    assert result["status"] == "conflict"
    assert result["conflicting_fields_count"] == 1
    assert result["fields"][0]["status"] == "conflict"


def test_document_scoped_extraction_keeps_compact_resume_fallback():
    resume_chunks = [
        SimpleNamespace(
            content="Candidate Name: Jane Doe\nTechnical Skills: Python, FastAPI",
            metadata={
                "document_id": "doc-resume",
                "source": "resume.pdf",
                "file_type": "pdf",
                "chunk_id": "r-0",
                "page_number": 1,
            },
            relevance_score=0.0,
        ),
    ]

    class CompactResumeService:
        def __init__(self):
            self.compact_calls = 0

        def validate_document_access(self, _document_id, _principal):
            return None

        def search(self, _query, _principal, _top_k, *, document_id=None):
            assert document_id == "doc-resume"
            return []  # Simulates cross-encoder scoring < -5.0

        def get_authorized_document_chunks(self, document_id, _principal):
            assert document_id == "doc-resume"
            self.compact_calls += 1
            return list(resume_chunks)

    service = CompactResumeService()
    fields = [
        ExtractionField(name="Candidate Name", value_type="text", aliases=["candidate name"]),
        ExtractionField(name="Wi-Fi Password", value_type="text", aliases=["wi-fi password"]),
    ]
    result = extract_authorized_document_fields(
        "Extract candidate name and wi-fi password from resume",
        fields,
        UserPrincipal(user_id="owner"),
        service,
        document_id="doc-resume",
    )

    assert service.compact_calls == 1
    by_field = {item["field"]: item for item in result["fields"]}
    assert by_field["Candidate Name"]["status"] == "found"
    assert "Jane Doe" in by_field["Candidate Name"]["value"]
    assert by_field["Wi-Fi Password"]["status"] == "not_found"
