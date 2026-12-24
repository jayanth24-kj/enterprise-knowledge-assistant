"""Deterministic structured extraction with evidence quality checks."""

import re

from app.schemas.extraction import ExtractionField

_PATTERNS = {
    "date": re.compile(
        r"\b(?:"
        r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
        r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
        r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}"
        r")\b",
        re.IGNORECASE,
    ),
    "time": re.compile(
        r"\b(?:"
        r"(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:AM|PM|IST|UTC))?"
        r"|(?:0?[1-9]|1[0-2])(?::[0-5]\d)?\s*(?:AM|PM)"
        r")\b",
        re.IGNORECASE,
    ),
    "number": re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b"),
    "currency": re.compile(
        r"(?:₹|INR\b|USD\b|\$)\s?\d+(?:,\d{3})*(?:\.\d{1,2})?",
        re.IGNORECASE,
    ),
    "email": re.compile(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        re.IGNORECASE,
    ),
    "phone": re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"),
}

_DAY = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"

_DAY_RANGE = re.compile(
    rf"\b{_DAY}\s*(?:through|to|[-–—])\s*{_DAY}\b",
    re.IGNORECASE,
)

_DAY_LIST = re.compile(
    rf"\b{_DAY}(?:\s*,\s*{_DAY})+(?:\s*(?:and|&)\s*{_DAY})?\b",
    re.IGNORECASE,
)

_TIME_RANGE = re.compile(
    r"\bfrom\s+"
    r"(?P<start>(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:AM|PM|IST|UTC))?"
    r"|(?:0?[1-9]|1[0-2])(?::[0-5]\d)?\s*(?:AM|PM))"
    r"\s+to\s+"
    r"(?P<end>(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:AM|PM|IST|UTC))?"
    r"|(?:0?[1-9]|1[0-2])(?::[0-5]\d)?\s*(?:AM|PM))",
    re.IGNORECASE,
)

_TIME_ZONE = re.compile(
    r"\b(?:"
    r"India Standard Time|Coordinated Universal Time|Greenwich Mean Time|"
    r"Pacific Standard Time|Pacific Daylight Time|Eastern Standard Time|"
    r"Eastern Daylight Time|Central Standard Time|Central European Time|"
    r"Australian Eastern Standard Time|UTC|GMT|IST|PST|PDT|EST|EDT|CST|"
    r"CEST|AEST"
    r")\b",
    re.IGNORECASE,
)


def _sentences(content: str) -> list[str]:
    return [item.strip() for item in re.split(r"(?<=[.!?])\s+|\n+", content) if item.strip()]


def _field_context(field: ExtractionField) -> str:
    return " ".join([field.name, field.description or "", *(field.aliases or [])]).casefold()


def _semantic_value(field: ExtractionField, sentence: str) -> str | None:
    context = _field_context(field)

    if re.search(r"\b(time zone|timezone)\b", context):
        match = _TIME_ZONE.search(sentence)
        if match:
            return match.group(0).strip()

    if re.search(
        r"\b(opening hours|operating hours|business hours)\b",
        context,
    ):
        time_range = _TIME_RANGE.search(sentence)
        if time_range:
            return f"{time_range.group('start').strip()} to {time_range.group('end').strip()}"

    if field.value_type == "time":
        time_range = _TIME_RANGE.search(sentence)
        if time_range:
            if re.search(r"\b(closing|closed|end|ending|finish|until)\b", context):
                return time_range.group("end").strip()

            if re.search(r"\b(opening|opens|start|starting|begin)\b", context):
                return time_range.group("start").strip()

    if field.value_type == "text" and re.search(
        r"\b(working days|work days|business days|weekdays|operating days)\b",
        context,
    ):
        match = _DAY_RANGE.search(sentence) or _DAY_LIST.search(sentence)
        if match:
            return match.group(0).strip()

    return None


def _extract_value(
    value_type: str,
    sentence: str,
    matched_alias: str | None = None,
) -> str | None:
    if value_type == "text":
        return sentence

    pattern = _PATTERNS.get(value_type)
    if pattern is None:
        return None

    matches = list(pattern.finditer(sentence))
    if not matches:
        return None

    if value_type == "time" and matched_alias:
        if matched_alias.strip().casefold() == "to":
            return matches[-1].group(0).strip()

    return matches[0].group(0).strip()


def _value_key(value: str) -> str:
    """Normalize values for comparison without changing displayed values."""
    return " ".join(value.split()).casefold()


def _evidence_key(evidence: dict) -> tuple:
    """Identify repeated evidence across overlapping retrieved chunks."""
    return (
        evidence["document_id"],
        evidence["page_number"],
        " ".join(evidence["text"].split()).casefold(),
    )


def _evidence_sort_key(evidence: dict) -> float:
    return evidence["relevance_score"]


def _extract_field_candidates(
    field: ExtractionField,
    chunks: list,
) -> tuple[list[dict], int]:
    aliases = field.aliases or [field.name]
    candidates: dict[str, dict] = {}
    seen_evidence: set[tuple] = set()
    duplicate_count = 0

    for chunk in chunks:
        content = getattr(chunk, "content", "")
        metadata = getattr(chunk, "metadata", {})

        if not isinstance(content, str) or not isinstance(metadata, dict):
            continue

        for sentence in _sentences(content):
            matched_alias = next(
                (
                    alias
                    for alias in aliases
                    if re.search(re.escape(alias), sentence, re.IGNORECASE)
                ),
                None,
            )

            value = None
            context = _field_context(field)
            is_hours_field = bool(
                re.search(
                    r"\b(opening hours|operating hours|business hours)\b",
                    context,
                )
            )
            is_timezone_field = bool(re.search(r"\b(time zone|timezone)\b", context))

            # Semantic fields require a value of the expected shape.
            # A heading or coincidental alias match is not sufficient evidence.
            if is_hours_field or is_timezone_field:
                value = _semantic_value(field, sentence)
                if value is None:
                    continue
            else:
                if matched_alias is not None:
                    value = _extract_value(
                        field.value_type,
                        sentence,
                        matched_alias,
                    )

                if value is None:
                    value = _semantic_value(field, sentence)

                if value is None:
                    continue

            evidence = {
                "text": sentence,
                "document_id": str(metadata.get("document_id", "")),
                "source": metadata.get("source"),
                "file_type": metadata.get("file_type"),
                "chunk_id": metadata.get("chunk_id"),
                "page_number": metadata.get("page_number"),
                "relevance_score": float(getattr(chunk, "relevance_score", 0.0)),
                "matched_alias": matched_alias,
            }

            evidence_key = _evidence_key(evidence)

            if evidence_key in seen_evidence:
                duplicate_count += 1
                continue

            seen_evidence.add(evidence_key)
            key = _value_key(value)

            if key not in candidates:
                candidates[key] = {
                    "value": value,
                    "evidence": [],
                }

            candidates[key]["evidence"].append(evidence)

    ordered = list(candidates.values())

    for candidate in ordered:
        candidate["evidence"].sort(
            key=_evidence_sort_key,
            reverse=True,
        )

    ordered.sort(
        key=lambda candidate: candidate["evidence"][0]["relevance_score"],
        reverse=True,
    )

    return ordered, duplicate_count


def extract_structured_fields(
    fields: list[ExtractionField],
    chunks: list,
) -> dict:
    """Extract values, detect conflicts and preserve supporting evidence."""
    extracted = []

    for field in fields:
        candidates, duplicate_count = _extract_field_candidates(
            field,
            chunks,
        )

        conflicting = len(candidates) > 1

        if conflicting:
            field_status = "conflict"
            value = None
        elif candidates:
            field_status = "found"
            value = candidates[0]["value"]
        else:
            field_status = "not_found"
            value = None

        candidate_values = [
            {
                "value": candidate["value"],
                "evidence_count": len(candidate["evidence"]),
                "evidence": candidate["evidence"][:5],
            }
            for candidate in candidates
        ]

        all_evidence = [evidence for candidate in candidates for evidence in candidate["evidence"]]
        all_evidence.sort(
            key=_evidence_sort_key,
            reverse=True,
        )

        extracted.append(
            {
                "field": field.name,
                "value_type": field.value_type,
                "value": value,
                "status": field_status,
                "candidate_values": candidate_values,
                "conflicting_values": (
                    [candidate["value"] for candidate in candidates] if conflicting else []
                ),
                "duplicate_evidence_count": duplicate_count,
                "evidence": all_evidence[:10],
            }
        )

    found_count = sum(item["status"] == "found" for item in extracted)
    conflict_fields = [item["field"] for item in extracted if item["status"] == "conflict"]
    missing_fields = [item["field"] for item in extracted if item["status"] == "not_found"]

    if conflict_fields:
        overall_status = "conflict"
    elif found_count == len(extracted):
        overall_status = "complete"
    elif found_count:
        overall_status = "partial"
    else:
        overall_status = "no_evidence"

    return {
        "status": overall_status,
        "fields_count": len(extracted),
        "fields_found": found_count,
        "missing_fields": missing_fields,
        "conflicting_fields": conflict_fields,
        "fields": extracted,
    }
