"""Deterministic structured extraction with evidence quality checks."""

import re

from app.schemas.extraction import ExtractionField

_PATTERNS = {
    "date": re.compile(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
        r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4})\b",
        re.IGNORECASE,
    ),
    "time": re.compile(
        r"\b(?:(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:AM|PM|IST|UTC))?"
        r"|(?:0?[1-9]|1[0-2])(?::[0-5]\d)?\s*(?:AM|PM))\b",
        re.IGNORECASE,
    ),
    "number": re.compile(
        r"\b\d+(?:,\d{3})*(?:\.\d+)?(?:\s+(?:thousand|million|billion|trillion))?\b",
        re.IGNORECASE,
    ),
    "currency": re.compile(
        r"(?:\u20b9|INR\b|USD\b|\$|EUR\b|GBP\b)\s?\d+(?:,\d{3})*(?:\.\d{1,2})?"
        r"|\b(?:dollars?|rupees?|euros?|pounds?)\b",
        re.IGNORECASE,
    ),
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    "phone": re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"),
}

_DAY = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_DAY_RANGE = re.compile(
    rf"\b{_DAY}\s*(?:through|to|[-\u2013\u2014])\s*{_DAY}\b", re.IGNORECASE
)
_DAY_LIST = re.compile(
    rf"\b{_DAY}(?:\s*,\s*{_DAY})+(?:\s*(?:and|&)\s*{_DAY})?\b",
    re.IGNORECASE,
)
_TIME_RANGE = re.compile(
    r"\bfrom\s+(?P<start>(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:AM|PM|IST|UTC))?"
    r"|(?:0?[1-9]|1[0-2])(?::[0-5]\d)?\s*(?:AM|PM))"
    r"\s+to\s+(?P<end>(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:AM|PM|IST|UTC))?"
    r"|(?:0?[1-9]|1[0-2])(?::[0-5]\d)?\s*(?:AM|PM))",
    re.IGNORECASE,
)
_TIME_ZONE = re.compile(
    r"\b(?:India Standard Time|Coordinated Universal Time|Greenwich Mean Time|"
    r"Pacific Standard Time|Pacific Daylight Time|Eastern Standard Time|"
    r"Eastern Daylight Time|Central Standard Time|Central European Time|"
    r"Australian Eastern Standard Time|UTC|GMT|IST|PST|PDT|EST|EDT|CST|CEST|AEST)\b",
    re.IGNORECASE,
)
_DURATION = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:business|working|calendar)\s+days?\b",
    re.IGNORECASE,
)
_FORMATS = re.compile(
    r"\b(?:PDF|TXT|Markdown|DOCX?|XLSX?|PPTX?|CSV|JSON|HTML|XML)\b",
    re.IGNORECASE,
)


def _sentences(content: str) -> list[str]:
    # PDF extraction can wrap one logical sentence across physical lines.
    normalized = re.sub(r"\s*\n\s*", " ", content)
    return [
        item.strip()
        for item in re.split(r"(?<=[.!?])\s+", normalized)
        if item.strip()
    ]


def _field_context(field: ExtractionField) -> str:
    return " ".join([field.name, field.description or "", *(field.aliases or [])]).casefold()


def _field_kind(field: ExtractionField) -> str | None:
    context = _field_context(field)

    # Interpret monetary amount and currency-unit fields independently
    # of the value_type selected by the schema-generation model.
    if re.search(r"\b(currency unit|currency|denomination|denominated in)\b", context):
        return "currency_unit"
    if re.search(r"\b(budget amount|total budget|amount)\b", context):
        return "amount"

    if re.search(r"\b(working days|work days|available days|operating days|weekdays)\b", context):
        return "days"
    if re.search(r"\b(opening hours|operating hours|business hours)\b", context):
        return "hours"
    if re.search(r"\b(time zone|timezone)\b", context):
        return "timezone"
    if re.search(
        r"\b(standard request|document access request).{0,50}(target|processing)",
        context,
    ):
        return "duration"
    if re.search(
        r"\b(supported formats|supported document formats|file formats|document formats)\b",
        context,
    ):
        return "formats"
    if re.search(r"\b(classification level|document classification|classification)\b", context):
        return "classification"
    if re.search(r"\b(document purpose|purpose of (?:the )?document)\b", context):
        return "purpose"
    if re.search(
        r"\b(desk name|name of (?:the )?(?:knowledge operations )?desk|service desk name)\b",
        context,
    ):
        return "desk_name"
    return None


def _semantic_value(field: ExtractionField, sentence: str) -> str | None:
    context = _field_context(field)
    kind = _field_kind(field)

    if kind == "timezone":
        match = _TIME_ZONE.search(sentence)
        return match.group(0).strip() if match else None

    if kind == "hours":
        time_range = _TIME_RANGE.search(sentence)
        if time_range:
            return f"{time_range.group('start').strip()} to {time_range.group('end').strip()}"

    if kind == "days":
        match = _DAY_RANGE.search(sentence) or _DAY_LIST.search(sentence)
        if match:
            value = match.group(0).strip()
            value = re.sub(r"\s*[-\u2013\u2014]\s*", " through ", value)
            value = re.sub(r"\s+(?:to)\s+", " through ", value, flags=re.IGNORECASE)
            return value

    if field.value_type == "time":
        time_range = _TIME_RANGE.search(sentence)
        if time_range:
            if re.search(r"\b(closing|closed|end|ending|finish|until)\b", context):
                return time_range.group("end").strip()
            if re.search(r"\b(opening|opens|start|starting|begin)\b", context):
                return time_range.group("start").strip()

    return None


def _extract_project_name(sentence: str) -> str | None:
    """Extract an explicitly stated project name."""
    match = re.search(
        r"\bProject\s+[A-Z][A-Za-z0-9&'-]*(?:\s+[A-Z][A-Za-z0-9&'-]*){0,3}\b",
        sentence,
    )
    return match.group(0).strip() if match else None

def _extract_value(value_type: str, sentence: str, matched_alias: str | None = None) -> str | None:
    if value_type == "text":
        return sentence

    pattern = _PATTERNS.get(value_type)
    if pattern is None:
        return None

    matches = list(pattern.finditer(sentence))
    if not matches:
        return None

    if value_type == "time" and matched_alias and matched_alias.strip().casefold() == "to":
        return matches[-1].group(0).strip()

    return matches[0].group(0).strip()


def _value_key(value: str) -> str:
    """Normalize equivalent values for comparison."""
    normalized = " ".join(value.split()).casefold()
    normalized = re.sub(r"\s*[-\u2013\u2014]\s*", " through ", normalized)
    normalized = re.sub(r"\s+to\s+", " through ", normalized)
    return " ".join(normalized.split())


def _evidence_key(evidence: dict) -> tuple:
    return (
        evidence["document_id"],
        evidence["page_number"],
        " ".join(evidence["text"].split()).casefold(),
    )


def _source_excerpt(content: str, excerpt: str) -> str | None:
    words = excerpt.split()
    if not words:
        return None

    pattern = r"\s+".join(re.escape(word) for word in words)
    match = re.search(pattern, content)
    return match.group(0) if match else None


def _evidence_sort_key(evidence: dict) -> float:
    return evidence["relevance_score"]


def _adjacent_value(
    field: ExtractionField,
    lines: list[str],
    index: int,
) -> tuple[str, str] | None:
    """Extract values presented on the line immediately after a field label."""
    kind = _field_kind(field)
    line = lines[index].strip()
    next_line = lines[index + 1].strip() if index + 1 < len(lines) else ""

    if not next_line:
        return None

    if kind == "duration" and _DURATION.search(next_line):
        return _DURATION.search(next_line).group(0), f"{line}\n{next_line}"

    if kind == "formats" and _FORMATS.search(next_line):
        formats = [match.group(0).upper() if match.group(0).casefold() != "markdown"
                   else "Markdown" for match in _FORMATS.finditer(next_line)]
        return ", ".join(formats), f"{line}\n{next_line}"

    if kind == "classification":
        match = re.fullmatch(r"(Public|Internal|Confidential|Restricted)", next_line, re.IGNORECASE)
        if match:
            return match.group(0).capitalize(), f"{line}\n{next_line}"

    return None


def _extract_field_candidates(field: ExtractionField, chunks: list) -> tuple[list[dict], int]:
    aliases = field.aliases or [field.name]
    candidates: dict[str, dict] = {}
    seen_evidence: set[tuple] = set()
    duplicate_count = 0
    kind = _field_kind(field)

    for chunk in chunks:
        content = getattr(chunk, "content", "")
        metadata = getattr(chunk, "metadata", {})

        if not isinstance(content, str) or not isinstance(metadata, dict):
            continue

        lines = content.splitlines()

        # Only a matching label may trigger adjacent-line extraction.
        for index, line in enumerate(lines):
            matched_alias = next(
                (
                    alias
                    for alias in aliases
                    if re.search(re.escape(alias), line, re.IGNORECASE)
                ),
                None,
            )
            if not matched_alias:
                continue

            adjacent = _adjacent_value(field, lines, index)
            if adjacent is None:
                continue

            value, evidence_text = adjacent
            exact_evidence = _source_excerpt(content, evidence_text)
            if exact_evidence is None:
                continue
            evidence = {
                "text": exact_evidence,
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
            candidates.setdefault(key, {"value": value, "evidence": []})
            candidates[key]["evidence"].append(evidence)

        for sentence in _sentences(content):
            if (
                re.search(r"\bproject\s+name\b", _field_context(field))
                and re.search(
                    r"\bfictional\b.*\bmust not be treated\b",
                    sentence,
                    re.IGNORECASE,
                )
            ):
                continue
            if re.match(
                r"^\s*(?:testing note|retrieval(?:\s+test)?\s+question)\s*:",
                sentence,
                re.IGNORECASE,
            ):
                continue

            matched_alias = next(
                (
                    alias
                    for alias in aliases
                    if re.search(re.escape(alias), sentence, re.IGNORECASE)
                ),
                None,
            )

            value = None
            evidence_text = sentence

            if kind in {"hours", "timezone", "days"}:
                value = _semantic_value(field, sentence)
            elif kind == "desk_name":
                if re.fullmatch(
                    r"[A-Z][A-Za-z0-9&' -]{1,70}\bDesk\b",
                    sentence.strip(),
                ):
                    value = sentence.strip()
                elif matched_alias and re.match(
                    r"^\s*(?:desk name|service desk name)\s*:",
                    sentence,
                    re.IGNORECASE,
                ):
                    value = sentence.split(":", 1)[1].strip() or None
            elif field.value_type == "time":
                value = _semantic_value(field, sentence)
                if value is None and matched_alias:
                    value = _extract_value(
                        field.value_type, sentence, matched_alias
                    )
            elif kind == "amount" and matched_alias:
                value = _extract_value("number", sentence, matched_alias)
            elif kind == "currency_unit":
                currency_match = re.search(
                    r"\b(dollars?|rupees?|euros?|pounds?)\b",
                    sentence,
                    re.IGNORECASE,
                )
                if currency_match and _PATTERNS["number"].search(sentence):
                    value = currency_match.group(0)
                    matched_alias = matched_alias or "currency unit"
            elif kind == "classification" and matched_alias:
                match = re.search(
                    r"\b(?:document\s+)?classification\s*[:\-]\s*"
                    r"(Public|Internal|Confidential|Restricted)\b",
                    sentence,
                    re.IGNORECASE,
                )
                value = match.group(1).capitalize() if match else None
                evidence_text = match.group(0) if match else sentence
            elif kind == "purpose" and matched_alias:
                match = re.search(
                    r"\b(?:document\s+)?purpose\s*[:\-]\s*(.+)",
                    sentence,
                    re.IGNORECASE,
                )
                value = match.group(1).strip().rstrip(" .;") if match else None
                evidence_text = (
                    match.group(0).strip().rstrip(" .;") if match else sentence
                )
            elif re.search(r"\bproject\s+name\b", _field_context(field)):
                value = _extract_project_name(sentence)
            elif matched_alias:
                # A label by itself is not a value. Structured fields are
                # extracted from their adjacent value line above.
                if kind not in {"duration", "formats", "classification"}:
                    value = _extract_value(field.value_type, sentence, matched_alias)

            if value is None:
                continue

            exact_evidence = _source_excerpt(content, evidence_text)
            if exact_evidence is None:
                continue
            evidence = {
                "text": exact_evidence,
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
            candidates.setdefault(key, {"value": value, "evidence": []})
            candidates[key]["evidence"].append(evidence)

    ordered = list(candidates.values())
    for candidate in ordered:
        candidate["evidence"].sort(key=_evidence_sort_key, reverse=True)
    ordered.sort(
        key=lambda item: item["evidence"][0]["relevance_score"],
        reverse=True,
    )
    return ordered, duplicate_count


def extract_structured_fields(
    fields: list[ExtractionField],
    chunks: list | None = None,
    *,
    field_chunks: dict[str, list] | None = None,
    model_candidates: dict[str, list[dict]] | None = None,
    llm_assistance_statuses: dict[str, str] | None = None,
) -> dict:
    """Extract values, detect conflicts and preserve supporting evidence."""
    field_names = [field.name.casefold() for field in fields]
    if len(field_names) != len(set(field_names)):
        raise ValueError("Extraction field names must be unique.")

    extracted = []

    for field in fields:
        candidates, duplicate_count = _extract_field_candidates(
            field,
            (field_chunks or {}).get(field.name, chunks or []),
        )
        llm_candidates = (model_candidates or {}).get(field.name, [])

        candidate_map = {
            _value_key(candidate["value"]): candidate
            for candidate in candidates
        }
        seen_evidence = {
            (_evidence_key(evidence), _value_key(candidate["value"]))
            for candidate in candidate_map.values()
            for evidence in candidate["evidence"]
        }
        for model_candidate in llm_candidates:
            value = model_candidate["value"]
            evidence = model_candidate["evidence"]
            evidence_key = (_evidence_key(evidence), _value_key(value))
            if evidence_key in seen_evidence:
                duplicate_count += 1
                continue
            seen_evidence.add(evidence_key)

            key = _value_key(value)
            candidate_map.setdefault(key, {"value": value, "evidence": []})
            candidate_map[key]["evidence"].append(evidence)

        candidates = list(candidate_map.values())
        for candidate in candidates:
            candidate["evidence"].sort(key=_evidence_sort_key, reverse=True)
        candidates.sort(
            key=lambda item: item["evidence"][0]["relevance_score"],
            reverse=True,
        )

        conflicting = len(candidates) > 1

        if conflicting:
            field_status, value = "conflict", None
        elif candidates:
            field_status, value = "found", candidates[0]["value"]
        else:
            field_status, value = "not_found", None

        candidate_values = [
            {
                "value": candidate["value"],
                "evidence_count": len(candidate["evidence"]),
                "evidence": candidate["evidence"][:5],
            }
            for candidate in candidates
        ]
        all_evidence = [item for candidate in candidates for item in candidate["evidence"]]
        all_evidence.sort(key=_evidence_sort_key, reverse=True)

        extracted.append({
            "field": field.name,
            "value_type": field.value_type,
            "value": value,
            "status": field_status,
            "candidate_values": candidate_values,
            "conflicting_values": [item["value"] for item in candidates] if conflicting else [],
            "duplicate_evidence_count": duplicate_count,
            "evidence": all_evidence[:10],
            "llm_assistance_status": (llm_assistance_statuses or {}).get(
                field.name,
                "not_used",
            ),
        })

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
