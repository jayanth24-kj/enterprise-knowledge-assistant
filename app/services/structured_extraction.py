"""Deterministic structured extraction with evidence quality checks."""

import re

from app.core.text_normalization import content_stems, stem_word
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
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)\s+"
    r"(?:(?:business|working|calendar)\s+)?(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?)\b",
    re.IGNORECASE,
)
_FORMATS = re.compile(
    r"\b(?:PDF|TXT|Markdown|DOCX?|XLSX?|PPTX?|CSV|JSON|HTML|XML)\b",
    re.IGNORECASE,
)
_EXTRACTION_STOPWORDS = frozenset({
    "period", "value", "limit", "interval", "threshold", "number", "count",
    "maximum", "minimum", "max", "min", "total", "amount", "level",
})
_BARE_NUMBER = re.compile(r"^\d+(?:,\d{3})*(?:\.\d+)?$")
_LEADING_NUMBER = re.compile(r"^(\d+(?:,\d{3})*(?:\.\d+)?)\s+\S")
_URL_OR_DOI = re.compile(
    r"https?://\S+|\bdoi\s*:\s*\S+|\b10\.\d{4,9}/\S+",
    re.IGNORECASE,
)
_OUTLINE_LETTER = re.compile(r"^\s*([a-z])\.\s+(.+)$")
_OUTLINE_NUMBER = re.compile(r"^\s*(\d{1,2})\.\s+(.+)$")
_OUTLINE_END = re.compile(
    r"^\s*(?:discussion|related\s+controls?|references?|appendix|"
    r"control\s+enhancements?)\s*:?",
    re.IGNORECASE,
)
_SPECIFIC_LETTER_FIELD = re.compile(
    r"(?:requirement|item|clause|sub-?control)\s+([a-z])\b|\(([a-z])\)\s*$",
    re.IGNORECASE,
)


def _stem_word(word: str) -> str:
    return stem_word(word)


def _content_stems(text: str) -> list[str]:
    return content_stems(text, extra_stopwords=_EXTRACTION_STOPWORDS)


def _contains_phrase(haystack: str, needle: str) -> bool:
    """Return True when needle appears in haystack on word boundaries."""
    clean_needle = " ".join(needle.split())
    if not clean_needle:
        return False
    pattern = re.compile(rf"(?<!\w){re.escape(clean_needle)}(?!\w)", re.IGNORECASE)
    return bool(pattern.search(" ".join(haystack.split())))


def _same_sentence(det_text: str, llm_text: str) -> bool:
    """Return True when two normalized evidence excerpts refer to the same sentence."""
    det = " ".join(det_text.split()).casefold()
    llm = " ".join(llm_text.split()).casefold()
    if not det or not llm:
        return False
    if det == llm:
        return True
    return _contains_phrase(det, llm) or _contains_phrase(llm, det)


def _is_stopword_only_alias(alias: str) -> bool:
    return not _content_stems(alias)


def _match_sentence_alias(
    field: ExtractionField,
    sentence: str,
    aliases: list[str],
    kind: str | None,
) -> str | None:
    """Match an alias by word-bounded exact phrase first, then stem overlap."""
    usable_aliases = [
        alias
        for alias in aliases
        if alias.strip() and not _is_stopword_only_alias(alias)
    ]

    exact = next(
        (
            alias
            for alias in usable_aliases
            if _contains_phrase(sentence, alias)
        ),
        None,
    )
    if exact is not None:
        return exact

    # Keep specialized label kinds strict so headings/notes do not false-match.
    if kind in {"classification", "purpose", "desk_name", "duration", "formats"}:
        return None

    sentence_stems = set(_content_stems(sentence))
    if not sentence_stems:
        return None

    # First check aliases where every meaningful word stem appears in the sentence.
    # For multi-word aliases, require at least two content stems to match unless
    # the alias itself was originally a single word.
    for alias in usable_aliases:
        alias_stems = list(dict.fromkeys(_content_stems(alias)))
        raw_words = re.findall(r"[a-z0-9]+", re.sub(r"[_-]+", " ", alias).casefold())
        if not alias_stems:
            continue
        if len(raw_words) > 1 and len(alias_stems) < 2:
            continue
        if all(stem in sentence_stems for stem in alias_stems):
            return alias

    # Fallback to high overlap with the field name's meaningful stems.
    name_stems = list(dict.fromkeys(_content_stems(field.name)))
    if len(name_stems) >= 2:
        matched_count = sum(1 for stem in name_stems if stem in sentence_stems)
        if matched_count >= 2 and matched_count / len(name_stems) >= 0.75:
            return field.name

    return None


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

    if re.search(
        r"\b(source page number|pdf page number|page number|document page)\b",
        field.name.casefold(),
    ) or re.search(
        r"\b(source page number|pdf page number|page number)\b",
        (field.description or "").casefold(),
    ):
        return "page_number"
    if re.search(
        r"\b(evidence text|supporting evidence|source excerpt|supporting excerpt)\b",
        field.name.casefold(),
    ):
        return "evidence_text"
    if re.search(
        r"\b(nested\s+(?:numbered\s+)?(?:sub-?)?(?:requirements?|items?|clauses?)|"
        r"numbered\s+sub-?(?:requirements?|items?))\b",
        context,
    ):
        return "nested_requirements"
    if _SPECIFIC_LETTER_FIELD.search(field.name):
        return "requirement_item"
    if re.search(
        r"\b(all\s+requirements?|lettered\s+requirements?|requirements?\s+list|"
        r"full\s+requirements?)\b",
        context,
    ):
        return "all_requirements"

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

    searchable = sentence
    if value_type == "number":
        # Mask URLs and DOI identifiers with equal-length spaces so DOI fragments
        # like 10.6028 are never extracted as document numeric values.
        searchable = _URL_OR_DOI.sub(lambda m: " " * len(m.group(0)), sentence)

    matches = list(pattern.finditer(searchable))
    if not matches:
        return None

    if value_type == "time" and matched_alias and matched_alias.strip().casefold() == "to":
        return matches[-1].group(0).strip()

    if value_type == "number" and len(matches) > 1 and matched_alias:
        target_stems = set(_content_stems(matched_alias))
        anchor_positions: list[int] = []
        exact_match = re.search(re.escape(matched_alias), sentence, re.IGNORECASE)
        if exact_match:
            anchor_positions.append((exact_match.start() + exact_match.end()) // 2)
        elif target_stems:
            for word_match in re.finditer(r"[a-z0-9]+", sentence, re.IGNORECASE):
                if _stem_word(word_match.group(0).casefold()) in target_stems:
                    anchor_positions.append((word_match.start() + word_match.end()) // 2)
        if anchor_positions:
            def _number_rank(match: re.Match) -> tuple[int, int]:
                prefix = sentence[max(0, match.start() - 16) : match.start()]
                is_reference_num = 1 if re.search(
                    r"\b(?:section|page|clause|article|step|version|item|figure|table|rev)\s*\.?\s*$",
                    prefix,
                    re.IGNORECASE,
                ) else 0
                mid = (match.start() + match.end()) // 2
                distance = min(abs(mid - pos) for pos in anchor_positions)
                return (is_reference_num, distance)

            return min(matches, key=_number_rank).group(0).strip()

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


def _stitch_chunks_for_outline(chunks: list) -> list[tuple[str, dict, float]]:
    """Order chunks by (document_id, page_number, chunk_index) and drop overlap dupes."""
    valid = []
    for chunk in chunks:
        content = getattr(chunk, "content", None)
        metadata = getattr(chunk, "metadata", None)
        if not isinstance(content, str) or not isinstance(metadata, dict):
            continue
        score = float(getattr(chunk, "relevance_score", 0.0))
        valid.append((content, metadata, score))

    def sort_key(item):
        meta = item[1]
        page = meta.get("page_number")
        idx = meta.get("chunk_index")
        return (
            str(meta.get("document_id", "")),
            page if isinstance(page, int) and not isinstance(page, bool) else 0,
            idx if isinstance(idx, int) and not isinstance(idx, bool) else 0,
        )

    valid.sort(key=sort_key)

    # Deduplicate overlapping boundary text between consecutive chunks of the same doc.
    stitched: list[tuple[str, dict, float]] = []
    for content, meta, score in valid:
        if stitched and stitched[-1][1].get("document_id") == meta.get("document_id"):
            prev_text = stitched[-1][0]
            max_ov = min(len(prev_text), len(content), 300)
            overlap_len = 0
            for k in range(max_ov, 15, -1):
                if prev_text.endswith(content[:k]):
                    overlap_len = k
                    break
            if overlap_len:
                content = content[overlap_len:]
        if content.strip():
            stitched.append((content, meta, score))
    return stitched


def parse_structured_outline(chunks: list) -> list[dict]:
    """Parse lettered items and nested numbered sub-items across contiguous chunks."""
    stitched = _stitch_chunks_for_outline(chunks)
    if not stitched:
        return []

    items: list[dict] = []
    current_letter: dict | None = None
    current_sub: dict | None = None
    seen_list = False
    stopped = False

    def flush_sub() -> None:
        nonlocal current_sub
        if current_letter is not None and current_sub is not None:
            current_sub["text"] = " ".join(current_sub["text"].split()).strip()
            current_letter["sub_items"].append(current_sub)
            current_sub = None

    def flush_letter() -> None:
        nonlocal current_letter
        flush_sub()
        if current_letter is not None:
            current_letter["text"] = " ".join(current_letter["text"].split()).strip()
            items.append(current_letter)
            current_letter = None

    for content, meta, score in stitched:
        if stopped:
            break
        ev_base = {
            "document_id": str(meta.get("document_id", "")),
            "source": meta.get("source"),
            "file_type": meta.get("file_type"),
            "chunk_id": meta.get("chunk_id"),
            "page_number": (
                meta.get("page_number")
                if isinstance(meta.get("page_number"), int)
                and not isinstance(meta.get("page_number"), bool)
                else None
            ),
            "relevance_score": score,
        }
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if seen_list and _OUTLINE_END.match(line):
                flush_letter()
                stopped = True
                break

            letter_match = _OUTLINE_LETTER.match(line)
            if letter_match:
                letter = letter_match.group(1).lower()
                # Accept 'a.' to start, or strictly sequential/forward letters inside a list.
                expected_ord = (
                    ord(items[-1]["letter"]) + 1
                    if (current_letter is None and items)
                    else (ord(current_letter["letter"]) + 1 if current_letter else ord("a"))
                )
                if (not seen_list and letter == "a") or (
                    seen_list and ord(letter) == expected_ord
                ):
                    flush_letter()
                    seen_list = True
                    current_letter = {
                        "letter": letter,
                        "text": letter_match.group(2).strip(),
                        "sub_items": [],
                        "evidence_meta": [ev_base],
                    }
                    continue

            if current_letter is not None:
                num_match = _OUTLINE_NUMBER.match(line)
                if num_match:
                    num = int(num_match.group(1))
                    expected_num = len(current_letter["sub_items"]) + (
                        2 if current_sub is not None else 1
                    )
                    if num == expected_num:
                        flush_sub()
                        current_sub = {
                            "number": num,
                            "parent": current_letter["letter"],
                            "text": num_match.group(2).strip(),
                            "evidence_meta": ev_base,
                        }
                        if ev_base["chunk_id"] not in {
                            m["chunk_id"] for m in current_letter["evidence_meta"]
                        }:
                            current_letter["evidence_meta"].append(ev_base)
                        continue

                if current_sub is not None:
                    current_sub["text"] += " " + line
                else:
                    current_letter["text"] += " " + line
                if ev_base["chunk_id"] not in {
                    m["chunk_id"] for m in current_letter["evidence_meta"]
                }:
                    current_letter["evidence_meta"].append(ev_base)

    flush_letter()
    return items


def _format_outline_item(item: dict) -> str:
    """Format a lettered requirement item including its nested numbered sub-items."""
    lines = [f"{item['letter']}. {item['text']}"]
    for sub in item["sub_items"]:
        lines.append(f"  {sub['number']}. {sub['text']}")
    return "\n".join(lines)


def _extract_outline_or_metadata_candidates(
    field: ExtractionField,
    kind: str,
    chunks: list,
) -> tuple[list[dict], int] | None:
    """Handle metadata (page_number, evidence_text) and structured outline fields."""
    if kind == "page_number":
        candidates: dict[str, dict] = {}
        seen: set[tuple] = set()
        dups = 0
        for chunk in chunks:
            meta = getattr(chunk, "metadata", None)
            if not isinstance(meta, dict):
                continue
            page = meta.get("page_number")
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                continue
            val = str(page)
            ev = {
                "text": f"Trusted document metadata: page_number={page}",
                "document_id": str(meta.get("document_id", "")),
                "source": meta.get("source"),
                "file_type": meta.get("file_type"),
                "chunk_id": meta.get("chunk_id"),
                "page_number": page,
                "relevance_score": float(getattr(chunk, "relevance_score", 0.0)),
                "matched_alias": "metadata.page_number",
            }
            ev_key = (ev["document_id"], page, ev["text"])
            if ev_key in seen:
                dups += 1
                continue
            seen.add(ev_key)
            candidates.setdefault(val, {"value": val, "evidence": []})
            candidates[val]["evidence"].append(ev)
        # Do not return body-regex numbers for page_number even when absent.
        return list(candidates.values()), dups

    if kind == "evidence_text":
        stitched = _stitch_chunks_for_outline(chunks)
        if not stitched:
            return [], 0
        first_meta = stitched[0][1]
        combined_text = "\n\n".join(part[0].strip() for part in stitched if part[0].strip())
        if not combined_text:
            return [], 0
        page = first_meta.get("page_number")
        ev = {
            "text": combined_text[:2000],
            "document_id": str(first_meta.get("document_id", "")),
            "source": first_meta.get("source"),
            "file_type": first_meta.get("file_type"),
            "chunk_id": first_meta.get("chunk_id"),
            "page_number": (
                page if isinstance(page, int) and not isinstance(page, bool) else None
            ),
            "relevance_score": stitched[0][2],
            "matched_alias": "section_evidence",
        }
        return [{"value": combined_text[:2000], "evidence": [ev]}], 0

    if kind in {"requirement_item", "nested_requirements", "all_requirements"}:
        # Group by document_id so two documents defining the same section ID
        # stay separate and genuine cross-document conflicts remain detectable.
        by_doc: dict[str, list] = {}
        for chunk in chunks:
            meta = getattr(chunk, "metadata", None)
            if isinstance(meta, dict):
                by_doc.setdefault(str(meta.get("document_id", "")), []).append(chunk)

        candidates = {}
        for doc_chunks in by_doc.values():
            outline = parse_structured_outline(doc_chunks)
            if not outline:
                continue

            if kind == "requirement_item":
                m = _SPECIFIC_LETTER_FIELD.search(field.name)
                target_letter = (m.group(1) or m.group(2)).lower() if m else None
                matched_items = [it for it in outline if it["letter"] == target_letter]
                if not matched_items:
                    continue
                item = matched_items[0]
                value = _format_outline_item(item)
                ev_list = [
                    {
                        "text": value,
                        "document_id": meta["document_id"],
                        "source": meta["source"],
                        "file_type": meta["file_type"],
                        "chunk_id": meta["chunk_id"],
                        "page_number": meta["page_number"],
                        "relevance_score": meta["relevance_score"],
                        "matched_alias": f"outline:{item['letter']}.",
                    }
                    for meta in item["evidence_meta"]
                ]
                candidates.setdefault(_value_key(value), {"value": value, "evidence": []})
                candidates[_value_key(value)]["evidence"].extend(ev_list[:1])

            elif kind == "nested_requirements":
                nested_lines = []
                ev_meta = None
                for item in outline:
                    for sub in item["sub_items"]:
                        nested_lines.append(
                            f"{item['letter']}({sub['number']}). {sub['text']}"
                        )
                        if ev_meta is None:
                            ev_meta = sub["evidence_meta"]
                if not nested_lines or ev_meta is None:
                    continue
                value = "\n".join(nested_lines)
                ev = {
                    "text": value,
                    "document_id": ev_meta["document_id"],
                    "source": ev_meta["source"],
                    "file_type": ev_meta["file_type"],
                    "chunk_id": ev_meta["chunk_id"],
                    "page_number": ev_meta["page_number"],
                    "relevance_score": ev_meta["relevance_score"],
                    "matched_alias": "outline:nested",
                }
                candidates.setdefault(_value_key(value), {"value": value, "evidence": []})
                candidates[_value_key(value)]["evidence"].append(ev)

            elif kind == "all_requirements":
                value = "\n".join(_format_outline_item(item) for item in outline)
                ev_meta = outline[0]["evidence_meta"][0]
                ev = {
                    "text": value,
                    "document_id": ev_meta["document_id"],
                    "source": ev_meta["source"],
                    "file_type": ev_meta["file_type"],
                    "chunk_id": ev_meta["chunk_id"],
                    "page_number": ev_meta["page_number"],
                    "relevance_score": ev_meta["relevance_score"],
                    "matched_alias": "outline:all",
                }
                candidates.setdefault(_value_key(value), {"value": value, "evidence": []})
                candidates[_value_key(value)]["evidence"].append(ev)

        ordered = list(candidates.values())
        if ordered:
            ordered.sort(
                key=lambda item: item["evidence"][0]["relevance_score"],
                reverse=True,
            )
            return ordered, 0
        if kind in {"nested_requirements", "all_requirements"}:
            return [], 0

    return None


def _extract_field_candidates(field: ExtractionField, chunks: list) -> tuple[list[dict], int]:
    aliases = field.aliases or [field.name]
    candidates: dict[str, dict] = {}
    seen_evidence: set[tuple] = set()
    duplicate_count = 0
    kind = _field_kind(field)

    specialized = _extract_outline_or_metadata_candidates(field, kind or "", chunks)
    if specialized is not None:
        return specialized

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

            matched_alias = _match_sentence_alias(field, sentence, aliases, kind)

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


def _is_full_sentence_dump(
    field: ExtractionField,
    kind: str | None,
    candidate_value: str,
    evidence: dict,
) -> bool:
    """Return True when a deterministic text value is just the raw sentence."""
    if field.value_type != "text" or kind is not None:
        return False
    if re.search(r"\bproject\s+name\b", _field_context(field)):
        return False
    norm_val = " ".join(candidate_value.split()).casefold()
    norm_ev = " ".join(evidence["text"].split()).casefold()
    return bool(norm_val) and norm_val == norm_ev


def _bare_number_matches_with_unit(
    bare_value: str,
    unit_value: str,
) -> bool:
    """Return True when bare_value is just the numeric part of unit_value."""
    bare = bare_value.strip()
    unit = unit_value.strip()
    if not _BARE_NUMBER.fullmatch(bare):
        return False
    match = _LEADING_NUMBER.match(unit)
    return bool(match and match.group(1) == bare)


def extract_structured_fields(
    fields: list[ExtractionField],
    chunks: list | None = None,
    *,
    field_chunks: dict[str, list] | None = None,
    model_candidates: dict[str, list[dict]] | None = None,
    llm_assistance_statuses: dict[str, str] | None = None,
    prefer_llm_for_free_text: bool = False,
) -> dict:
    """Extract values, detect conflicts and preserve supporting evidence."""
    field_names = [field.name.casefold() for field in fields]
    if len(field_names) != len(set(field_names)):
        raise ValueError("Extraction field names must be unique.")

    extracted = []

    for field in fields:
        kind = _field_kind(field)
        candidates, duplicate_count = _extract_field_candidates(
            field,
            (field_chunks or {}).get(field.name, chunks or []),
        )
        llm_candidates = (model_candidates or {}).get(field.name, [])

        # When LLM extraction is explicitly enabled and returned verified
        # verbatim spans, suppress raw full-sentence deterministic dumps and
        # bare numeric candidates ONLY for the exact same (document_id,
        # page_number) and the same sentence where the LLM value matches on
        # word boundaries. Conflicts across sentences, pages, or documents
        # remain fully preserved.
        if prefer_llm_for_free_text and llm_candidates:
            llm_entries_by_loc: dict[tuple, list[tuple[str, str]]] = {}
            for model_candidate in llm_candidates:
                ev = model_candidate["evidence"]
                loc = (ev["document_id"], ev["page_number"])
                llm_entries_by_loc.setdefault(loc, []).append(
                    (
                        " ".join(model_candidate["value"].split()),
                        " ".join(ev["text"].split()),
                    )
                )

            filtered_candidates = []
            for candidate in candidates:
                remaining_ev = []
                for ev in candidate["evidence"]:
                    loc = (ev["document_id"], ev["page_number"])
                    llm_entries = llm_entries_by_loc.get(loc, [])
                    norm_ev_text = " ".join(ev["text"].split())
                    is_subsumed_dump = (
                        _is_full_sentence_dump(field, kind, candidate["value"], ev)
                        and any(
                            _same_sentence(norm_ev_text, llm_ev)
                            and _contains_phrase(norm_ev_text, llm_val)
                            for llm_val, llm_ev in llm_entries
                        )
                    )
                    is_subsumed_number = (
                        field.value_type == "number"
                        and any(
                            _same_sentence(norm_ev_text, llm_ev)
                            and _bare_number_matches_with_unit(candidate["value"], llm_val)
                            and _contains_phrase(norm_ev_text, llm_val)
                            for llm_val, llm_ev in llm_entries
                        )
                    )
                    if is_subsumed_dump or is_subsumed_number:
                        duplicate_count += 1
                        continue
                    remaining_ev.append(ev)
                if remaining_ev:
                    filtered_candidates.append(
                        {"value": candidate["value"], "evidence": remaining_ev}
                    )
            candidates = filtered_candidates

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
    conflicting_count = len(conflict_fields)
    missing_count = len(missing_fields)

    if found_count + conflicting_count + missing_count != len(extracted):
        raise AssertionError("Extraction field counts are internally inconsistent.")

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
        "conflicting_fields_count": conflicting_count,
        "missing_fields_count": missing_count,
        "missing_fields": missing_fields,
        "conflicting_fields": conflict_fields,
        "fields": extracted,
    }
