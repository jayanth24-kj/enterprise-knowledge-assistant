"""Shared conservative English text normalization helpers for RAG and extraction."""

import re

STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "for", "on", "at", "by", "with", "from", "as",
    "and", "or", "but", "if", "not", "no", "it", "its", "this", "that",
    "these", "those", "what", "when", "where", "which", "who", "whom",
    "how", "why", "do", "does", "did", "can", "could", "will", "would",
    "shall", "should", "may", "might", "must", "has", "have", "had",
})

# Generic instruction words ignored during lexical scoring so verbose prompts
# do not drown out document-specific subject terms and identifiers.
INSTRUCTION_STOPWORDS = frozenset({
    "list", "every", "all", "each", "include", "including", "order",
    "omit", "omitting", "complete", "entire", "full", "verbatim", "exact",
    "enumerate", "provide", "please", "show", "tell", "give", "return",
    "extract", "sub", "lettered", "numbered", "their", "any", "into",
})

# Compound alphanumeric identifiers containing both letter(s) and digit(s),
# including optional parenthesized sub-identifiers, e.g., AC-2, AC-2(3),
# AC-2(12), SEC-4(a), ISO-27001(A.5), ERR-7741, SEC-4.1, v2.1, HR-102.
_COMPOUND_IDENTIFIER = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9.-]*[A-Za-z])(?=[A-Za-z0-9.-]*\d)"
    r"[A-Za-z]{1,10}[-.]?\d+(?:\.\d+)*"
    r"(?:\([A-Za-z0-9]{1,6}(?:\.[A-Za-z0-9]{1,4})*\))?"
    r"(?![A-Za-z0-9(])"
)

_EXHAUSTIVE_PATTERNS = (
    re.compile(
        r"\b(?:list|enumerate|show|give|provide|include|return|extract|state|summarize)\s+"
        r"(?:all|every|each|the\s+complete|the\s+full|the\s+entire)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:all|every)\b.{0,45}\b(?:requirements?|items?|steps?|clauses?|sections?|"
        r"rules?|provisions?|criteria|sub-?requirements?|sub-?items?|obligations?|"
        r"conditions?|controls?|components?|elements?|points?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:in\s+order|do\s+not\s+omit|without\s+omitting|complete\s+list|"
        r"full\s+list|entire\s+section|lettered\s+\w+|numbered\s+sub-?\w+)\b",
        re.IGNORECASE,
    ),
)

_COMMENTARY_PATTERNS = (
    re.compile(
        r"\b(?:discussion|rationale|related\s+controls?|references?|notes?)\b",
        re.IGNORECASE,
    ),
)


def requests_section_commentary(query: str) -> bool:
    """Return True when a query explicitly asks for discussion or related-control commentary."""
    if not isinstance(query, str) or not query.strip():
        return False
    return any(pattern.search(query) for pattern in _COMMENTARY_PATTERNS)


_SUBSECTION_INVENTORY_PATTERNS = (
    re.compile(
        r"\b(?:list|enumerate|show|give|provide|include|return|extract|identify|inventory)\b"
        r".{0,45}\b(?:all|every|each|complete|full|entire)\b"
        r".{0,60}\b(?:enhancements?|sub-?controls?|sub-?sections?|child\s+sections?|"
        r"numbered\s+(?:requirements?|items?|clauses?|sub-?sections?|entries))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:all|every)\b.{0,60}\b(?:enhancements?|sub-?controls?|sub-?sections?|"
        r"child\s+sections?|numbered\s+(?:requirements?|items?|clauses?|sub-?sections?|entries))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:complete|full|exhaustive)\s+(?:list|inventory|catalog)\s+of\b"
        r".{0,60}\b(?:enhancements?|sub-?controls?|sub-?sections?|child\s+sections?|"
        r"numbered\s+(?:requirements?|items?|clauses?|sub-?sections?|entries))\b",
        re.IGNORECASE,
    ),
)


def requests_subsection_inventory(query: str) -> bool:
    """Return True when a query asks to enumerate all child sections or enhancements."""
    if not isinstance(query, str) or not query.strip():
        return False
    return any(pattern.search(query) for pattern in _SUBSECTION_INVENTORY_PATTERNS)


def extract_identifiers(text: str) -> set[str]:
    """Extract standalone compound alphanumeric identifiers (lowercased)."""
    return {match.group(0).casefold() for match in _COMPOUND_IDENTIFIER.finditer(text)}


_NAMED_SECTION_ID = re.compile(
    r"(?<![A-Za-z0-9])\b(section|chapter|article|part)\s+(\d+)(?!(?:\.\d|\d|\())",
    re.IGNORECASE,
)


def extract_named_section_identifiers(text: str) -> set[str]:
    """Extract canonical non-compound section identifiers (e.g. 'section 4', 'chapter 3')."""
    if not isinstance(text, str) or not text.strip():
        return set()
    return {
        f"{match.group(1).casefold()} {match.group(2)}"
        for match in _NAMED_SECTION_ID.finditer(text)
    }


_TRAILING_HEADING_TERMINATORS = re.compile(
    r"^\s*(?:discussion|related\s+controls?|references?|appendix|"
    r"control\s+enhancements?|notes?)\s*:?",
    re.IGNORECASE,
)
_TRAILING_HEADING_LINE = re.compile(
    r"^\s*(?:"
    r"\(\s*[A-Za-z0-9]{1,6}(?:\.[A-Za-z0-9]{1,4})*\s*\)\s+[A-Z]"
    r"|[A-Za-z]{1,10}[-.]?\d+(?:\.\d+)*(?:\([A-Za-z0-9]{1,6}(?:\.[A-Za-z0-9]{1,4})*\))?\s+[A-Z]"
    r"|\d+(?:\.\d+)+\s+[A-Z]"
    r"|(?i:section|clause|article|part|subsection)\s+[A-Za-z0-9.-]+"
    r").{2,110}$"
)
_PAREN_SUB_ID = re.compile(r"\(\s*([A-Za-z0-9]{1,6}(?:\.[A-Za-z0-9]{1,4})*)\s*\)")


def extract_orphaned_trailing_heading(text: str) -> str | None:
    """Return a trailing structured heading line left at the end of a chunk, if any."""
    if not isinstance(text, str) or not text.strip():
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    last = lines[-1]
    if len(last) < 5 or len(last) > 120:
        return None
    if last[-1] in ".!?;,:":
        return None
    if _TRAILING_HEADING_TERMINATORS.match(last):
        return None
    if not _TRAILING_HEADING_LINE.match(last):
        return None
    # Require title-like casing on the first heading token after any marker
    # (avoid matching ordinary lowercase prose starting with e.g. "(a) the user...").
    return last


def heading_matches_query(heading: str, query: str) -> bool:
    """Return True when a trailing subsection/enhancement heading matches the query."""
    if not heading or not query:
        return False

    h_ids = extract_identifiers(heading)
    q_ids = extract_identifiers(query)
    if h_ids and q_ids:
        # Reject conflicting explicit control/section families (e.g., AC-2(3) vs AU-2(3)).
        if not (h_ids & q_ids):
            return False
        return True

    h_stems = set(content_stems(heading, extra_stopwords=INSTRUCTION_STOPWORDS))
    q_stems = set(content_stems(query, extra_stopwords=INSTRUCTION_STOPWORDS))
    overlap = h_stems & q_stems
    if not overlap:
        return False
    required = 1 if len(h_stems) == 1 else 2

    heading_lead = _PAREN_SUB_ID.match(heading)
    query_subs = {m.group(1).casefold() for m in _PAREN_SUB_ID.finditer(query)}
    if heading_lead and query_subs:
        sub_token = heading_lead.group(1).casefold()
        if sub_token not in query_subs:
            return False
        return len(overlap) >= required

    return len(overlap) >= required


def is_exhaustive_query(query: str) -> bool:
    """Return True when a query asks for a complete list or full ordered section."""
    if not isinstance(query, str) or not query.strip():
        return False
    return any(pattern.search(query) for pattern in _EXHAUSTIVE_PATTERNS)

# Suffix rules for common English derivational morphology (domain-agnostic).
_DERIVATIONAL_RULES = (
    ("tention", "tain", 8),
    ("tenance", "tain", 9),
    ("pension", "pend", 8),
    ("sension", "send", 8),
    ("iance", "y", 8),
    ("ation", "", 9),
    ("ition", "", 9),
    ("tion", "", 8),
    ("sion", "", 8),
    ("ment", "", 8),
    ("ness", "", 8),
    ("ance", "", 8),
    ("ence", "", 8),
    ("able", "", 8),
    ("ible", "", 8),
    ("ure", "", 6),
    ("age", "", 6),
    ("ied", "y", 6),
    ("ies", "y", 6),
    ("ing", "", 7),
    ("ers", "", 7),
    ("est", "", 7),
    ("ity", "", 7),
    ("ed", "", 6),
    ("es", "", 6),
    ("al", "", 7),
    ("y", "", 6),
    ("s", "", 5),
)


def stem_word(token: str) -> str:
    """Apply conservative English suffix normalization for matching and recall."""
    word = token.casefold()
    if len(word) < 5:
        return word

    # Preserve silent-e/consonant distinction for common -ited past participles
    # where stripping -ed collapses onto an unrelated root (e.g. united vs unit).
    if word.endswith("ited") and len(word) <= 6:
        return word[:-1]

    for suffix, replacement, min_length in _DERIVATIONAL_RULES:
        if len(word) >= min_length and word.endswith(suffix):
            stem = word[: -len(suffix)] + replacement
            if len(stem) >= 4:
                if len(stem) >= 6 and stem.endswith("y"):
                    return stem[:-1]
                if len(stem) >= 5 and stem.endswith("e"):
                    return stem[:-1]
                # Collapse doubled final consonant created by suffix stripping
                # (e.g. "submitted" -> "submitt" -> "submit").
                if len(stem) >= 5 and stem[-1] == stem[-2] and stem[-1] in "bdfglmnprt":
                    return stem[:-1]
                return stem

    if len(word) >= 5 and word.endswith("e"):
        return word[:-1]

    return word


def content_stems(text: str, extra_stopwords: frozenset[str] = frozenset()) -> list[str]:
    """Return ordered content-word stems with stopwords removed."""
    normalized = re.sub(r"[_-]+", " ", text)
    words = re.findall(r"[a-z0-9]+", normalized.casefold())
    excluded = STOPWORDS | extra_stopwords
    return [
        stem_word(word)
        for word in words
        if len(word) >= 2 and word not in excluded
    ]
