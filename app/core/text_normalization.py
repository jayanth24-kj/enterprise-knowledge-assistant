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
# e.g., AC-2, REQ-14, ERR-7741, ZX-904, SEC-4.1, v2.1, HR-102.
_COMPOUND_IDENTIFIER = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9.-]*[A-Za-z])(?=[A-Za-z0-9.-]*\d)"
    r"[A-Za-z]{1,10}[-.]?\d+(?:\.\d+)*(?![A-Za-z0-9(])"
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


def extract_identifiers(text: str) -> set[str]:
    """Extract standalone compound alphanumeric identifiers (lowercased)."""
    return {match.group(0).casefold() for match in _COMPOUND_IDENTIFIER.finditer(text)}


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
