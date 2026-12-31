"""Persistent ChromaDB vector storage with authorization-aware retrieval."""

import hashlib
import logging
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Protocol

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings

from app.core.config import Settings, get_settings
from app.core.text_normalization import (
    INSTRUCTION_STOPWORDS,
    content_stems,
    extract_identifiers,
    extract_named_section_identifiers,
    extract_orphaned_trailing_heading,
    heading_matches_query,
    requests_section_commentary,
    requests_subsection_inventory,
)
from app.embeddings.nvidia import EmbeddingError
from app.ingestion.chunker import DocumentChunk
from app.retrieval.local_reranker import LocalONNXReranker, RerankerError
from app.security.authorization import (
    AuthorizationDecision,
    UserPrincipal,
    authorize_document,
)


class EmbeddingProvider(Protocol):
    """Interface required by the vector store."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class VectorStoreError(RuntimeError):
    """Raised when vector storage or retrieval cannot be completed."""


class DocumentNotFoundError(VectorStoreError):
    """Raised when an explicitly requested document does not exist."""


class DocumentAccessDeniedError(VectorStoreError):
    """Raised when the authenticated principal cannot access a requested document."""


_LIST_MARKER_LINE = re.compile(
    r"^\s*(?:[a-z]\.|[0-9]{1,2}\.|\([a-z0-9]{1,3}\)|[-*\u2022])\s+\S",
    re.IGNORECASE,
)
_SECTION_END_LINE = re.compile(
    r"^\s*(?:discussion|related\s+controls?|references?|appendix|"
    r"control\s+enhancements?|notes?\s*:)\s*:?",
    re.IGNORECASE,
)
_COMMENTARY_LINE = re.compile(
    r"^\s*(?:discussion|rationale|notes?|related\s+controls?|references?)\s*:",
    re.IGNORECASE,
)
_HEADING_ID_LINE = re.compile(
    r"^\s*([A-Za-z]{1,10}[-.]?\d+(?:\.\d+)*"
    r"(?:\([A-Za-z0-9]{1,6}(?:\.[A-Za-z0-9]{1,4})*\))?)"
    r"(?![A-Za-z0-9(])\s+([A-Z][A-Za-z0-9\s,&/'()-]{2,80})\s*$"
)
_DIVIDER_LINE = re.compile(r"^[\s_=*~-]{4,}$")
_PAGE_BANNER_LINE = re.compile(
    r"^(?:(?:chapter|section|appendix)\s+[a-z0-9ivxlc]+\s+)?page\s+\d+(?:\s+of\s+\d+)?$",
    re.IGNORECASE,
)
_URL_BANNER_LINE = re.compile(
    r"^(?:this\s+publication\s+is\s+available|https?://|doi\s*:)",
    re.IGNORECASE,
)
_INCOMPLETE_ENDING_WORDS = frozenset({
    "a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "from",
    "with", "without", "as", "and", "or", "but", "into", "within",
    "through", "between", "under", "over", "that", "which", "who",
    "whose", "such", "including", "their", "its", "is", "are", "was",
    "were", "be", "been", "being", "may", "must", "shall", "should",
    "will", "would", "can", "could",
})


def _normalize_edge_line(line: str) -> str:
    return " ".join(line.split()).casefold()


def _is_running_edge_line(line: str, repeated_lines: frozenset[str]) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if _normalize_edge_line(stripped) in repeated_lines:
        return True
    if _DIVIDER_LINE.match(stripped):
        return True
    if _PAGE_BANNER_LINE.match(stripped):
        return True
    if _URL_BANNER_LINE.match(stripped):
        return True
    if re.search(r"\s{3,}", stripped):
        alpha = [ch for ch in stripped if ch.isalpha()]
        if alpha and sum(ch.isupper() for ch in alpha) / len(alpha) >= 0.85:
            return True
    return False


def _strip_running_headers(text: str, repeated_lines: frozenset[str] = frozenset()) -> str:
    lines = text.splitlines()
    start = 0
    while start < len(lines) and _is_running_edge_line(lines[start], repeated_lines):
        start += 1
    end = len(lines)
    while end > start and _is_running_edge_line(lines[end - 1], repeated_lines):
        end -= 1
    return "\n".join(lines[start:end])


def _detect_repeated_edge_lines(page_texts: list[tuple[int | None, str]]) -> frozenset[str]:
    """Identify header/footer lines repeated across two or more distinct pages."""
    line_pages: dict[str, set[int]] = {}
    for page, text in page_texts:
        if page is None:
            continue
        non_empty = [line.strip() for line in text.splitlines() if line.strip()]
        edge_lines = non_empty[:5] + (non_empty[-3:] if len(non_empty) > 5 else [])
        for line in edge_lines:
            norm = _normalize_edge_line(line)
            if len(norm) >= 6:
                line_pages.setdefault(norm, set()).add(page)
    return frozenset(line for line, pages in line_pages.items() if len(pages) >= 2)


def _ends_with_incomplete_word(text: str) -> bool:
    stripped = text.rstrip()
    if not stripped or stripped[-1] in ".!?":
        return False
    match = re.search(r"\b([A-Za-z]+)$", stripped)
    return bool(match and match.group(1).casefold() in _INCOMPLETE_ENDING_WORDS)


def _retrieval_stems(text: str) -> set[str]:
    return set(content_stems(text, extra_stopwords=INSTRUCTION_STOPWORDS))


def _contains_standalone_identifier(text: str, identifier: str) -> bool:
    pattern = re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(identifier)}(?![A-Za-z0-9(])",
        re.IGNORECASE,
    )
    return bool(pattern.search(text))


_TABLE_ID_ROW = re.compile(
    r"^\s*[A-Za-z]{1,10}[-.]?\d+(?:\.\d+)*"
    r"(?:\([A-Za-z0-9]{1,6}(?:\.[A-Za-z0-9]{1,4})*\))?\s+[A-Z]",
)
_TABLE_HEADER_LINE = re.compile(
    r"(?im)^\s*(?:table\s+[A-Z0-9.-]+:|control\s+number\b|table\s+of\s+contents\b)",
)
_SUBSECTION_HEADING_LINE = re.compile(
    r"^\s*\(\s*([A-Za-z0-9]{1,6}(?:\.[A-Za-z0-9]{1,4})*)\s*\)\s+"
    r"([A-Z][A-Za-z0-9\s,&/'()|-]{2,110})\s*$"
)
_PAREN_TOKEN = re.compile(r"\(([A-Za-z0-9]{1,6}(?:\.[A-Za-z0-9]{1,4})*)\)")
_NAMED_PARENT_HEADING_LINE = re.compile(
    r"^\s*(?i:(section|chapter|article|part))\s+(\d+)(?![.\d(])"
    r"(?:\s*[:.\-\u2013\u2014]\s*|\s+)"
    r"([A-Z][A-Za-z0-9\s,&/'()|\-]{1,100})\s*$"
)
_DOTTED_CHILD_PREFIX = re.compile(
    r"^\s*(?:(?i:section|subsection|chapter|article|part|clause|item|enhancement)\s+)?"
    r"(\d+)\.\d+"
)
_WITHDRAWN_LINE = re.compile(r"\bwithdrawn\b", re.IGNORECASE)
_CHILD_HEADING_PATTERNS = (
    _SUBSECTION_HEADING_LINE,
    re.compile(
        r"^\s*[A-Za-z]{1,10}[-.]?\d+(?:\.\d+)*"
        r"\([A-Za-z0-9]{1,6}(?:\.[A-Za-z0-9]{1,4})*\)\s+[A-Z]"
    ),
    re.compile(
        r"^\s*(?:(?i:section|subsection|chapter|article|part|clause|item|enhancement))\s+"
        r"\d+(?:\.\d+)+\s+[A-Z]"
    ),
    re.compile(
        r"^\s*\d+(?:\.\d+)+\s+[A-Z][A-Za-z0-9\s,&/'()|\-]{2,110}\s*$"
    ),
)


def _anchor_major_number(anchor_base_ids: set[str]) -> str | None:
    """Return the numeric section number when anchor_base_ids holds a single named section."""
    nums = {
        parts[1]
        for ident in anchor_base_ids
        if " " in ident and len(parts := ident.split()) == 2 and parts[1].isdigit()
    }
    return next(iter(nums)) if len(nums) == 1 else None


def _is_child_heading_line(line: str, anchor_base_ids: set[str]) -> bool:
    """Return True when line looks like a numbered child/enhancement heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 140:
        return False
    if _COMMENTARY_LINE.match(stripped):
        return False

    sub_match = _SUBSECTION_HEADING_LINE.match(stripped)
    if sub_match:
        token = sub_match.group(1)
        title = sub_match.group(2).strip()
        has_digit = any(ch.isdigit() for ch in token)
        if not has_digit:
            # Avoid matching wrapped single-letter prose list items such as
            # "(d) Revoke access when privileged role assignments are no longer".
            # Accept alphabetic parenthesized headings only when formatted as
            # headings (pipe-separated or predominantly uppercase).
            alpha = [ch for ch in title if ch.isalpha()]
            upper_ratio = (sum(ch.isupper() for ch in alpha) / len(alpha)) if alpha else 0.0
            if "|" not in title and upper_ratio < 0.80:
                return False
        return True

    major = _anchor_major_number(anchor_base_ids)
    for pattern in _CHILD_HEADING_PATTERNS[1:]:
        if pattern.match(stripped):
            # Ignore compound IDs belonging to a different parent family.
            id_match = _HEADING_ID_LINE.match(stripped)
            if id_match and anchor_base_ids:
                base_id = id_match.group(1).casefold().split("(", 1)[0]
                if base_id not in anchor_base_ids:
                    return False
            # For named numeric parent sections (e.g. "section 4"), require
            # dotted children (e.g. "4.1", "4.2.1") to match that major number.
            if major is not None:
                dotted = _DOTTED_CHILD_PREFIX.match(stripped)
                if dotted and dotted.group(1) != major:
                    return False
            return True
    return False


def _match_named_parent_heading(line: str) -> str | None:
    """Return canonical parent id (e.g. 'section 5') for a standalone named heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 140:
        return None
    if stripped[-1] in ".,;!?":
        return None
    match = _NAMED_PARENT_HEADING_LINE.match(stripped)
    if not match:
        return None
    return f"{match.group(1).casefold()} {match.group(2)}"


def _is_wrapped_prose_prev_line(prev_line: str | None) -> bool:
    """Return True when the preceding line ends mid-sentence or introduces a reference."""
    if not prev_line:
        return False
    stripped = prev_line.strip()
    if not stripped:
        return False
    if stripped[-1] in ",;:-":
        return True
    return _ends_with_incomplete_word(stripped)


def _is_next_parent_heading(
    line: str,
    anchor_base_ids: set[str],
    *,
    prev_line: str | None = None,
) -> bool:
    """Return True when line begins a different parent-level control/section."""
    stripped = line.strip()
    if not stripped or not anchor_base_ids:
        return False
    if stripped[-1] in ".,;!?":
        return False
    if _is_wrapped_prose_prev_line(prev_line):
        return False

    match = _HEADING_ID_LINE.match(stripped)
    if match:
        found_id = match.group(1).casefold()
        base_id = found_id.split("(", 1)[0]
        return base_id not in anchor_base_ids

    named_id = _match_named_parent_heading(stripped)
    if named_id is not None:
        return named_id not in anchor_base_ids

    return False


def _extract_anchor_base_id(
    content: str,
    candidate_identifiers: set[str],
    named_section_identifiers: set[str] | None = None,
) -> str | None:
    """Extract the base heading identifier directly from the matched anchor chunk."""
    if candidate_identifiers:
        candidate_bases = {ident.split("(", 1)[0] for ident in candidate_identifiers}
        for line in content.splitlines():
            match = _HEADING_ID_LINE.match(line.strip())
            if not match:
                continue
            found_id = match.group(1).casefold()
            found_base = found_id.split("(", 1)[0]
            if found_id in candidate_identifiers or found_base in candidate_bases:
                return found_base

    if named_section_identifiers:
        for line in content.splitlines():
            named_id = _match_named_parent_heading(line)
            if named_id is not None and named_id in named_section_identifiers:
                return named_id

    return None


def _has_named_section_heading(
    content: str,
    named_section_identifiers: set[str],
) -> bool:
    """Return True if content contains a standalone heading for a named section."""
    if not named_section_identifiers:
        return False
    return any(
        _match_named_parent_heading(line) in named_section_identifiers
        for line in content.splitlines()
    )


def _is_summary_table_chunk(doc: str) -> bool:
    """Return True for dense index/summary-table chunks listing multiple control IDs."""
    id_rows = sum(1 for line in doc.splitlines() if _TABLE_ID_ROW.match(line))
    if id_rows >= 4:
        return True
    return bool(_TABLE_HEADER_LINE.search(doc)) and id_rows >= 2


def _has_identifier_heading(
    doc: str,
    query_identifiers: set[str],
    query_stems: set[str],
) -> bool:
    """Return True if doc contains a normative heading matching a query identifier."""
    if not query_identifiers or _is_summary_table_chunk(doc):
        return False

    query_sub_tokens = {
        match.group(1).casefold()
        for ident in query_identifiers
        for match in _PAREN_TOKEN.finditer(ident)
    }

    for line in doc.splitlines():
        match = _HEADING_ID_LINE.match(line)
        if match:
            heading_id = match.group(1).casefold()
            if heading_id in query_identifiers:
                if not query_stems:
                    return True
                heading_stems = _retrieval_stems(match.group(2))
                if heading_stems & query_stems:
                    return True
            continue

        if query_sub_tokens:
            sub_match = _SUBSECTION_HEADING_LINE.match(line)
            if not sub_match:
                continue
            if sub_match.group(1).casefold() not in query_sub_tokens:
                continue
            if not query_stems:
                return True
            heading_stems = _retrieval_stems(sub_match.group(2))
            overlap = heading_stems & query_stems
            required = 1 if len(heading_stems) <= 1 else 2
            if len(overlap) >= required:
                return True

    return False


def _has_section_end_after_list(
    text: str,
    *,
    include_commentary: bool = False,
) -> bool:
    """Return True when a section terminator appears after list content."""
    saw_list = False
    for line in text.splitlines():
        if _LIST_MARKER_LINE.match(line):
            saw_list = True
        elif saw_list and _SECTION_END_LINE.match(line):
            if include_commentary and _COMMENTARY_LINE.match(line):
                continue
            return True
    return False


def _contains_different_heading(text: str, anchor_identifiers: set[str]) -> bool:
    """Return True when text contains a control or enhancement heading outside anchor IDs."""
    anchor_sub_tokens = {
        match.group(1).casefold()
        for ident in anchor_identifiers
        for match in _PAREN_TOKEN.finditer(ident)
    }
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _HEADING_ID_LINE.match(stripped)
        if match:
            found_id = match.group(1).casefold()
            if not anchor_identifiers or found_id not in anchor_identifiers:
                return True
            continue
        sub_match = _SUBSECTION_HEADING_LINE.match(stripped)
        if sub_match:
            sub_token = sub_match.group(1).casefold()
            if not anchor_sub_tokens or sub_token not in anchor_sub_tokens:
                return True
    return False


def _starts_new_section(
    text: str,
    anchor_identifiers: set[str],
    *,
    include_commentary: bool = False,
) -> bool:
    """Return True if text begins with a different titled section or terminator."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return True
    first = lines[0]
    if _SECTION_END_LINE.match(first):
        if not (include_commentary and _COMMENTARY_LINE.match(first)):
            return True
    match = _HEADING_ID_LINE.match(first)
    if match:
        found_id = match.group(1).casefold()
        if anchor_identifiers and found_id not in anchor_identifiers:
            return True
    if include_commentary:
        sub_match = _SUBSECTION_HEADING_LINE.match(first)
        if sub_match:
            anchor_sub_tokens = {
                m.group(1).casefold()
                for ident in anchor_identifiers
                for m in _PAREN_TOKEN.finditer(ident)
            }
            if not anchor_sub_tokens or sub_match.group(1).casefold() not in anchor_sub_tokens:
                return True
    return False


def _looks_like_continuation(
    prev_text: str,
    next_text: str,
    anchor_identifiers: set[str],
    *,
    repeated_lines: frozenset[str] = frozenset(),
    include_commentary: bool = False,
) -> bool:
    """Heuristic check for whether next_text continues a list/section from prev_text."""
    clean_prev = _strip_running_headers(prev_text, repeated_lines)
    clean_next = _strip_running_headers(next_text, repeated_lines)
    if not clean_prev or not clean_next:
        return False
    if _has_section_end_after_list(clean_prev, include_commentary=include_commentary):
        return False
    if _starts_new_section(
        clean_next,
        anchor_identifiers,
        include_commentary=include_commentary,
    ):
        return False

    if include_commentary:
        next_lines = [line.strip() for line in clean_next.splitlines() if line.strip()]
        if next_lines and _COMMENTARY_LINE.match(next_lines[0]):
            return True

    next_has_list = any(_LIST_MARKER_LINE.match(line) for line in clean_next.splitlines())
    if next_has_list:
        return True

    stripped_prev = clean_prev.rstrip()
    if stripped_prev and stripped_prev[-1] in ";,:":
        return True

    if _ends_with_incomplete_word(clean_prev):
        return True

    stripped_next = clean_next.lstrip()
    if stripped_next and stripped_next[0].islower():
        return True

    return False


def _validate_stored_vector(
    vector: object,
    expected_dimension: int,
) -> np.ndarray | None:
    """Validate one stored embedding vector, rejecting booleans and malformed values."""
    if vector is None or isinstance(vector, (str, bytes, dict)):
        return None

    if isinstance(vector, np.ndarray):
        if vector.ndim != 1 or vector.dtype == np.bool_ or len(vector) != expected_dimension:
            return None
        if not np.issubdtype(vector.dtype, np.number):
            return None
        arr = vector.astype(np.float32, copy=False)
        return arr if np.isfinite(arr).all() else None

    if not isinstance(vector, (list, tuple)) or len(vector) != expected_dimension:
        return None

    for value in vector:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            return None

    return np.asarray(vector, dtype=np.float32)


def _sanitize_metadata(metadata: dict) -> dict:
    safe_metadata = dict(metadata)
    page_number = safe_metadata.get("page_number")
    if "page_number" in safe_metadata and (
        isinstance(page_number, bool)
        or not isinstance(page_number, int)
        or page_number < 1
    ):
        safe_metadata.pop("page_number")

    source = safe_metadata.get("source")
    if "source" in safe_metadata and (
        not isinstance(source, str) or not source.strip()
    ):
        safe_metadata.pop("source")

    return safe_metadata


_GENERIC_FILENAME_TERMS = frozenset({
    "document", "documents", "file", "files", "uploaded", "upload",
    "pdf", "txt", "md", "markdown", "doc", "docx", "copy", "final",
    "draft", "version", "new", "latest", "data", "info", "information",
})


def _normalize_source_filename(source: object) -> str:
    """Return a sanitized, human-readable filename without extension or path."""
    if not isinstance(source, str):
        return ""
    basename = Path(source.replace("\\", "/")).name
    stem = Path(basename).stem if basename else ""
    cleaned = re.sub(r"[_.-]+", " ", stem)
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", cleaned)
    normalized = " ".join(cleaned.split())
    return normalized[:120].strip()


def _format_reranker_passage(content: str, metadata: dict) -> str:
    """Prepend sanitized source filename and strip running edge headers for reranking only."""
    cleaned = _strip_running_headers(content) or content
    label = _normalize_source_filename(metadata.get("source"))
    if not label:
        return cleaned
    return f"Document: {label}\n{cleaned}"


def _filename_stems(source: object) -> set[str]:
    label = _normalize_source_filename(source)
    if not label:
        return set()
    return set(
        content_stems(label, extra_stopwords=_GENERIC_FILENAME_TERMS | INSTRUCTION_STOPWORDS)
    )


def _select_hybrid_indices(
    query: str,
    documents: list[str],
    similarities: np.ndarray,
    *,
    dense_limit: int,
    lexical_limit: int,
    sources: list[str | None] | None = None,
) -> list[int]:
    """Combine dense cosine ranking with IDF-weighted lexical, heading, and filename recall."""
    dense_order = np.argsort(-similarities)
    dense_top = [int(index) for index in dense_order[:dense_limit]]

    query_stems = _retrieval_stems(query)
    query_identifiers = extract_identifiers(query)
    if (not query_stems and not query_identifiers) or lexical_limit <= 0:
        return dense_top

    doc_stems = [_retrieval_stems(doc) for doc in documents]
    doc_freq: Counter[str] = Counter()
    for stems in doc_stems:
        for stem in query_stems & stems:
            doc_freq[stem] += 1

    id_freq: Counter[str] = Counter()
    if query_identifiers:
        for doc in documents:
            for ident in query_identifiers:
                if _contains_standalone_identifier(doc, ident):
                    id_freq[ident] += 1

    # Compute IDF across distinct authorized source filenames so rare
    # document-type terms (e.g. "resume", "runbook") boost candidate recall
    # without letting generic words override content relevance.
    source_stems_per_chunk: list[set[str]] = (
        [_filename_stems(src) for src in sources]
        if sources is not None and len(sources) == len(documents)
        else [set() for _ in documents]
    )
    distinct_sources: dict[str, set[str]] = {}
    if sources is not None and len(sources) == len(documents):
        for src, f_stems in zip(sources, source_stems_per_chunk, strict=True):
            label = _normalize_source_filename(src).casefold()
            if label and label not in distinct_sources:
                distinct_sources[label] = f_stems

    source_term_freq: Counter[str] = Counter()
    for f_stems in distinct_sources.values():
        for stem in query_stems & f_stems:
            source_term_freq[stem] += 1
    total_sources = len(distinct_sources)

    total_docs = len(documents)
    lexical_scored: list[tuple[float, float, int]] = []
    for index, (doc, stems, f_stems) in enumerate(
        zip(documents, doc_stems, source_stems_per_chunk, strict=True)
    ):
        overlap = query_stems & stems
        score = sum(
            math.log((total_docs + 1.0) / (doc_freq[stem] + 1.0)) + 1.0
            for stem in overlap
        )
        if query_identifiers:
            for ident in query_identifiers:
                if _contains_standalone_identifier(doc, ident):
                    score += math.log((total_docs + 1.0) / (id_freq[ident] + 1.0)) + 2.0
            if _has_identifier_heading(doc, query_identifiers, query_stems):
                score += 6.0
        filename_overlap = (query_stems & f_stems) - _GENERIC_FILENAME_TERMS
        if filename_overlap and total_sources > 0:
            filename_bonus = sum(
                0.5 * (math.log((total_sources + 1.0) / (source_term_freq[stem] + 1.0)) + 1.0)
                for stem in filename_overlap
                if source_term_freq[stem] > 0
            )
            score += min(2.0, filename_bonus)
        if score <= 0.0:
            continue
        lexical_scored.append((score, float(similarities[index]), index))

    lexical_scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    lexical_top = [item[2] for item in lexical_scored[:lexical_limit]]

    guaranteed_per_id: list[int] = []
    if len(query_identifiers) >= 2:
        # Ensure popular references for one identifier cannot crowd out the
        # normative heading of another identifier in multi-identifier queries.
        for ident in sorted(query_identifiers)[:8]:
            single_id = {ident}
            best_heading: tuple[float, int] | None = None
            best_mention: tuple[float, int] | None = None
            for index, doc in enumerate(documents):
                if not _contains_standalone_identifier(doc, ident):
                    continue
                sim_val = float(similarities[index])
                if _has_identifier_heading(doc, single_id, query_stems):
                    rank_key = (sim_val, -index)
                    if best_heading is None or rank_key > best_heading:
                        best_heading = rank_key
                elif not _is_summary_table_chunk(doc):
                    rank_key = (sim_val, -index)
                    if best_mention is None or rank_key > best_mention:
                        best_mention = rank_key
            chosen = best_heading if best_heading is not None else best_mention
            if chosen is not None:
                guaranteed_per_id.append(-chosen[1] if chosen[1] < 0 else 0)

    return list(dict.fromkeys([*dense_top, *guaranteed_per_id, *lexical_top]))


class IngestionCancelledError(VectorStoreError):
    """Raised when an ingestion operation is cancelled."""


@dataclass(frozen=True)
class RetrievedChunk:
    """An authorized chunk with the score used by the active retrieval ranker."""

    content: str
    metadata: dict
    distance: float
    relevance_score: float
    cosine_similarity: float | None = None
    score_type: str = "cosine"


@dataclass(frozen=True)
class SectionInventoryResult:
    """Bounded section-inventory result with explicit completion metadata."""

    chunks: list[RetrievedChunk]
    complete: bool
    truncated: bool
    truncation_reason: str | None = None
    scanned_chunks: int = 0
    stop_boundary_found: bool = False


class ChromaVectorStore:
    """Persistent vector storage with fail-closed document authorization."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        settings: Settings | None = None,
        reranker: LocalONNXReranker | None = None,
        client=None,
    ) -> None:
        self.settings = settings or get_settings()
        self.reranker = reranker
        self.embedding_provider = embedding_provider

        if not callable(getattr(embedding_provider, "embed_documents", None)):
            raise VectorStoreError("Invalid document embedding provider.")

        if not callable(getattr(embedding_provider, "embed_query", None)):
            raise VectorStoreError("Invalid query embedding provider.")

        try:
            directory = Path(self.settings.chroma_persist_directory)
            directory.mkdir(parents=True, exist_ok=True)

            self.client = client or chromadb.PersistentClient(
                path=str(directory),
                settings=ChromaSettings(anonymized_telemetry=False),
            )

            self.collection = self.client.get_or_create_collection(
                name=self.settings.chroma_collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        except Exception as exc:
            raise VectorStoreError("Unable to initialize ChromaDB.") from exc

    def count(self) -> int:
        """Return the number of stored chunks."""
        try:
            return self.collection.count()
        except Exception as exc:
            raise VectorStoreError("Unable to count stored chunks.") from exc

    def _validate_metadata(self, metadata: object) -> dict:
        """Validate metadata before it enters the vector database."""

        if not isinstance(metadata, dict):
            raise VectorStoreError("Invalid chunk metadata.")

        required = (
            "chunk_id",
            "document_id",
            "classification",
            "owner_id",
            "allowed_roles",
            "access_policy_configured",
        )

        if any(key not in metadata for key in required):
            raise VectorStoreError("Required security metadata is missing.")

        if metadata["access_policy_configured"] is not True:
            raise VectorStoreError("Document access policy is not configured.")

        if not isinstance(metadata["chunk_id"], str) or not metadata["chunk_id"].strip():
            raise VectorStoreError("Invalid chunk identifier.")

        if not isinstance(metadata["document_id"], str) or not metadata["document_id"].strip():
            raise VectorStoreError("Invalid document identifier.")

        if "page_number" in metadata and (
            isinstance(metadata["page_number"], bool)
            or not isinstance(metadata["page_number"], int)
            or metadata["page_number"] < 1
        ):
            raise VectorStoreError("Invalid page number.")

        if metadata["classification"] not in {"public", "internal", "confidential", "restricted"}:
            raise VectorStoreError("Invalid document classification.")

        if not isinstance(metadata["owner_id"], str):
            raise VectorStoreError("Invalid document owner.")

        if not isinstance(metadata["allowed_roles"], str):
            raise VectorStoreError("Invalid document access roles.")

        decision = authorize_document(
            metadata,
            UserPrincipal(user_id="__policy_validation__"),
        )

        # Authorization may deny this synthetic principal. Here we only
        # reject malformed policy metadata; actual access is checked at query.
        if decision.reason in {
            "invalid_document_metadata",
            "invalid_document_policy",
            "invalid_classification",
        }:
            raise VectorStoreError("Invalid document security policy.")

        clean = dict(metadata)

        for key, value in clean.items():
            if not isinstance(key, str) or not key:
                raise VectorStoreError("Invalid metadata key.")

            if value is None or not isinstance(value, (str, int, float, bool)):
                raise VectorStoreError("Metadata must contain scalar values.")

            if isinstance(value, float) and not math.isfinite(value):
                raise VectorStoreError("Metadata contains a non-finite number.")

        return clean

    def _validate_vectors(
        self,
        vectors: object,
        expected_count: int,
    ) -> list[list[float]]:
        if not isinstance(vectors, list) or len(vectors) != expected_count:
            raise VectorStoreError("Embedding count mismatch.")

        output = []

        for vector in vectors:
            if not isinstance(vector, (list, tuple)):
                raise VectorStoreError("Invalid embedding vector.")

            if len(vector) != self.settings.embedding_dimension:
                raise VectorStoreError("Embedding dimension mismatch.")

            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in vector
            ):
                raise VectorStoreError("Embedding contains invalid numeric values.")

            output.append([float(value) for value in vector])

        return output

    def add_chunks(
        self,
        chunks: Iterable[DocumentChunk],
        *,
        cancellation_event: Event | None = None,
        progress_callback: Callable[[int], None] | None = None,
    ) -> int:
        """Persist an iterable in bounded batches with ingestion rollback."""

        if chunks is None:
            raise VectorStoreError("Chunks must be supplied.")

        batch_size = self.settings.ingestion_batch_size
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise VectorStoreError("Invalid ingestion batch size.")

        inserted_ids = []
        seen_ids = set()
        processed_count = 0
        batch = []
        metrics = {
            "batch_count": 0,
            "existing_lookup_seconds": 0.0,
            "embedding_seconds": 0.0,
            "vector_validation_seconds": 0.0,
            "chroma_write_seconds": 0.0,
        }
        ingestion_started = perf_counter()

        def persist_batch(items: list[DocumentChunk]) -> int:
            metrics["batch_count"] += 1
            ids = []
            documents = []
            metadatas = []

            for chunk in items:
                if not isinstance(chunk, DocumentChunk):
                    raise VectorStoreError("Invalid document chunk.")

                if not isinstance(chunk.content, str) or not chunk.content.strip():
                    raise VectorStoreError("Chunk content must not be empty.")

                metadata = self._validate_metadata(chunk.metadata)
                chunk_id = metadata["chunk_id"]

                if chunk_id in seen_ids:
                    raise VectorStoreError("Duplicate chunk IDs in ingestion.")

                seen_ids.add(chunk_id)
                ids.append(chunk_id)
                documents.append(chunk.content)
                metadatas.append(metadata)

            lookup_started = perf_counter()
            existing = self.collection.get(
                ids=ids,
                include=["documents", "metadatas"],
            )
            metrics["existing_lookup_seconds"] += perf_counter() - lookup_started

            existing_records = {
                chunk_id: (content, metadata)
                for chunk_id, content, metadata in zip(
                    existing["ids"],
                    existing["documents"],
                    existing["metadatas"],
                    strict=True,
                )
            }

            new_ids = []
            new_documents = []
            new_metadatas = []

            for chunk_id, content, metadata in zip(ids, documents, metadatas, strict=True):
                if chunk_id in existing_records:
                    old_content, old_metadata = existing_records[chunk_id]
                    if old_content != content or old_metadata != metadata:
                        raise VectorStoreError(
                            "Chunk ID already exists with conflicting content or metadata."
                        )
                    continue

                new_ids.append(chunk_id)
                new_documents.append(content)
                new_metadatas.append(metadata)

            if new_ids:
                embedding_started = perf_counter()
                raw_vectors = self.embedding_provider.embed_documents(new_documents)
                metrics["embedding_seconds"] += perf_counter() - embedding_started

                validation_started = perf_counter()
                vectors = self._validate_vectors(raw_vectors, len(new_documents))
                metrics["vector_validation_seconds"] += (
                    perf_counter() - validation_started
                )

                # Track IDs before writing because Chroma may partially
                # persist a batch and then raise.
                inserted_ids.extend(new_ids)

                write_started = perf_counter()
                self.collection.add(
                    ids=new_ids,
                    embeddings=vectors,
                    documents=new_documents,
                    metadatas=new_metadatas,
                )
                metrics["chroma_write_seconds"] += perf_counter() - write_started

            if progress_callback is not None:
                try:
                    progress_callback(processed_count + len(items))
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Ingestion progress callback failed."
                    )

            logging.getLogger(__name__).info(
                "ChromaDB ingestion batch completed",
                extra={
                    "event": "chroma_ingestion_batch_completed",
                    "batch_number": metrics["batch_count"],
                    "batch_chunks": len(items),
                    "chunks_processed": processed_count + len(items),
                },
            )

            return len(ids)

        try:
            for chunk in chunks:
                if cancellation_event is not None and cancellation_event.is_set():
                    raise IngestionCancelledError("Document ingestion was cancelled.")

                batch.append(chunk)

                if len(batch) >= batch_size:
                    if cancellation_event is not None and cancellation_event.is_set():
                        raise IngestionCancelledError("Document ingestion was cancelled.")

                    processed_count += persist_batch(batch)
                    batch = []

            if cancellation_event is not None and cancellation_event.is_set():
                raise IngestionCancelledError("Document ingestion was cancelled.")

            if batch:
                processed_count += persist_batch(batch)

            if cancellation_event is not None and cancellation_event.is_set():
                raise IngestionCancelledError("Document ingestion was cancelled.")

            if processed_count == 0:
                return 0

            logger = logging.getLogger(__name__)
            logger.info(
                "ChromaDB ingestion performance",
                extra={
                    "event": "chroma_ingestion_performance",
                    "batch_count": metrics["batch_count"],
                    "chunks_processed": processed_count,
                    "existing_lookup_seconds": round(
                        metrics["existing_lookup_seconds"], 4
                    ),
                    "embedding_seconds": round(metrics["embedding_seconds"], 4),
                    "vector_validation_seconds": round(
                        metrics["vector_validation_seconds"], 4
                    ),
                    "chroma_write_seconds": round(
                        metrics["chroma_write_seconds"], 4
                    ),
                    "total_seconds": round(
                        perf_counter() - ingestion_started, 4
                    ),
                },
            )

            return processed_count

        except (VectorStoreError, EmbeddingError):
            if inserted_ids:
                try:
                    self.collection.delete(ids=inserted_ids)
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Failed to roll back partially ingested chunks."
                    )
            raise
        except Exception as exc:
            if inserted_ids:
                try:
                    self.collection.delete(ids=inserted_ids)
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Failed to roll back partially ingested chunks."
                    )
            raise VectorStoreError("Unable to persist document chunks.") from exc

    def validate_document_access(
        self,
        document_id: str,
        principal: UserPrincipal,
    ) -> None:
        """Fail closed unless the principal is authorized for every chunk of document_id."""
        if not isinstance(document_id, str) or not document_id.strip():
            raise DocumentNotFoundError("A valid document identifier is required.")

        if not isinstance(principal, UserPrincipal) or not principal.is_authenticated:
            raise DocumentAccessDeniedError("An authenticated principal is required.")

        if not callable(getattr(self.collection, "get", None)):
            raise VectorStoreError("Document scope validation is unavailable.")

        records = self.collection.get(
            where={"document_id": {"$eq": document_id.strip()}},
            include=["metadatas"],
        )
        ids = records.get("ids") or []
        metadatas = records.get("metadatas") or []

        if not ids:
            raise DocumentNotFoundError("Selected document was not found.")

        if len(ids) != len(metadatas):
            raise DocumentAccessDeniedError("Document authorization metadata is incomplete.")

        for record_id, metadata in zip(ids, metadatas, strict=True):
            if (
                not isinstance(record_id, str)
                or not isinstance(metadata, dict)
                or metadata.get("document_id") != document_id.strip()
                or metadata.get("chunk_id") != record_id
            ):
                raise DocumentAccessDeniedError("Document authorization metadata is invalid.")

            if not authorize_document(metadata, principal).allowed:
                raise DocumentAccessDeniedError(
                    "You are not authorized to access the selected document."
                )

    def get_authorized_document_chunks(
        self,
        document_id: str,
        principal: UserPrincipal,
        *,
        max_chunks: int = 10,
    ) -> list[RetrievedChunk]:
        """Return all authorized chunks for a compact, explicitly selected document."""
        if not isinstance(document_id, str) or not document_id.strip():
            raise DocumentNotFoundError("A valid document identifier is required.")

        target_id = document_id.strip()
        self.validate_document_access(target_id, principal)

        records = self.collection.get(
            where={"document_id": {"$eq": target_id}},
            include=["documents", "metadatas"],
        )
        ids = records.get("ids") or []
        docs = records.get("documents") or []
        metas = records.get("metadatas") or []

        if not ids or not (len(ids) == len(docs) == len(metas)):
            return []
        if len(ids) > max_chunks:
            return []

        chunks: list[RetrievedChunk] = []
        for record_id, content, metadata in zip(ids, docs, metas, strict=True):
            if (
                not isinstance(record_id, str)
                or not isinstance(content, str)
                or not isinstance(metadata, dict)
                or metadata.get("document_id") != target_id
                or metadata.get("chunk_id") != record_id
            ):
                raise DocumentAccessDeniedError("Document authorization metadata is invalid.")
            if not authorize_document(metadata, principal).allowed:
                raise DocumentAccessDeniedError(
                    "You are not authorized to access the selected document."
                )
            chunks.append(
                RetrievedChunk(
                    content=content,
                    metadata=_sanitize_metadata(metadata),
                    distance=1.0,
                    relevance_score=0.0,
                    cosine_similarity=None,
                    score_type="document_scope",
                )
            )

        def _sort_key(chunk: RetrievedChunk) -> tuple[int, int]:
            page = chunk.metadata.get("page_number")
            idx = chunk.metadata.get("chunk_index")
            return (
                page if isinstance(page, int) and not isinstance(page, bool) else 0,
                idx if isinstance(idx, int) and not isinstance(idx, bool) else 0,
            )

        chunks.sort(key=_sort_key)
        return chunks

    def search(
        self,
        query: str,
        principal: UserPrincipal,
        top_k: int | None = None,
        *,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return only authorized, sufficiently relevant chunks."""

        if not isinstance(query, str) or not query.strip():
            raise VectorStoreError("Search query must not be empty.")

        if not isinstance(principal, UserPrincipal):
            return []

        limit = top_k if top_k is not None else self.settings.retrieval_top_k

        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise VectorStoreError("top_k must be a positive integer.")

        if not principal.is_authenticated:
            return []

        scoped_doc_id = None
        if document_id is not None:
            if not isinstance(document_id, str) or not document_id.strip():
                raise DocumentNotFoundError("A valid document identifier is required.")
            scoped_doc_id = document_id.strip()
            self.validate_document_access(scoped_doc_id, principal)

        try:
            total = self.collection.count()

            if total == 0:
                logging.getLogger(__name__).info("RAG retrieval diagnostics: collection_count=0")
                return []

            query_vector = self._validate_vectors(
                [self.embedding_provider.embed_query(query.strip())],
                1,
            )[0]

            # Chroma prefilters candidates by the authenticated principal.
            # Application-side authorization below remains mandatory.
            permitted_conditions = [
                {"owner_id": {"$eq": principal.user_id}},
                {"classification": {"$eq": "public"}},
            ]
            permitted_conditions.extend(
                {
                    (
                        "allowed_role_"
                        + hashlib.sha256(role.strip().lower().encode("utf-8")).hexdigest()[:24]
                    ): {"$eq": True}
                }
                for role in principal.roles
                if isinstance(role, str) and role.strip()
            )

            where_conditions: list[dict] = [
                {"access_policy_configured": {"$eq": True}},
                {"$or": permitted_conditions},
            ]
            if scoped_doc_id is not None:
                where_conditions.append({"document_id": {"$eq": scoped_doc_id}})

            where_filter = {"$and": where_conditions}

            exact_pool_max = 5000
            use_exact_hybrid = (
                50 < total <= exact_pool_max
                and callable(getattr(self.collection, "get", None))
            )

            record_ids: list = []
            documents: list = []
            metadatas: list = []
            distances: list = []
            invalid_candidate_count = 0
            authorization_denied_count = 0
            authorized_count = 0
            below_threshold_count = 0
            best_authorized_score = None
            candidate_count = 0
            active_retrieval_mode = "chroma_query"

            authorized = []
            active_score_domain = "cosine"
            active_score_threshold = self.settings.relevance_threshold
            if self.reranker is not None:
                active_score_domain = "reranker_logit"
                active_score_threshold = self.settings.local_reranker_score_threshold

            if use_exact_hybrid:
                raw = self.collection.get(
                    where=where_filter,
                    include=["documents", "metadatas", "embeddings"],
                )
                raw_ids = raw.get("ids") or []
                raw_docs = raw.get("documents") or []
                raw_metas = raw.get("metadatas") or []
                raw_embeddings = raw.get("embeddings")

                embeddings_usable = False
                if raw_embeddings is not None:
                    try:
                        embeddings_usable = (
                            len(raw_ids)
                            == len(raw_docs)
                            == len(raw_metas)
                            == len(raw_embeddings)
                        )
                    except TypeError:
                        embeddings_usable = False

                if embeddings_usable:
                    active_retrieval_mode = "exact_hybrid"
                    candidate_count = len(raw_ids)
                    query_vec = np.asarray(query_vector, dtype=np.float32)
                    query_norm = float(np.linalg.norm(query_vec))

                    valid_ids: list = []
                    valid_docs: list = []
                    valid_metas: list = []
                    valid_vecs: list = []

                    for record_id, content, metadata, vector in zip(
                        raw_ids,
                        raw_docs,
                        raw_metas,
                        raw_embeddings,
                        strict=True,
                    ):
                        if (
                            not isinstance(record_id, str)
                            or not record_id.strip()
                            or not isinstance(content, str)
                            or not isinstance(metadata, dict)
                        ):
                            invalid_candidate_count += 1
                            continue

                        document_id = metadata.get("document_id")
                        chunk_id = metadata.get("chunk_id")
                        if (
                            not isinstance(document_id, str)
                            or not document_id.strip()
                            or not isinstance(chunk_id, str)
                            or not chunk_id.strip()
                            or chunk_id != record_id
                            or (scoped_doc_id is not None and document_id != scoped_doc_id)
                        ):
                            invalid_candidate_count += 1
                            continue

                        decision: AuthorizationDecision = authorize_document(
                            metadata,
                            principal,
                        )
                        if not decision.allowed:
                            authorization_denied_count += 1
                            continue

                        vec_arr = _validate_stored_vector(
                            vector,
                            self.settings.embedding_dimension,
                        )
                        if vec_arr is None:
                            invalid_candidate_count += 1
                            continue

                        valid_ids.append(record_id)
                        valid_docs.append(content)
                        valid_metas.append(metadata)
                        valid_vecs.append(vec_arr)

                    authorized_count = len(valid_ids)

                    if valid_ids and query_norm > 0.0:
                        matrix = np.vstack(valid_vecs)
                        norms = np.linalg.norm(matrix, axis=1)
                        denom = np.maximum(norms * query_norm, 1e-12)
                        similarities = np.clip((matrix @ query_vec) / denom, -1.0, 1.0)
                        best_authorized_score = max(
                            0.0, min(1.0, float(np.max(similarities)))
                        )
                        dense_limit = min(len(valid_ids), max(30, limit * 6))
                        lexical_limit = (
                            min(len(valid_ids), max(20, limit * 4))
                            if self.reranker is not None
                            else 0
                        )
                        selected_indices = _select_hybrid_indices(
                            query.strip(),
                            valid_docs,
                            similarities,
                            dense_limit=dense_limit,
                            lexical_limit=lexical_limit,
                            sources=[meta.get("source") for meta in valid_metas],
                        )
                        for idx in selected_indices:
                            sim = float(similarities[idx])
                            score = max(0.0, min(1.0, sim))
                            if self.reranker is None and score < self.settings.relevance_threshold:
                                continue
                            authorized.append(
                                RetrievedChunk(
                                    content=valid_docs[idx],
                                    metadata=_sanitize_metadata(valid_metas[idx]),
                                    distance=float(1.0 - sim),
                                    relevance_score=score,
                                    cosine_similarity=score,
                                    score_type="cosine",
                                )
                            )
                        if self.reranker is None:
                            below_threshold_count = authorized_count - len(authorized)
                    elif valid_ids:
                        below_threshold_count = authorized_count
                else:
                    use_exact_hybrid = False

            if not use_exact_hybrid:
                # Bound memory and query work independently of collection size.
                candidate_limit = min(total, max(200, limit * 10))

                result = self.collection.query(
                    query_embeddings=[query_vector],
                    n_results=candidate_limit,
                    where=where_filter,
                    include=["documents", "metadatas", "distances"],
                )

                documents = result["documents"][0]
                metadatas = result["metadatas"][0]
                distances = result["distances"][0]
                record_ids = result["ids"][0]
                candidate_count = len(documents)

                for record_id, content, metadata, distance in zip(
                    record_ids,
                    documents,
                    metadatas,
                    distances,
                    strict=True,
                ):
                    if (
                        not isinstance(record_id, str)
                        or not record_id.strip()
                        or not isinstance(content, str)
                        or not isinstance(metadata, dict)
                    ):
                        invalid_candidate_count += 1
                        continue

                    document_id = metadata.get("document_id")
                    chunk_id = metadata.get("chunk_id")
                    if (
                        not isinstance(document_id, str)
                        or not document_id.strip()
                        or not isinstance(chunk_id, str)
                        or not chunk_id.strip()
                        or chunk_id != record_id
                        or (scoped_doc_id is not None and document_id != scoped_doc_id)
                    ):
                        invalid_candidate_count += 1
                        continue

                    if (
                        isinstance(distance, bool)
                        or not isinstance(distance, (int, float))
                        or not math.isfinite(distance)
                    ):
                        invalid_candidate_count += 1
                        continue

                    decision = authorize_document(metadata, principal)

                    if not decision.allowed:
                        authorization_denied_count += 1
                        continue

                    authorized_count += 1
                    score = max(0.0, min(1.0, 1.0 - float(distance)))
                    if best_authorized_score is None or score > best_authorized_score:
                        best_authorized_score = score

                    if self.reranker is None and score < self.settings.relevance_threshold:
                        below_threshold_count += 1
                        continue

                    authorized.append(
                        RetrievedChunk(
                            content=content,
                            metadata=_sanitize_metadata(metadata),
                            distance=float(distance),
                            relevance_score=score,
                            cosine_similarity=score,
                            score_type="cosine",
                        )
                    )

            if self.reranker is not None and authorized:
                try:
                    reranker_passages = [
                        _format_reranker_passage(chunk.content, chunk.metadata)
                        for chunk in authorized
                    ]
                    reranker_scores = self.reranker.score(
                        query.strip(),
                        reranker_passages,
                    )

                    if (
                        not isinstance(reranker_scores, list)
                        or len(reranker_scores) != len(authorized)
                    ):
                        raise RerankerError("Reranker returned an invalid score count.")

                    raw_scores = []
                    ranked = []
                    query_identifiers = extract_identifiers(query.strip())
                    query_stems = _retrieval_stems(query.strip())
                    for chunk, reranker_score in zip(
                        authorized,
                        reranker_scores,
                        strict=True,
                    ):
                        if (
                            isinstance(reranker_score, bool)
                            or not isinstance(reranker_score, (int, float))
                            or not math.isfinite(reranker_score)
                        ):
                            raise RerankerError("Reranker returned an invalid score.")

                        score = float(reranker_score)
                        raw_scores.append(score)
                        if score >= self.settings.local_reranker_score_threshold:
                            if query_identifiers:
                                if _has_identifier_heading(
                                    chunk.content,
                                    query_identifiers,
                                    query_stems,
                                ):
                                    heading_priority = 2
                                elif _is_summary_table_chunk(chunk.content):
                                    heading_priority = 0
                                else:
                                    heading_priority = 1
                            else:
                                heading_priority = 0
                            cosine_sim = max(0.0, min(1.0, 1.0 - chunk.distance))
                            ranked.append(
                                (
                                    heading_priority,
                                    score,
                                    replace(
                                        chunk,
                                        relevance_score=score,
                                        cosine_similarity=cosine_sim,
                                        score_type="reranker_logit",
                                    ),
                                )
                            )

                    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
                    below_threshold_count = authorized_count - len(ranked)
                    authorized = [chunk for _, _, chunk in ranked]

                    logging.getLogger(__name__).info(
                        "RAG reranker diagnostics: authorized=%d accepted=%d "
                        "raw_min=%.4f raw_max=%.4f raw_negative=%d "
                        "accepted_best=%s threshold=%.4f heading_matches=%d",
                        authorized_count,
                        len(authorized),
                        min(raw_scores),
                        max(raw_scores),
                        sum(score < 0 for score in raw_scores),
                        f"{ranked[0][1]:.4f}" if ranked else "none",
                        self.settings.local_reranker_score_threshold,
                        sum(item[0] == 2 for item in ranked),
                    )
                except RerankerError as exc:
                    logging.getLogger(__name__).warning(
                        "Local reranker failed; using cosine retrieval fallback "
                        "| error_type=%s",
                        type(exc).__name__,
                    )
                    cosine_fallback = []
                    for chunk in authorized:
                        score = max(0.0, min(1.0, 1.0 - chunk.distance))
                        if score >= self.settings.relevance_threshold:
                            cosine_fallback.append(
                                replace(
                                    chunk,
                                    relevance_score=score,
                                    cosine_similarity=score,
                                    score_type="cosine",
                                )
                            )
                    cosine_fallback.sort(
                        key=lambda chunk: chunk.relevance_score,
                        reverse=True,
                    )
                    authorized = cosine_fallback
                    below_threshold_count = authorized_count - len(authorized)
                    active_score_domain = "cosine"
                    active_score_threshold = self.settings.relevance_threshold

            logging.getLogger(__name__).info(
                "RAG retrieval diagnostics: "
                "collection_count=%d candidates=%d invalid_candidates=%d "
                "authorization_denied=%d authorized=%d "
                "below_threshold=%d accepted=%d "
                "best_cosine_score=%s active_threshold=%.4f score_domain=%s mode=%s",
                total,
                candidate_count,
                invalid_candidate_count,
                authorization_denied_count,
                authorized_count,
                below_threshold_count,
                len(authorized),
                (f"{best_authorized_score:.4f}" if best_authorized_score is not None else "none"),
                active_score_threshold,
                active_score_domain,
                active_retrieval_mode,
            )

            return authorized[:limit]

        except (VectorStoreError, EmbeddingError):
            raise
        except Exception as exc:
            raise VectorStoreError("Unable to complete vector search.") from exc

    def expand_authorized_neighbors(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        principal: UserPrincipal,
        *,
        max_expansion: int = 6,
        max_total: int = 10,
    ) -> list[RetrievedChunk]:
        """Expand matching anchor chunk(s) with authorized contiguous continuation chunks."""
        if (
            not chunks
            or not isinstance(principal, UserPrincipal)
            or not principal.is_authenticated
            or not callable(getattr(self.collection, "get", None))
        ):
            return chunks

        permitted_conditions = [
            {"owner_id": {"$eq": principal.user_id}},
            {"classification": {"$eq": "public"}},
        ]
        permitted_conditions.extend(
            {
                (
                    "allowed_role_"
                    + hashlib.sha256(role.strip().lower().encode("utf-8")).hexdigest()[:24]
                ): {"$eq": True}
            }
            for role in principal.roles
            if isinstance(role, str) and role.strip()
        )

        anchor_identifiers = extract_identifiers(query)
        query_stems = _retrieval_stems(query)
        include_commentary = requests_section_commentary(query)

        def _fetch_anchor_neighbors(anchor: RetrievedChunk) -> tuple[
            str,
            int | None,
            int,
            bool,
            dict[tuple[int | None, int], tuple[str, dict]],
            frozenset[str],
        ] | None:
            anchor_meta = anchor.metadata
            doc_id = anchor_meta.get("document_id")
            anchor_index = anchor_meta.get("chunk_index")
            anchor_page = anchor_meta.get("page_number")

            if (
                not isinstance(doc_id, str)
                or not doc_id.strip()
                or isinstance(anchor_index, bool)
                or not isinstance(anchor_index, int)
                or anchor_index < 0
            ):
                return None

            conditions: list[dict] = [
                {"document_id": {"$eq": doc_id}},
                {"access_policy_configured": {"$eq": True}},
                {"$or": permitted_conditions},
            ]
            has_page = not isinstance(anchor_page, bool) and isinstance(anchor_page, int)
            if has_page:
                conditions.append(
                    {"page_number": {"$in": [anchor_page, anchor_page + 1, anchor_page + 2]}}
                )

            raw = self.collection.get(
                where={"$and": conditions},
                include=["documents", "metadatas"],
            )
            raw_ids = raw.get("ids") or []
            raw_docs = raw.get("documents") or []
            raw_metas = raw.get("metadatas") or []

            neighbors: dict[tuple[int | None, int], tuple[str, dict]] = {}
            for record_id, content, metadata in zip(raw_ids, raw_docs, raw_metas, strict=True):
                if (
                    not isinstance(record_id, str)
                    or not isinstance(content, str)
                    or not isinstance(metadata, dict)
                    or metadata.get("document_id") != doc_id
                    or metadata.get("chunk_id") != record_id
                ):
                    continue
                if not authorize_document(metadata, principal).allowed:
                    continue
                c_idx = metadata.get("chunk_index")
                c_page = metadata.get("page_number")
                if isinstance(c_idx, bool) or not isinstance(c_idx, int) or c_idx < 0:
                    continue
                page_key = (
                    c_page
                    if (not isinstance(c_page, bool) and isinstance(c_page, int) and c_page >= 1)
                    else None
                )
                neighbors[(page_key, c_idx)] = (content, _sanitize_metadata(metadata))

            repeated_lines = _detect_repeated_edge_lines(
                [(page_key, content) for (page_key, _idx), (content, _meta) in neighbors.items()]
            )
            return doc_id, anchor_page, anchor_index, has_page, neighbors, repeated_lines

        # Multi-identifier queries: expand one matched heading anchor per distinct
        # identifier in round-robin order without displacing any original chunk.
        if len(anchor_identifiers) >= 2 and len(chunks) < max_total and max_expansion > 0:
            selected_positions: list[int] = []
            matched_ids: set[str] = set()
            for pos, ch in enumerate(chunks):
                for ident in sorted(anchor_identifiers):
                    if ident in matched_ids:
                        continue
                    if _has_identifier_heading(ch.content, {ident}, query_stems):
                        if pos not in selected_positions:
                            selected_positions.append(pos)
                        matched_ids.add(ident)
                if len(selected_positions) >= 5:
                    break

            if len(selected_positions) >= 2:
                expansion_budget = max(0, max_total - len(chunks))
                seen_ids = {
                    ch.metadata.get("chunk_id")
                    for ch in chunks
                    if isinstance(ch.metadata.get("chunk_id"), str)
                }
                states = []
                for pos in selected_positions:
                    anchor = chunks[pos]
                    fetched = _fetch_anchor_neighbors(anchor)
                    if fetched is None:
                        continue
                    _doc_id, anchor_page, anchor_index, has_page, neighbors, repeated = fetched
                    states.append({
                        "pos": pos,
                        "curr_page": anchor_page if has_page else None,
                        "curr_index": anchor_index,
                        "curr_text": anchor.content,
                        "neighbors": neighbors,
                        "repeated": repeated,
                        "added": [],
                        "done": False,
                        "saw_commentary": False,
                    })

                total_added = 0
                for _round in range(max_expansion):
                    if total_added >= expansion_budget:
                        break
                    progressed = False
                    for st in states:
                        if total_added >= expansion_budget:
                            break
                        if st["done"]:
                            continue
                        if include_commentary and st["saw_commentary"]:
                            clean_curr = _strip_running_headers(st["curr_text"], st["repeated"])
                            if _contains_different_heading(clean_curr, anchor_identifiers):
                                st["done"] = True
                                continue
                        curr_page = st["curr_page"]
                        curr_index = st["curr_index"]
                        neighbors = st["neighbors"]
                        next_key = None
                        if (curr_page, curr_index + 1) in neighbors:
                            next_key = (curr_page, curr_index + 1)
                        elif curr_page is not None and (curr_page + 1, 0) in neighbors:
                            next_key = (curr_page + 1, 0)
                        if next_key is None:
                            st["done"] = True
                            continue
                        next_text, next_meta = neighbors[next_key]
                        next_id = next_meta.get("chunk_id")
                        if not _looks_like_continuation(
                            st["curr_text"],
                            next_text,
                            anchor_identifiers,
                            repeated_lines=st["repeated"],
                            include_commentary=include_commentary,
                        ):
                            st["done"] = True
                            continue
                        if include_commentary and any(
                            _COMMENTARY_LINE.match(line.strip())
                            for line in _strip_running_headers(
                                next_text, st["repeated"]
                            ).splitlines()
                            if line.strip()
                        ):
                            st["saw_commentary"] = True
                        st["curr_page"], st["curr_index"] = next_key
                        st["curr_text"] = next_text
                        if next_id in seen_ids:
                            progressed = True
                            continue
                        st["added"].append(
                            RetrievedChunk(
                                content=next_text,
                                metadata=next_meta,
                                distance=1.0,
                                relevance_score=0.0,
                                cosine_similarity=None,
                                score_type="context_continuation",
                            )
                        )
                        seen_ids.add(next_id)
                        total_added += 1
                        progressed = True
                    if not progressed:
                        break

                if total_added:
                    by_pos = {st["pos"]: st["added"] for st in states if st["added"]}
                    expanded: list[RetrievedChunk] = []
                    for pos, ch in enumerate(chunks):
                        expanded.append(ch)
                        expanded.extend(by_pos.get(pos, ()))
                    logging.getLogger(__name__).info(
                        "RAG multi-anchor continuation expansion: anchors=%d "
                        "added_neighbors=%d total_chunks=%d",
                        len(by_pos),
                        total_added,
                        len(expanded),
                    )
                    return expanded
                return chunks

        anchor = chunks[0]
        fetched = _fetch_anchor_neighbors(anchor)
        if fetched is None:
            return chunks
        _doc_id, anchor_page, anchor_index, has_page, neighbors, repeated_lines = fetched
        existing_by_id = {
            ch.metadata.get("chunk_id"): ch
            for ch in chunks
            if isinstance(ch.metadata.get("chunk_id"), str)
        }
        contiguous: list[RetrievedChunk] = [anchor]
        seen_ids = {anchor.metadata.get("chunk_id")}
        curr_page = anchor_page if has_page else None
        curr_index = anchor_index
        curr_text = anchor.content
        added_count = 0
        saw_commentary = False

        while added_count < max_expansion and len(contiguous) < max_total:
            if include_commentary and saw_commentary:
                clean_curr = _strip_running_headers(curr_text, repeated_lines)
                if _contains_different_heading(clean_curr, anchor_identifiers):
                    break

            next_key = None
            if (curr_page, curr_index + 1) in neighbors:
                next_key = (curr_page, curr_index + 1)
            elif curr_page is not None and (curr_page + 1, 0) in neighbors:
                next_key = (curr_page + 1, 0)

            if next_key is None:
                break

            next_text, next_meta = neighbors[next_key]
            next_id = next_meta.get("chunk_id")
            if not _looks_like_continuation(
                curr_text,
                next_text,
                anchor_identifiers,
                repeated_lines=repeated_lines,
                include_commentary=include_commentary,
            ):
                break

            if next_id in existing_by_id:
                contiguous.append(existing_by_id[next_id])
            else:
                contiguous.append(
                    RetrievedChunk(
                        content=next_text,
                        metadata=next_meta,
                        distance=1.0,
                        relevance_score=0.0,
                        cosine_similarity=None,
                        score_type="context_continuation",
                    )
                )
                added_count += 1
            seen_ids.add(next_id)
            if include_commentary and any(
                _COMMENTARY_LINE.match(line.strip())
                for line in _strip_running_headers(next_text, repeated_lines).splitlines()
                if line.strip()
            ):
                saw_commentary = True
            curr_page, curr_index = next_key
            curr_text = next_text

        remaining = [
            ch
            for ch in chunks
            if ch.metadata.get("chunk_id") not in seen_ids
        ]
        expanded = [*contiguous, *remaining][:max_total]

        if added_count:
            logging.getLogger(__name__).info(
                "RAG context continuation expansion: anchor_page=%s anchor_index=%d "
                "added_neighbors=%d total_chunks=%d",
                anchor_page,
                anchor_index,
                added_count,
                len(expanded),
            )

        return expanded

    def expand_orphaned_heading_neighbors(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        principal: UserPrincipal,
        *,
        max_per_anchor: int = 2,
        max_total: int = 10,
    ) -> list[RetrievedChunk]:
        """Pull authorized body chunks following any matching orphaned trailing heading."""
        if (
            not chunks
            or not isinstance(principal, UserPrincipal)
            or not principal.is_authenticated
            or not callable(getattr(self.collection, "get", None))
            or max_per_anchor <= 0
            or len(chunks) >= max_total
        ):
            return chunks

        permitted_conditions = [
            {"owner_id": {"$eq": principal.user_id}},
            {"classification": {"$eq": "public"}},
        ]
        permitted_conditions.extend(
            {
                (
                    "allowed_role_"
                    + hashlib.sha256(role.strip().lower().encode("utf-8")).hexdigest()[:24]
                ): {"$eq": True}
            }
            for role in principal.roles
            if isinstance(role, str) and role.strip()
        )

        seen_ids = {
            ch.metadata.get("chunk_id")
            for ch in chunks
            if isinstance(ch.metadata.get("chunk_id"), str)
        }
        expansion_budget = max(0, max_total - len(chunks))
        neighbors_by_anchor: dict[int, list[RetrievedChunk]] = {}
        total_added = 0

        for anchor_pos, anchor in enumerate(chunks):
            if total_added >= expansion_budget:
                break

            heading = extract_orphaned_trailing_heading(_strip_running_headers(anchor.content))
            if not heading or not heading_matches_query(heading, query):
                continue

            anchor_meta = anchor.metadata
            doc_id = anchor_meta.get("document_id")
            anchor_index = anchor_meta.get("chunk_index")
            anchor_page = anchor_meta.get("page_number")
            if (
                not isinstance(doc_id, str)
                or not doc_id.strip()
                or isinstance(anchor_index, bool)
                or not isinstance(anchor_index, int)
                or anchor_index < 0
            ):
                continue

            conditions: list[dict] = [
                {"document_id": {"$eq": doc_id}},
                {"access_policy_configured": {"$eq": True}},
                {"$or": permitted_conditions},
            ]
            has_page = not isinstance(anchor_page, bool) and isinstance(anchor_page, int)
            if has_page:
                conditions.append(
                    {"page_number": {"$in": [anchor_page, anchor_page + 1, anchor_page + 2]}}
                )

            raw = self.collection.get(
                where={"$and": conditions},
                include=["documents", "metadatas"],
            )
            raw_ids = raw.get("ids") or []
            raw_docs = raw.get("documents") or []
            raw_metas = raw.get("metadatas") or []

            neighbors: dict[tuple[int | None, int], tuple[str, dict]] = {}
            for record_id, content, metadata in zip(raw_ids, raw_docs, raw_metas, strict=True):
                if (
                    not isinstance(record_id, str)
                    or not isinstance(content, str)
                    or not isinstance(metadata, dict)
                    or metadata.get("document_id") != doc_id
                    or metadata.get("chunk_id") != record_id
                ):
                    continue
                if not authorize_document(metadata, principal).allowed:
                    continue
                c_idx = metadata.get("chunk_index")
                c_page = metadata.get("page_number")
                if isinstance(c_idx, bool) or not isinstance(c_idx, int) or c_idx < 0:
                    continue
                page_key = (
                    c_page
                    if (not isinstance(c_page, bool) and isinstance(c_page, int) and c_page >= 1)
                    else None
                )
                neighbors[(page_key, c_idx)] = (content, _sanitize_metadata(metadata))

            repeated_lines = _detect_repeated_edge_lines(
                [(pk, txt) for (pk, _idx), (txt, _meta) in neighbors.items()]
            )
            curr_page = anchor_page if has_page else None
            curr_index = anchor_index
            curr_text = anchor.content
            added_for_anchor = 0
            anchor_budget = min(max_per_anchor, expansion_budget - total_added)
            steps = 0
            max_steps = anchor_budget + 2
            anchor_neighbors: list[RetrievedChunk] = []

            while added_for_anchor < anchor_budget and steps < max_steps:
                steps += 1
                next_key = None
                if (curr_page, curr_index + 1) in neighbors:
                    next_key = (curr_page, curr_index + 1)
                elif curr_page is not None and (curr_page + 1, 0) in neighbors:
                    next_key = (curr_page + 1, 0)
                if next_key is None:
                    break

                next_text, next_meta = neighbors[next_key]
                next_id = next_meta.get("chunk_id")
                clean_next = _strip_running_headers(next_text, repeated_lines)
                if not clean_next:
                    break

                if steps == 1:
                    # Immediate body after an orphaned heading must not start another section.
                    if _starts_new_section(clean_next, set()):
                        break
                elif not _looks_like_continuation(
                    curr_text,
                    next_text,
                    set(),
                    repeated_lines=repeated_lines,
                ):
                    break

                if next_id not in seen_ids:
                    anchor_neighbors.append(
                        RetrievedChunk(
                            content=next_text,
                            metadata=next_meta,
                            distance=1.0,
                            relevance_score=0.0,
                            cosine_similarity=None,
                            score_type="context_continuation",
                        )
                    )
                    seen_ids.add(next_id)
                    added_for_anchor += 1
                    total_added += 1

                curr_page, curr_index = next_key
                curr_text = next_text

            if anchor_neighbors:
                neighbors_by_anchor[anchor_pos] = anchor_neighbors

        result: list[RetrievedChunk] = []
        for anchor_pos, anchor in enumerate(chunks):
            result.append(anchor)
            result.extend(neighbors_by_anchor.get(anchor_pos, ()))

        if total_added:
            logging.getLogger(__name__).info(
                "RAG orphaned heading expansion: added_neighbors=%d total_chunks=%d",
                total_added,
                len(result),
            )

        return result

    def collect_section_subsection_inventory_with_status(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        principal: UserPrincipal,
        *,
        max_scan_pages: int = 12,
        max_scan_chunks: int = 60,
        max_results: int = 20,
    ) -> SectionInventoryResult:
        """Collect bounded, authorized child-heading chunks with truncation metadata."""
        if not requests_subsection_inventory(query):
            return SectionInventoryResult(chunks=chunks, complete=True, truncated=False)

        if not isinstance(principal, UserPrincipal) or not principal.is_authenticated:
            return SectionInventoryResult(chunks=[], complete=False, truncated=False)

        if not chunks or not callable(getattr(self.collection, "get", None)):
            return SectionInventoryResult(chunks=chunks, complete=True, truncated=False)

        if (
            isinstance(max_scan_pages, bool)
            or not isinstance(max_scan_pages, int)
            or max_scan_pages < 1
            or isinstance(max_scan_chunks, bool)
            or not isinstance(max_scan_chunks, int)
            or max_scan_chunks < 1
            or isinstance(max_results, bool)
            or not isinstance(max_results, int)
            or max_results < 1
        ):
            raise VectorStoreError("Inventory scan limits must be positive integers.")

        query_identifiers = extract_identifiers(query)
        named_section_ids = extract_named_section_identifiers(query)
        query_stems = _retrieval_stems(query)
        if not query_identifiers and not named_section_ids:
            return SectionInventoryResult(chunks=chunks, complete=True, truncated=False)

        anchor = next(
            (
                ch
                for ch in chunks
                if (
                    _has_identifier_heading(ch.content, query_identifiers, query_stems)
                    or _has_named_section_heading(ch.content, named_section_ids)
                )
            ),
            None,
        )
        if anchor is None:
            return SectionInventoryResult(chunks=chunks, complete=True, truncated=False)

        anchor_meta = anchor.metadata
        if not isinstance(anchor_meta, dict):
            return SectionInventoryResult(chunks=[], complete=False, truncated=False)

        doc_id = anchor_meta.get("document_id")
        anchor_id = anchor_meta.get("chunk_id")
        anchor_index = anchor_meta.get("chunk_index")
        anchor_page = anchor_meta.get("page_number")
        if (
            not isinstance(doc_id, str)
            or not doc_id.strip()
            or not isinstance(anchor_id, str)
            or not anchor_id.strip()
            or isinstance(anchor_index, bool)
            or not isinstance(anchor_index, int)
            or anchor_index < 0
        ):
            return SectionInventoryResult(chunks=[], complete=False, truncated=False)

        # Defense-in-depth: independently authorize the anchor chunk before scanning.
        if not authorize_document(anchor_meta, principal).allowed:
            return SectionInventoryResult(chunks=[], complete=False, truncated=False)

        # Derive parent section identity exclusively from the matched anchor heading,
        # never from negated or unrelated identifiers mentioned elsewhere in the query.
        anchor_base_id = _extract_anchor_base_id(
            anchor.content,
            query_identifiers,
            named_section_ids,
        )
        if anchor_base_id is None:
            return SectionInventoryResult(chunks=chunks, complete=True, truncated=False)
        anchor_base_ids = {anchor_base_id}

        permitted_conditions = [
            {"owner_id": {"$eq": principal.user_id}},
            {"classification": {"$eq": "public"}},
        ]
        permitted_conditions.extend(
            {
                (
                    "allowed_role_"
                    + hashlib.sha256(role.strip().lower().encode("utf-8")).hexdigest()[:24]
                ): {"$eq": True}
            }
            for role in principal.roles
            if isinstance(role, str) and role.strip()
        )

        base_conditions: list[dict] = [
            {"document_id": {"$eq": doc_id}},
            {"access_policy_configured": {"$eq": True}},
            {"$or": permitted_conditions},
        ]
        has_page = (
            not isinstance(anchor_page, bool)
            and isinstance(anchor_page, int)
            and anchor_page >= 1
        )
        anchor_key = (anchor_page if has_page else 0, anchor_index)

        def _validate_records(
            raw: dict,
        ) -> tuple[bool, list[tuple[tuple[int, int], str, str, dict]]]:
            raw_ids = raw.get("ids") or []
            raw_docs = raw.get("documents") or []
            raw_metas = raw.get("metadatas") or []
            if len(raw_ids) != len(raw_docs) or len(raw_ids) != len(raw_metas):
                return False, []
            valid: list[tuple[tuple[int, int], str, str, dict]] = []
            for record_id, content, metadata in zip(raw_ids, raw_docs, raw_metas, strict=True):
                if (
                    not isinstance(record_id, str)
                    or not record_id.strip()
                    or not isinstance(content, str)
                    or not isinstance(metadata, dict)
                    or metadata.get("document_id") != doc_id
                    or metadata.get("chunk_id") != record_id
                ):
                    continue
                if not authorize_document(metadata, principal).allowed:
                    continue
                c_idx = metadata.get("chunk_index")
                c_page = metadata.get("page_number")
                if isinstance(c_idx, bool) or not isinstance(c_idx, int) or c_idx < 0:
                    continue
                page_num = (
                    c_page
                    if (
                        not isinstance(c_page, bool)
                        and isinstance(c_page, int)
                        and c_page >= 1
                    )
                    else 0
                )
                key = (page_num, c_idx)
                if key < anchor_key:
                    continue
                valid.append((key, record_id, content, _sanitize_metadata(metadata)))
            return True, valid

        ordered: list[tuple[tuple[int, int], str, str, dict]] = []
        hit_chunk_cap = False
        if has_page:
            page_window_end = anchor_page + max_scan_pages - 1
            conditions = [
                *base_conditions,
                {
                    "page_number": {
                        "$in": list(range(anchor_page, anchor_page + max_scan_pages))
                    }
                },
            ]
            raw = self.collection.get(
                where={"$and": conditions},
                include=["documents", "metadatas"],
            )
            ok, ordered = _validate_records(raw)
            if not ok:
                return SectionInventoryResult(chunks=chunks, complete=False, truncated=False)
            ordered.sort(key=lambda item: (item[0], item[1]))
            hit_chunk_cap = len(ordered) > max_scan_chunks
            ordered = ordered[:max_scan_chunks]
        else:
            # Bounded chunk_index pagination for documents without page_number
            # metadata (e.g., TXT/Markdown). Never loads the full document into memory.
            page_window_end = None
            batch_size = min(20, max_scan_chunks)
            offset = anchor_index
            max_offset = anchor_index + max_scan_chunks
            fetched_seen: set[str] = set()
            while offset < max_offset and len(ordered) < max_scan_chunks:
                remaining = min(max_scan_chunks - len(ordered), max_offset - offset)
                window_len = min(batch_size, remaining)
                window_conditions = [
                    *base_conditions,
                    {"chunk_index": {"$gte": offset}},
                    {"chunk_index": {"$lt": offset + window_len}},
                ]
                raw = self.collection.get(
                    where={"$and": window_conditions},
                    include=["documents", "metadatas"],
                )
                ok, batch = _validate_records(raw)
                if not ok:
                    return SectionInventoryResult(
                        chunks=chunks, complete=False, truncated=False
                    )
                if not batch:
                    break
                batch.sort(key=lambda item: (item[0], item[1]))
                for item in batch:
                    if item[1] not in fetched_seen:
                        ordered.append(item)
                        fetched_seen.add(item[1])
                offset += window_len
            else:
                # Probe exactly 1 chunk beyond the budget to distinguish exact completion
                # from max_scan_chunks truncation.
                probe_raw = self.collection.get(
                    where={
                        "$and": [
                            *base_conditions,
                            {"chunk_index": {"$gte": offset}},
                            {"chunk_index": {"$lt": offset + 1}},
                        ]
                    },
                    include=["documents", "metadatas"],
                )
                probe_ok, probe_items = _validate_records(probe_raw)
                if probe_ok and probe_items:
                    hit_chunk_cap = True
            ordered.sort(key=lambda item: (item[0], item[1]))
            ordered = ordered[:max_scan_chunks]

        repeated_lines = _detect_repeated_edge_lines(
            [
                (meta.get("page_number"), content)
                for _key, _rid, content, meta in ordered
            ]
        )

        collected: list[RetrievedChunk] = [anchor]
        seen_ids: set[str] = {anchor_id}

        existing_by_id = {
            ch.metadata.get("chunk_id"): ch
            for ch in chunks
            if isinstance(ch.metadata, dict) and isinstance(ch.metadata.get("chunk_id"), str)
        }
        saw_child_heading = False
        include_next_boundary = False
        stop_boundary_found = False
        hit_results_cap = False
        highest_scanned_page = anchor_page if has_page else 0

        for key, record_id, content, metadata in ordered:
            if key[0] > highest_scanned_page:
                highest_scanned_page = key[0]
            if record_id == anchor_id:
                continue
            if len(collected) >= max_results:
                hit_results_cap = True
                break

            clean_text = _strip_running_headers(content, repeated_lines)
            if not clean_text:
                continue

            lines = [line.strip() for line in clean_text.splitlines() if line.strip()]
            stop_at_next_parent = False
            child_indices: list[int] = []
            parent_index: int | None = None

            for line_idx, line in enumerate(lines):
                prev_line = lines[line_idx - 1] if line_idx > 0 else None
                if _is_next_parent_heading(line, anchor_base_ids, prev_line=prev_line):
                    parent_index = line_idx
                    stop_at_next_parent = True
                    break
                if _is_child_heading_line(line, anchor_base_ids):
                    child_indices.append(line_idx)

            if stop_at_next_parent:
                stop_boundary_found = True
                # Only keep content strictly before the next parent heading if a
                # child heading appeared earlier in this same chunk.
                if child_indices and parent_index is not None and record_id not in seen_ids:
                    trimmed = "\n".join(lines[:parent_index]).strip()
                    if trimmed:
                        collected.append(
                            RetrievedChunk(
                                content=trimmed,
                                metadata=metadata,
                                distance=1.0,
                                relevance_score=0.0,
                                cosine_similarity=None,
                                score_type="section_inventory",
                            )
                        )
                        seen_ids.add(record_id)
                        saw_child_heading = True
                break

            has_child = bool(child_indices)
            has_withdrawn = saw_child_heading and any(_WITHDRAWN_LINE.search(ln) for ln in lines)
            should_include = has_child or include_next_boundary or has_withdrawn

            if should_include and record_id not in seen_ids:
                if record_id in existing_by_id:
                    collected.append(existing_by_id[record_id])
                else:
                    collected.append(
                        RetrievedChunk(
                            content=content,
                            metadata=metadata,
                            distance=1.0,
                            relevance_score=0.0,
                            cosine_similarity=None,
                            score_type="section_inventory",
                        )
                    )
                seen_ids.add(record_id)

            if has_child:
                saw_child_heading = True
                # Preserve adjacent chunk when a heading sits near the end of the chunk
                # (so titles or withdrawn notices split across chunks are not lost).
                include_next_boundary = child_indices[-1] >= max(0, len(lines) - 3)
            else:
                include_next_boundary = False

        if not saw_child_heading:
            return SectionInventoryResult(
                chunks=chunks,
                complete=True,
                truncated=False,
                scanned_chunks=len(ordered),
                stop_boundary_found=stop_boundary_found,
            )

        truncation_reason: str | None = None
        if not stop_boundary_found:
            if hit_results_cap:
                truncation_reason = "max_results"
            elif hit_chunk_cap:
                truncation_reason = "max_scan_chunks"
            elif (
                page_window_end is not None
                and highest_scanned_page >= page_window_end
            ):
                truncation_reason = "max_scan_pages"

        truncated = truncation_reason is not None
        logging.getLogger(__name__).info(
            "RAG section subsection inventory: anchor_page=%s anchor_index=%d "
            "anchor_base_id=%s scanned_chunks=%d collected_chunks=%d "
            "complete=%s truncation_reason=%s",
            anchor_page,
            anchor_index,
            anchor_base_id,
            len(ordered),
            len(collected),
            not truncated,
            truncation_reason or "none",
        )
        return SectionInventoryResult(
            chunks=collected,
            complete=not truncated,
            truncated=truncated,
            truncation_reason=truncation_reason,
            scanned_chunks=len(ordered),
            stop_boundary_found=stop_boundary_found,
        )

    def collect_section_subsection_inventory(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        principal: UserPrincipal,
        *,
        max_scan_pages: int = 12,
        max_scan_chunks: int = 60,
        max_results: int = 20,
    ) -> list[RetrievedChunk]:
        """Backward-compatible wrapper returning collected authorized chunks."""
        return self.collect_section_subsection_inventory_with_status(
            query,
            chunks,
            principal,
            max_scan_pages=max_scan_pages,
            max_scan_chunks=max_scan_chunks,
            max_results=max_results,
        ).chunks

    def list_documents(self, principal) -> list[dict]:
        """Return only documents whose every chunk is authorized."""
        try:
            records = self.collection.get(include=["metadatas"])
            ids = records.get("ids") or []
            metadatas = records.get("metadatas") or []

            if len(ids) != len(metadatas):
                raise VectorStoreError("Document metadata is inconsistent.")

            grouped = {}
            for metadata in metadatas:
                if not isinstance(metadata, dict):
                    continue
                document_id = metadata.get("document_id")
                if not isinstance(document_id, str) or not document_id.strip():
                    continue
                grouped.setdefault(document_id, []).append(metadata)

            results = []
            policy_fields = (
                "classification",
                "owner_id",
                "allowed_roles",
                "access_policy_configured",
                "source",
                "file_type",
                "department",
            )

            for document_id, chunks in grouped.items():
                first = chunks[0]

                # Reject inconsistent document-level metadata.
                if any(
                    any(chunk.get(field) != first.get(field) for field in policy_fields)
                    for chunk in chunks[1:]
                ):
                    continue

                # Every chunk must independently pass authorization.
                if not all(authorize_document(chunk, principal).allowed for chunk in chunks):
                    continue

                source = first.get("source")
                file_type = first.get("file_type")
                classification = first.get("classification")
                department = first.get("department")

                if not all(
                    isinstance(value, str) and value.strip()
                    for value in (source, file_type, classification)
                ):
                    continue

                page_numbers = {
                    chunk["page_number"]
                    for chunk in chunks
                    if isinstance(chunk.get("page_number"), int)
                    and not isinstance(chunk.get("page_number"), bool)
                    and chunk["page_number"] > 0
                }

                results.append(
                    {
                        "document_id": document_id,
                        "source": source,
                        "file_type": file_type,
                        "classification": classification,
                        "department": department if isinstance(department, str) else None,
                        "chunks_count": len(chunks),
                        "pages_processed": len(page_numbers),
                    }
                )

            return sorted(results, key=lambda item: item["source"].lower())

        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("Document listing failed.") from exc

    def delete_document(
        self,
        document_id: str,
        principal: UserPrincipal,
    ) -> int:
        """Delete a document only when every chunk belongs to its owner."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise VectorStoreError("A valid document identifier is required.")

        if (
            not isinstance(principal, UserPrincipal)
            or principal.is_authenticated is not True
            or not isinstance(principal.user_id, str)
            or not principal.user_id.strip()
        ):
            raise VectorStoreError("An authenticated document owner is required.")

        try:
            records = self.collection.get(
                where={"document_id": document_id},
                include=["metadatas"],
            )
            ids = records.get("ids", [])
            metadatas = records.get("metadatas", [])

            if not ids:
                return 0

            if not isinstance(metadatas, list) or len(metadatas) != len(ids):
                raise VectorStoreError("Document ownership metadata is incomplete.")

            owners = []
            for metadata in metadatas:
                if not isinstance(metadata, dict):
                    raise VectorStoreError("Document ownership metadata is invalid.")
                owner_id = metadata.get("owner_id")
                if not isinstance(owner_id, str):
                    raise VectorStoreError("Document ownership metadata is invalid.")
                owners.append(owner_id)

            if any(owner != principal.user_id for owner in owners):
                # Fail closed. Do not delete any chunk if ownership differs.
                if all(owner != principal.user_id for owner in owners):
                    return 0
                raise VectorStoreError("Document contains inconsistent ownership metadata.")

            # Delete only the IDs whose ownership was verified above.
            self.collection.delete(ids=ids)
            return len(ids)

        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("Unable to delete document chunks.") from exc
