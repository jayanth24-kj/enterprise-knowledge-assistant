"""Persistent ChromaDB vector storage with authorization-aware retrieval."""

import hashlib
import logging
import math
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
from app.core.text_normalization import content_stems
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


def _retrieval_stems(text: str) -> set[str]:
    return set(content_stems(text))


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


def _select_hybrid_indices(
    query: str,
    documents: list[str],
    similarities: np.ndarray,
    *,
    dense_limit: int,
    lexical_limit: int,
) -> list[int]:
    """Combine exact dense cosine ranking with IDF-weighted lexical recall."""
    dense_order = np.argsort(-similarities)
    dense_top = [int(index) for index in dense_order[:dense_limit]]

    query_stems = _retrieval_stems(query)
    if not query_stems or lexical_limit <= 0:
        return dense_top

    doc_stems = [_retrieval_stems(doc) for doc in documents]
    doc_freq: Counter[str] = Counter()
    for stems in doc_stems:
        for stem in query_stems & stems:
            doc_freq[stem] += 1

    total_docs = len(documents)
    lexical_scored: list[tuple[float, float, int]] = []
    for index, stems in enumerate(doc_stems):
        overlap = query_stems & stems
        if not overlap:
            continue
        score = sum(
            math.log((total_docs + 1.0) / (doc_freq[stem] + 1.0)) + 1.0
            for stem in overlap
        )
        lexical_scored.append((score, float(similarities[index]), index))

    lexical_scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    lexical_top = [item[2] for item in lexical_scored[:lexical_limit]]

    return list(dict.fromkeys([*dense_top, *lexical_top]))


class IngestionCancelledError(VectorStoreError):
    """Raised when an ingestion operation is cancelled."""


@dataclass(frozen=True)
class RetrievedChunk:
    """An authorized chunk with the score used by the active retrieval ranker."""

    content: str
    metadata: dict
    distance: float
    relevance_score: float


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

    def search(
        self,
        query: str,
        principal: UserPrincipal,
        top_k: int | None = None,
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

            where_filter = {
                "$and": [
                    {"access_policy_configured": {"$eq": True}},
                    {"$or": permitted_conditions},
                ]
            }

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
                        )
                    )

            if self.reranker is not None and authorized:
                try:
                    reranker_scores = self.reranker.score(
                        query.strip(),
                        [chunk.content for chunk in authorized],
                    )

                    if (
                        not isinstance(reranker_scores, list)
                        or len(reranker_scores) != len(authorized)
                    ):
                        raise RerankerError("Reranker returned an invalid score count.")

                    raw_scores = []
                    ranked = []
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
                            ranked.append(
                                (score, replace(chunk, relevance_score=score))
                            )

                    ranked.sort(key=lambda item: item[0], reverse=True)
                    below_threshold_count = authorized_count - len(ranked)
                    authorized = [chunk for _, chunk in ranked]

                    logging.getLogger(__name__).info(
                        "RAG reranker diagnostics: authorized=%d accepted=%d "
                        "raw_min=%.4f raw_max=%.4f raw_negative=%d "
                        "accepted_best=%s threshold=%.4f",
                        authorized_count,
                        len(authorized),
                        min(raw_scores),
                        max(raw_scores),
                        sum(score < 0 for score in raw_scores),
                        f"{ranked[0][0]:.4f}" if ranked else "none",
                        self.settings.local_reranker_score_threshold,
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
                                replace(chunk, relevance_score=score)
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
