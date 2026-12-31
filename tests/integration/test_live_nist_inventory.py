"""Opt-in live integration test for exhaustive subsection inventory retrieval."""

import os

import pytest

from app.core.config import get_settings
from app.embeddings.factory import create_embedding_runtime
from app.retrieval.chroma_store import ChromaVectorStore
from app.retrieval.local_reranker import get_local_reranker
from app.security.authorization import UserPrincipal


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_CHROMA_TESTS") != "1",
    reason="Set RUN_LIVE_CHROMA_TESTS=1 to run against the live ChromaDB collection.",
)
def test_live_nist_ac2_enhancement_inventory_retrieval():
    settings = get_settings()
    embeddings, vector_settings = create_embedding_runtime(settings)
    reranker = None
    if settings.local_reranker_enabled:
        reranker = get_local_reranker(
            settings.local_reranker_model_repo,
            settings.local_reranker_max_length,
            settings.local_reranker_batch_size,
        )
    store = ChromaVectorStore(
        embedding_provider=embeddings,
        settings=vector_settings,
        reranker=reranker,
    )

    sample = store.collection.get(limit=5, include=["metadatas"])
    owner_id = next(
        (m["owner_id"] for m in (sample.get("metadatas") or []) if m.get("owner_id")),
        None,
    )
    assert owner_id, "Live collection has no document owner_id."

    principal = UserPrincipal(user_id=owner_id)
    docs = store.list_documents(principal)
    nist = next((d for d in docs if d["source"] == "NIST.SP.800-53r5.pdf"), None)
    assert nist is not None, "NIST.SP.800-53r5.pdf is not indexed."

    query = (
        "According to NIST SP 800-53 Rev. 5, enumerate every AC-2 Account Management "
        "control enhancement in numerical order. For each, provide its exact identifier "
        "and official title. Include withdrawn enhancements and clearly label them as "
        "withdrawn. Use only the AC-2 section of the document, search across all "
        "continuation pages, and do not omit any enhancement or invent missing entries. "
        "Cite the supporting PDF pages."
    )

    hits = store.search(query, principal, top_k=5, document_id=nist["document_id"])
    assert hits, "Expected initial AC-2 anchor retrieval hit."

    result = store.collect_section_subsection_inventory_with_status(query, hits, principal)
    assert result.complete is True
    assert result.truncated is False
    assert result.stop_boundary_found is True

    inventory = result.chunks
    combined = "\n".join(c.content for c in inventory)
    chunk_ids = [c.metadata["chunk_id"] for c in inventory]

    # No duplicate chunks, AC-3 excluded, all 13 AC-2 enhancement headings present.
    assert len(chunk_ids) == len(set(chunk_ids))
    assert "AC-3 ACCESS ENFORCEMENT" not in combined
    for num in range(1, 14):
        assert f"({num}) ACCOUNT MANAGEMENT |" in combined

    # Verify AC-2(10) exact title and withdrawn status.
    assert "(10) ACCOUNT MANAGEMENT | SHARED AND GROUP ACCOUNT CREDENTIAL CHANGE" in combined
    assert "Withdrawn: Incorporated into AC-2k" in combined

    # Pages span AC-2 base (46) through enhancement (13) (50).
    pages = {c.metadata.get("page_number") for c in inventory}
    assert {46, 47, 48, 49, 50}.issubset(pages)
