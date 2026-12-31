"""Authorization-aware semantic retrieval API."""

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.embeddings.factory import create_embedding_runtime
from app.embeddings.nvidia import EmbeddingError
from app.llm.provider import LLMConfigurationError, build_chat_model
from app.retrieval.chroma_store import (
    ChromaVectorStore,
    DocumentAccessDeniedError,
    DocumentNotFoundError,
    RetrievedChunk,
    VectorStoreError,
)
from app.retrieval.local_reranker import RerankerError, get_local_reranker
from app.security.authorization import UserPrincipal
from app.services.rag_service import RAGAnswerError, generate_grounded_answer
from app.workflows.document_workflow import execute_document_workflow

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])


class RetrievalRequest(BaseModel):
    """Validated semantic retrieval request."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_id: str | None = Field(default=None, max_length=256)

    @field_validator("document_id")
    @classmethod
    def normalize_document_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class RetrievedResult(BaseModel):
    """Public response representation of an authorized chunk."""

    content: str
    document_id: str
    source: str | None = None
    file_type: str | None = None
    chunk_id: str | None = None
    page_number: int | None = None
    relevance_score: float
    cosine_similarity: float | None = None
    score_type: str = "cosine"


class AskRequest(BaseModel):
    """Validated question-answering request."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_id: str | None = Field(default=None, max_length=256)

    @field_validator("document_id")
    @classmethod
    def normalize_document_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class AnswerSource(BaseModel):
    """A source passage used to generate an answer."""

    source_id: str
    content: str = ""
    document_id: str
    source: str | None = None
    file_type: str | None = None
    chunk_id: str | None = None
    page_number: int | None = None
    relevance_score: float
    cosine_similarity: float | None = None
    score_type: str = "cosine"


class AskResponse(BaseModel):
    """Grounded answer and its retrieved source references."""

    status: str
    query: str
    answer: str
    results_count: int
    sources: list[AnswerSource]
    request_id: str


class RetrievalResponse(BaseModel):
    """Structured semantic retrieval response."""

    status: str
    query: str
    results_count: int
    results: list[RetrievedResult]
    request_id: str


def get_authenticated_principal(request: Request) -> UserPrincipal:
    """Read identity exclusively from trusted authentication middleware."""

    principal = getattr(request.state, "principal", None)

    if (
        not isinstance(principal, UserPrincipal)
        or principal.is_authenticated is not True
        or not isinstance(principal.user_id, str)
        or not principal.user_id.strip()
    ):
        raise HTTPException(
            status_code=401,
            detail="Authentication is required for document retrieval.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return principal


def get_retrieval_service(request: Request) -> ChromaVectorStore:
    """Resolve or lazily initialize the retrieval service."""

    settings = request.app.state.settings

    existing = getattr(request.app.state, "retrieval_service", None)

    if existing is not None:
        return existing

    try:
        embeddings, vector_settings = create_embedding_runtime(settings)
        reranker = None

        if settings.local_reranker_enabled:
            try:
                reranker = get_local_reranker(
                    settings.local_reranker_model_repo,
                    settings.local_reranker_max_length,
                    settings.local_reranker_batch_size,
                )
            except RerankerError as exc:
                logger.warning(
                    "Local reranker initialization failed; using cosine retrieval fallback "
                    "| error_type=%s",
                    type(exc).__name__,
                )

        service = ChromaVectorStore(
            embedding_provider=embeddings,
            settings=vector_settings,
            reranker=reranker,
        )
    except (EmbeddingError, VectorStoreError, RerankerError, ValueError) as exc:
        logger.warning(
            "Retrieval provider initialization failed | error_type=%s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Retrieval provider is not configured or unavailable.",
        ) from exc

    request.app.state.retrieval_service = service
    request.app.state.retrieval_embeddings = embeddings

    return service


def serialize_result(chunk: RetrievedChunk) -> RetrievedResult:
    """Expose approved metadata only; never expose security policy fields."""

    metadata = chunk.metadata

    page_number = metadata.get("page_number")
    if isinstance(page_number, bool) or not isinstance(page_number, int):
        page_number = None

    return RetrievedResult(
        content=chunk.content,
        document_id=str(metadata.get("document_id", "")),
        source=metadata.get("source"),
        file_type=metadata.get("file_type"),
        chunk_id=metadata.get("chunk_id"),
        page_number=page_number,
        relevance_score=chunk.relevance_score,
        cosine_similarity=getattr(chunk, "cosine_similarity", None),
        score_type=getattr(chunk, "score_type", "cosine"),
    )


@router.post("/ask", response_model=AskResponse)
async def ask_documents(
    payload: AskRequest,
    request: Request,
) -> AskResponse:
    """Answer a question using only authorized, relevant document passages."""

    request_id = getattr(request.state, "request_id", "unknown")

    if not payload.query.strip():
        raise HTTPException(
            status_code=422,
            detail="Question must not be empty.",
        )

    principal = get_authenticated_principal(request)
    settings = request.app.state.settings

    # Questions and retrieved document excerpts are sent to the configured
    # external LLM provider. This must be explicitly enabled by configuration.
    if not settings.llm_external_data_enabled:
        raise HTTPException(
            status_code=503,
            detail=(
                "External LLM answer generation is disabled. "
                "Enable LLM_EXTERNAL_DATA_ENABLED only after approving "
                "transmission of questions and retrieved document excerpts."
            ),
        )

    service = get_retrieval_service(request)
    top_k = payload.top_k or settings.retrieval_top_k

    if top_k > 20:
        raise HTTPException(
            status_code=422,
            detail="top_k cannot exceed 20.",
        )

    try:
        workflow_result = await run_in_threadpool(
            execute_document_workflow,
            "ask",
            payload.query.strip(),
            principal,
            service,
            top_k,
            settings=settings,
            model_factory=build_chat_model,
            answer_generator=generate_grounded_answer,
            document_id=payload.document_id,
        )

        sources = workflow_result["sources"]

        return AskResponse(
            status=workflow_result["status"],
            query=payload.query.strip(),
            answer=workflow_result["answer"],
            results_count=len(sources),
            sources=[AnswerSource(**source) for source in sources],
            request_id=request_id,
        )

    except DocumentAccessDeniedError as exc:
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to access the selected document.",
        ) from exc

    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Selected document was not found.",
        ) from exc

    except (EmbeddingError, VectorStoreError) as exc:
        logger.warning(
            "RAG retrieval failed | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Document retrieval could not be completed.",
        ) from exc

    except (LLMConfigurationError, RAGAnswerError) as exc:
        logger.warning(
            "RAG answer generation failed | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="A grounded answer could not be generated.",
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Unexpected RAG error | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="An unexpected answer-generation error occurred.",
        ) from exc


@router.post("/search", response_model=RetrievalResponse)
async def search_documents(
    payload: RetrievalRequest,
    request: Request,
) -> RetrievalResponse:
    """Search semantically and return only authorized document chunks."""

    request_id = getattr(request.state, "request_id", "unknown")

    if not payload.query.strip():
        raise HTTPException(
            status_code=422,
            detail="Search query must not be empty.",
        )

    principal = get_authenticated_principal(request)
    service = get_retrieval_service(request)

    settings = request.app.state.settings
    top_k = payload.top_k or settings.retrieval_top_k

    if top_k > 20:
        raise HTTPException(
            status_code=422,
            detail="top_k cannot exceed 20.",
        )

    try:
        if payload.document_id is not None:
            chunks = await run_in_threadpool(
                lambda: service.search(
                    payload.query.strip(),
                    principal,
                    top_k,
                    document_id=payload.document_id,
                )
            )
        else:
            chunks = await run_in_threadpool(
                service.search,
                payload.query.strip(),
                principal,
                top_k,
            )

        results = [serialize_result(chunk) for chunk in chunks]

        return RetrievalResponse(
            status="success",
            query=payload.query.strip(),
            results_count=len(results),
            results=results,
            request_id=request_id,
        )

    except DocumentAccessDeniedError as exc:
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to access the selected document.",
        ) from exc

    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Selected document was not found.",
        ) from exc

    except (VectorStoreError, EmbeddingError) as exc:
        logger.warning(
            "Semantic retrieval failed | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Semantic retrieval could not be completed.",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "Unexpected retrieval error | request_id=%s | error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="An unexpected retrieval error occurred.",
        ) from exc
