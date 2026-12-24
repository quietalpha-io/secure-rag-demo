"""FastAPI application entrypoint for the Secure RAG Demo."""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict

from dotenv import load_dotenv

# Load environment variables before importing app modules so that
# DB_PATH, EMBEDDING_MODEL, etc. are available at module import time.
load_dotenv()

from fastapi import Depends, FastAPI, HTTPException

from app.auth import User, current_user, document_manager, load_tokens
from app.generator import generate
from app.ingestor import (
    delete_document,
    get_document_level,
    ingest_document,
    init_db,
    list_documents,
    resolve_ingest_path,
)
from app.models import (
    AccessLevel,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.pii import redact_pii
from app.retriever import chunks_to_citations, retrieve

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    logger.info("Starting secure-rag-demo service")
    init_db()
    logger.info("Database ready")
    if not load_tokens():
        logger.warning("RAG_TOKENS is empty: every endpoint except /health will refuse requests.")
    yield
    logger.info("Shutting down secure-rag-demo service")


app = FastAPI(
    title="Secure RAG Demo",
    description=(
        "ACL-enforced retrieval-augmented generation with citation grounding, "
        "abstention, and PII redaction."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health", summary="Health check")
async def health() -> Dict[str, str]:
    """Return service health status."""
    return {"status": "ok", "service": "secure-rag-demo"}


@app.post("/ingest", response_model=IngestResponse, status_code=201, summary="Ingest a document")
def ingest(request: IngestRequest, user: User = Depends(document_manager)) -> IngestResponse:
    """Ingest a file from the server's ingest folder.

    file_path is relative to INGEST_ROOT. Existing chunks for the same doc_id
    are replaced. A manager cannot add or replace a document above their level.
    """
    existing = get_document_level(request.doc_id)
    if not user.can_see(request.access_level) or (existing and not user.can_see(existing)):
        raise HTTPException(status_code=403, detail="That document is above your access level.")
    try:
        chunks_created = ingest_document(
            file_path=str(resolve_ingest_path(request.file_path)),
            doc_id=request.doc_id,
            doc_title=request.doc_title,
            access_level=request.access_level,
            metadata=request.metadata,
        )
        return IngestResponse(
            doc_id=request.doc_id,
            doc_title=request.doc_title,
            chunks_created=chunks_created,
            status="success",
            message=f"Ingested {chunks_created} chunks.",
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="File not found in the ingest folder.")
    except Exception:
        logger.exception("Ingest failed for doc_id=%s", request.doc_id)
        raise HTTPException(status_code=500, detail="Ingest failed. See the server log.")


@app.post("/query", response_model=QueryResponse, summary="Query the RAG system")
def query(request: QueryRequest, user: User = Depends(current_user)) -> QueryResponse:
    """Execute a RAG query with ACL enforcement.

    The caller's token decides which documents are visible. Responses
    include citations with confidence scores. Low-confidence queries trigger
    abstention. PII in responses is automatically redacted.
    """
    trace_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    # Retrieve relevant chunks (ACL-enforced)
    results = retrieve(
        query=request.query,
        user_access_level=user.access_level,
        top_k=request.top_k,
        min_confidence=request.min_confidence,
    )
    chunks_evaluated = len(results)

    # Generate answer (with abstention check and PII redaction)
    answer, abstained, abstention_reason, pii_redacted = generate(
        query=request.query,
        results=results,
    )

    citations = chunks_to_citations(results) if not abstained else []
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    logger.info(
        "QUERY trace_id=%s user=%s access=%s abstained=%s "
        "chunks_returned=%d latency_ms=%.1f",
        trace_id,
        user.identity,
        user.access_level.value,
        abstained,
        len(citations),
        latency_ms,
    )

    return QueryResponse(
        query=redact_pii(request.query)[0],
        answer=answer,
        citations=citations,
        abstained=abstained,
        abstention_reason=abstention_reason,
        pii_redacted=pii_redacted,
        trace_id=trace_id,
        latency_ms=latency_ms,
        chunks_evaluated=chunks_evaluated,
        chunks_returned=len(citations),
    )


@app.get("/documents", summary="List ingested documents")
def documents(user: User = Depends(current_user)) -> Dict[str, Any]:
    """Return the documents this user may see, with chunk counts."""
    return {
        "documents": [d for d in list_documents() if user.can_see(AccessLevel(d["access_level"]))]
    }


@app.delete("/documents/{doc_id}", summary="Delete a document")
def delete_doc(doc_id: str, user: User = Depends(document_manager)) -> Dict[str, Any]:
    """Delete all chunks for a document.

    Returns 404 if the document was not found, or is above the caller's level.
    """
    level = get_document_level(doc_id)
    deleted = delete_document(doc_id) if level and user.can_see(level) else 0
    if deleted == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found or has no chunks.",
        )
    return {"doc_id": doc_id, "chunks_deleted": deleted, "status": "deleted"}
