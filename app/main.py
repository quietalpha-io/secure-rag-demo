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

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.generator import generate
from app.ingestor import delete_document, init_db, ingest_document, list_documents
from app.models import (
    AccessLevel,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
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
    yield
    logger.info("Shutting down secure-rag-demo service")


app = FastAPI(
    title="Secure RAG Demo",
    description=(
        "ACL-enforced retrieval-augmented generation with citation grounding, "
        "abstention, and PII redaction."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", summary="Health check")
async def health() -> Dict[str, str]:
    """Return service health status."""
    return {"status": "ok", "service": "secure-rag-demo"}


@app.post("/ingest", response_model=IngestResponse, status_code=201, summary="Ingest a document")
async def ingest(request: IngestRequest) -> IngestResponse:
    """Ingest a document file into the vector store.

    The file must be accessible on the server filesystem.
    Existing chunks for the same doc_id are replaced.
    """
    try:
        chunks_created = ingest_document(
            file_path=request.file_path,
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
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"File not found: {exc}")
    except Exception as exc:
        logger.exception("Ingest failed for doc_id=%s", request.doc_id)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/query", response_model=QueryResponse, summary="Query the RAG system")
async def query(request: QueryRequest) -> QueryResponse:
    """Execute a RAG query with ACL enforcement.

    The user_access_level controls which documents are visible. Responses
    include citations with confidence scores. Low-confidence queries trigger
    abstention. PII in responses is automatically redacted.
    """
    trace_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    # Retrieve relevant chunks (ACL-enforced)
    results = retrieve(
        query=request.query,
        user_access_level=request.user_access_level,
        top_k=request.top_k,
        min_confidence=request.min_confidence,
    )
    chunks_evaluated = len(results)

    # Generate answer (with abstention check and PII redaction)
    answer, abstained, abstention_reason, pii_redacted = generate(
        query=request.query,
        results=results,
        user_access_level=request.user_access_level,
    )

    citations = chunks_to_citations(results) if not abstained else []
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    logger.info(
        "QUERY trace_id=%s user=%s access=%s abstained=%s "
        "chunks_returned=%d latency_ms=%.1f",
        trace_id,
        request.user_identity,
        request.user_access_level.value,
        abstained,
        len(citations),
        latency_ms,
    )

    return QueryResponse(
        query=request.query,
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
async def documents() -> Dict[str, Any]:
    """Return a list of all ingested documents with chunk counts."""
    return {"documents": list_documents()}


@app.delete("/documents/{doc_id}", summary="Delete a document")
async def delete_doc(doc_id: str) -> Dict[str, Any]:
    """Delete all chunks for a document.

    Returns 404 if the document was not found.
    """
    deleted = delete_document(doc_id)
    if deleted == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found or has no chunks.",
        )
    return {"doc_id": doc_id, "chunks_deleted": deleted, "status": "deleted"}
