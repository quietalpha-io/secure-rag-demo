"""ACL-aware vector retrieval from the SQLite chunk store."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from typing import List, Tuple

import numpy as np

from app.models import AccessLevel, Citation, DocumentChunk
from app.ingestor import _get_db_connection, _get_embedder
from app.pii import redact_pii

logger = logging.getLogger(__name__)


def _permitted_levels(user_access_level: AccessLevel) -> List[str]:
    """Return the list of access level values visible to this user.

    Hierarchical: a user with RESTRICTED access can see PUBLIC, INTERNAL,
    and RESTRICTED, but NOT CONFIDENTIAL.
    """
    all_levels = [
        AccessLevel.PUBLIC,
        AccessLevel.INTERNAL,
        AccessLevel.RESTRICTED,
        AccessLevel.CONFIDENTIAL,
    ]
    user_rank = AccessLevel.numeric(user_access_level)
    return [level.value for level in all_levels if AccessLevel.numeric(level) <= user_rank]


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D float32 arrays.

    Returns 0.0 if either vector has zero norm (avoids division by zero).
    """
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def retrieve(
    query: str,
    user_access_level: AccessLevel,
    top_k: int = 5,
    min_confidence: float = 0.25,
) -> List[Tuple[DocumentChunk, float]]:
    """Retrieve the most relevant permitted chunks for a query.

    Steps:
        1. Determine permitted access levels for this user.
        2. Embed the query.
        3. Load all permitted chunks from SQLite.
        4. Compute cosine similarity for each chunk.
        5. Filter out chunks below min_confidence or with wrong embedding size.
        6. Return top_k results sorted by score descending.

    Returns:
        List of (DocumentChunk, score) tuples.
    """
    permitted = _permitted_levels(user_access_level)
    logger.debug(
        "Retrieving for access_level=%s, permitted=%s",
        user_access_level.value,
        permitted,
    )

    # Embed the query
    embedder = _get_embedder()
    query_vec: np.ndarray = embedder.encode([query])[0].astype(np.float32)
    query_dim = query_vec.shape[0]
    expected_bytes = query_dim * 4  # float32 = 4 bytes each

    # Build placeholder string for SQL IN clause
    placeholders = ",".join(["?"] * len(permitted))

    conn = _get_db_connection()
    try:
        rows = conn.execute(
            f"""
            SELECT chunk_id, doc_id, doc_title, content, access_level,
                   chunk_index, source_file, metadata, embedding
            FROM chunks
            WHERE access_level IN ({placeholders})
            """,
            permitted,
        ).fetchall()
    finally:
        conn.close()

    scored: List[Tuple[DocumentChunk, float]] = []
    for row in rows:
        emb_bytes = row["embedding"]
        if emb_bytes is None or len(emb_bytes) != expected_bytes:
            # Dimension mismatch or missing embedding — skip
            continue
        chunk_vec = np.frombuffer(emb_bytes, dtype=np.float32).copy()
        score = _cosine_similarity(query_vec, chunk_vec)

        if score < min_confidence:
            continue

        try:
            metadata = json.loads(row["metadata"] or "{}")
        except (json.JSONDecodeError, TypeError):
            metadata = {}

        chunk = DocumentChunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            doc_title=row["doc_title"],
            content=row["content"],
            access_level=AccessLevel(row["access_level"]),
            chunk_index=row["chunk_index"],
            source_file=row["source_file"] or "",
            metadata=metadata,
        )
        scored.append((chunk, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def chunks_to_citations(results: List[Tuple[DocumentChunk, float]]) -> List[Citation]:
    """Convert (chunk, score) pairs into Citation objects."""
    citations: List[Citation] = []
    for chunk, score in results:
        citations.append(
            Citation(
                doc_id=chunk.doc_id,
                doc_title=chunk.doc_title,
                chunk_index=chunk.chunk_index,
                access_level=chunk.access_level,
                confidence=round(score, 4),
                # Redact first, then cut. Cutting first can split a number.
                excerpt=redact_pii(chunk.content)[0][:200],
            )
        )
    return citations
