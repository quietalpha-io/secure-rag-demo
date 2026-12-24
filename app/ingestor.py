"""
Document ingestion pipeline.
Redact -> Chunk -> Embed -> Store in SQLite with ACL tag.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.models import AccessLevel
from app.pii import redact_pii

logger = logging.getLogger(__name__)

DB_PATH = os.getenv("VECTOR_DB_PATH", "data/vectors.db")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

_embedder = None


def _get_embedder():
    """Return the embedding model, initialising it lazily."""
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer

            model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
            logger.info("Loading SentenceTransformer model: %s", model_name)
            _embedder = SentenceTransformer(model_name)
        except ImportError:
            logger.warning(
                "sentence-transformers not installed — using TF-IDF fallback"
            )
            _embedder = TFIDFEmbedder()
    return _embedder


class TFIDFEmbedder:
    """Lightweight TF-IDF-inspired embedder for offline/testing use.

    Produces a fixed-dimension hash-based bag-of-words vector.
    Suitable as a fallback when sentence-transformers is not installed.
    NOT suitable for production semantic search.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            tokens = re.findall(r"\w+", text.lower())
            vec = np.zeros(self.dim, dtype=np.float32)
            for token in tokens:
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            vectors.append(vec)
        return np.array(vectors, dtype=np.float32)


def _get_db_connection() -> sqlite3.Connection:
    """Return a SQLite connection, creating the data directory if needed."""
    db_path = os.getenv("VECTOR_DB_PATH", DB_PATH)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the chunks table and indexes if they do not already exist."""
    conn = _get_db_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id    TEXT PRIMARY KEY,
                doc_id      TEXT NOT NULL,
                doc_title   TEXT NOT NULL,
                content     TEXT NOT NULL,
                access_level TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                source_file TEXT DEFAULT '',
                metadata    TEXT DEFAULT '{}',
                embedding   BLOB
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_access_level ON chunks (access_level)"
        )
        conn.commit()
        logger.info("Database initialised at %s", os.getenv("VECTOR_DB_PATH", DB_PATH))
    finally:
        conn.close()


def _chunk_text(text: str) -> List[str]:
    """Split text into overlapping character-level chunks."""
    chunks: List[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + CHUNK_SIZE, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


ALLOWED_SUFFIXES = {".txt", ".md", ".json"}


def resolve_ingest_path(file_path: str) -> Path:
    """Resolve a requested file, refusing anything outside INGEST_ROOT.

    Symlinks are followed before the check, so a link cannot point out of it.
    """
    root = Path(os.getenv("INGEST_ROOT", "data/sample_corpus")).resolve()
    path = (root / file_path).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise PermissionError("Only .txt, .md and .json files inside the ingest folder are allowed.")
    if not path.is_file():
        raise FileNotFoundError(file_path)
    return path


def load_text(file_path: str) -> str:
    """Load text from .txt, .md, or .json files."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8")

    if suffix in (".txt", ".md"):
        return raw
    elif suffix == ".json":
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and "content" in data:
                return str(data["content"])
            return json.dumps(data, ensure_ascii=False)
        except json.JSONDecodeError:
            return raw
    else:
        # Attempt to read as plain text for unsupported types
        return raw


def ingest_document(
    file_path: str,
    doc_id: str,
    doc_title: str,
    access_level: AccessLevel,
    metadata: Optional[Dict[str, Any]] = None,
) -> int:
    """Ingest a document: load, redact, chunk, embed, and store in SQLite.

    Personal data is redacted before chunking. A chunk boundary can cut a phone
    number in half, and half a number no longer matches any pattern.

    Deletes any existing chunks for the same doc_id before inserting.
    Returns the number of chunks created.
    """
    if metadata is None:
        metadata = {}

    text, _, findings = redact_pii(load_text(file_path))
    if findings:
        logger.info("Redacted %d item(s) from doc_id=%s before storage", len(findings), doc_id)
    chunks = _chunk_text(text)
    if not chunks:
        logger.warning("No chunks produced for %s", file_path)
        return 0

    embedder = _get_embedder()
    embeddings: np.ndarray = embedder.encode(chunks)  # shape (N, D)

    conn = _get_db_connection()
    try:
        # Remove stale chunks for this document
        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

        for idx, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = str(uuid.uuid4())
            embedding_bytes = embedding.astype(np.float32).tobytes()
            conn.execute(
                """
                INSERT INTO chunks
                    (chunk_id, doc_id, doc_title, content, access_level,
                     chunk_index, source_file, metadata, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    doc_id,
                    doc_title,
                    chunk_text,
                    access_level.value,
                    idx,
                    file_path,
                    json.dumps(metadata),
                    embedding_bytes,
                ),
            )
        conn.commit()
        logger.info(
            "Ingested doc_id=%s (%d chunks) access_level=%s",
            doc_id,
            len(chunks),
            access_level.value,
        )
        return len(chunks)
    finally:
        conn.close()


def get_document_level(doc_id: str) -> Optional[AccessLevel]:
    """Return the access level of a stored document, or None if it is not stored."""
    conn = _get_db_connection()
    try:
        row = conn.execute(
            "SELECT access_level FROM chunks WHERE doc_id = ? LIMIT 1", (doc_id,)
        ).fetchone()
        return AccessLevel(row["access_level"]) if row else None
    finally:
        conn.close()


def delete_document(doc_id: str) -> int:
    """Delete all chunks for a document. Returns number of rows deleted."""
    conn = _get_db_connection()
    try:
        cursor = conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        conn.commit()
        return cursor.rowcount
    finally:
        conn.close()


def list_documents() -> List[Dict[str, Any]]:
    """Return a list of documents with chunk counts."""
    conn = _get_db_connection()
    try:
        rows = conn.execute(
            """
            SELECT doc_id, doc_title, access_level, COUNT(*) AS chunk_count
            FROM chunks
            GROUP BY doc_id
            ORDER BY doc_title
            """
        ).fetchall()
        return [
            {
                "doc_id": row["doc_id"],
                "doc_title": row["doc_title"],
                "access_level": row["access_level"],
                "chunk_count": row["chunk_count"],
            }
            for row in rows
        ]
    finally:
        conn.close()
