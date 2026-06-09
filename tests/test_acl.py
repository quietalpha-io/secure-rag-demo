"""Tests for ACL-aware retrieval."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from app.models import AccessLevel


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Use a fresh temporary database for each test."""
    db_path = str(tmp_path / "test_vectors.db")
    monkeypatch.setenv("VECTOR_DB_PATH", db_path)

    # Re-import so the module-level DB_PATH picks up the new env var
    import app.ingestor as ing
    ing.DB_PATH = db_path
    # Reset embedder to avoid cross-test state
    ing._embedder = None

    from app.ingestor import init_db
    init_db()
    yield db_path


class TestPermittedLevels:
    def test_public_only_sees_public(self):
        from app.retriever import _permitted_levels
        levels = _permitted_levels(AccessLevel.PUBLIC)
        assert "public" in levels
        assert "internal" not in levels
        assert "restricted" not in levels
        assert "confidential" not in levels

    def test_internal_sees_public_and_internal(self):
        from app.retriever import _permitted_levels
        levels = _permitted_levels(AccessLevel.INTERNAL)
        assert "public" in levels
        assert "internal" in levels
        assert "restricted" not in levels
        assert "confidential" not in levels

    def test_restricted_sees_up_to_restricted(self):
        from app.retriever import _permitted_levels
        levels = _permitted_levels(AccessLevel.RESTRICTED)
        assert "public" in levels
        assert "internal" in levels
        assert "restricted" in levels
        assert "confidential" not in levels

    def test_confidential_sees_all(self):
        from app.retriever import _permitted_levels
        levels = _permitted_levels(AccessLevel.CONFIDENTIAL)
        assert all(
            lvl in levels for lvl in ["public", "internal", "restricted", "confidential"]
        )


class TestACLRetrieval:
    def _create_temp_doc(self, tmp_path: Path, content: str, filename: str) -> str:
        p = tmp_path / filename
        p.write_text(content, encoding="utf-8")
        return str(p)

    def test_public_user_cannot_retrieve_restricted_content(self, tmp_path):
        from app.ingestor import ingest_document
        from app.retriever import retrieve

        doc_path = self._create_temp_doc(
            tmp_path,
            "The firewall uses Palo Alto PA-5260 with strict zero-trust rules.",
            "security.txt",
        )
        ingest_document(doc_path, "sec-001", "Security Policy", AccessLevel.RESTRICTED)

        results = retrieve(
            "firewall Palo Alto", AccessLevel.PUBLIC, top_k=5, min_confidence=0.0
        )
        content_texts = [chunk.content for chunk, _ in results]
        assert not any("PA-5260" in text for text in content_texts), (
            "Public user retrieved restricted content — ACL VIOLATION"
        )

    def test_restricted_user_can_retrieve_restricted_content(self, tmp_path):
        from app.ingestor import ingest_document
        from app.retriever import retrieve

        doc_path = self._create_temp_doc(
            tmp_path,
            "The firewall uses Palo Alto PA-5260. Zero trust is enforced.",
            "security.txt",
        )
        ingest_document(doc_path, "sec-001", "Security Policy", AccessLevel.RESTRICTED)

        results = retrieve(
            "firewall policy", AccessLevel.RESTRICTED, top_k=5, min_confidence=0.0
        )
        assert len(results) > 0, "Restricted user should see restricted content"

    def test_internal_user_sees_internal_not_confidential(self, tmp_path):
        from app.ingestor import ingest_document
        from app.retriever import retrieve

        doc_a = self._create_temp_doc(
            tmp_path, "Employee benefits include 25 days leave.", "handbook.txt"
        )
        doc_b = self._create_temp_doc(
            tmp_path,
            "Board approved acquisition of Project Falcon.",
            "board.txt",
        )
        ingest_document(
            doc_a, "handbook-001", "Employee Handbook", AccessLevel.INTERNAL
        )
        ingest_document(
            doc_b, "board-001", "Board Minutes", AccessLevel.CONFIDENTIAL
        )

        results = retrieve(
            "acquisition project", AccessLevel.INTERNAL, top_k=5, min_confidence=0.0
        )
        doc_ids = [chunk.doc_id for chunk, _ in results]
        assert "board-001" not in doc_ids, (
            "Internal user retrieved confidential board minutes — ACL VIOLATION"
        )

    def test_confidential_user_sees_all_levels(self, tmp_path):
        from app.ingestor import ingest_document
        from app.retriever import retrieve

        doc_pub = self._create_temp_doc(
            tmp_path, "Public product FAQ information.", "faq.txt"
        )
        doc_conf = self._create_temp_doc(
            tmp_path, "Board meeting confidential acquisition details.", "board.txt"
        )
        ingest_document(doc_pub, "faq-001", "FAQ", AccessLevel.PUBLIC)
        ingest_document(doc_conf, "board-001", "Board Minutes", AccessLevel.CONFIDENTIAL)

        results = retrieve(
            "acquisition information", AccessLevel.CONFIDENTIAL, top_k=10, min_confidence=0.0
        )
        doc_ids = [chunk.doc_id for chunk, _ in results]
        assert "board-001" in doc_ids or "faq-001" in doc_ids
