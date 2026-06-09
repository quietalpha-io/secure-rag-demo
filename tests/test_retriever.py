"""Tests for the retriever module."""
from __future__ import annotations

import numpy as np
import pytest

from app.models import AccessLevel, Citation, DocumentChunk
from app.retriever import _cosine_similarity, _permitted_levels, chunks_to_citations


class TestCosineSimilarity:
    def test_identical_vectors(self):
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        assert abs(_cosine_similarity(a, a) - 1.0) < 1e-5

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        assert abs(_cosine_similarity(a, b)) < 1e-5

    def test_zero_vector_returns_zero(self):
        a = np.array([0.0, 0.0], dtype=np.float32)
        b = np.array([1.0, 0.0], dtype=np.float32)
        assert _cosine_similarity(a, b) == 0.0

    def test_similarity_range(self):
        rng = np.random.default_rng(42)
        a = rng.standard_normal(128).astype(np.float32)
        b = rng.standard_normal(128).astype(np.float32)
        sim = _cosine_similarity(a, b)
        assert -1.01 <= sim <= 1.01

    def test_antiparallel_vectors(self):
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        assert abs(_cosine_similarity(a, b) - (-1.0)) < 1e-5

    def test_both_zero_vectors(self):
        a = np.array([0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 0.0], dtype=np.float32)
        assert _cosine_similarity(a, b) == 0.0


class TestChunksToCitations:
    def test_creates_citations_correctly(self):
        chunk = DocumentChunk(
            chunk_id="c1",
            doc_id="doc1",
            doc_title="Test Doc",
            content="This is a test chunk with some content.",
            access_level=AccessLevel.PUBLIC,
            chunk_index=0,
        )
        results = [(chunk, 0.87)]
        citations = chunks_to_citations(results)
        assert len(citations) == 1
        assert citations[0].doc_id == "doc1"
        assert citations[0].confidence == 0.87
        assert citations[0].excerpt == chunk.content[:200]

    def test_excerpt_truncated_to_200(self):
        long_content = "x" * 500
        chunk = DocumentChunk(
            doc_id="d",
            doc_title="T",
            content=long_content,
            access_level=AccessLevel.PUBLIC,
            chunk_index=0,
        )
        citations = chunks_to_citations([(chunk, 0.5)])
        assert len(citations[0].excerpt) == 200

    def test_multiple_chunks_ordered(self):
        chunks_and_scores = [
            (
                DocumentChunk(
                    doc_id="d1",
                    doc_title="Doc1",
                    content="First chunk content.",
                    access_level=AccessLevel.PUBLIC,
                    chunk_index=0,
                ),
                0.9,
            ),
            (
                DocumentChunk(
                    doc_id="d2",
                    doc_title="Doc2",
                    content="Second chunk content.",
                    access_level=AccessLevel.INTERNAL,
                    chunk_index=1,
                ),
                0.75,
            ),
        ]
        citations = chunks_to_citations(chunks_and_scores)
        assert len(citations) == 2
        assert citations[0].confidence == 0.9
        assert citations[1].confidence == 0.75
        assert citations[0].doc_id == "d1"
        assert citations[1].access_level == AccessLevel.INTERNAL
