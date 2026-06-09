"""Pydantic v2 schemas for the Secure RAG Demo."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class AccessLevel(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    RESTRICTED = "restricted"
    CONFIDENTIAL = "confidential"

    @classmethod
    def numeric(cls, level: "AccessLevel") -> int:
        """Return numeric rank: PUBLIC=0, INTERNAL=1, RESTRICTED=2, CONFIDENTIAL=3."""
        _rank = {
            cls.PUBLIC: 0,
            cls.INTERNAL: 1,
            cls.RESTRICTED: 2,
            cls.CONFIDENTIAL: 3,
        }
        return _rank[level]


class DocumentChunk(BaseModel):
    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    doc_id: str
    doc_title: str
    content: str
    access_level: AccessLevel
    chunk_index: int
    source_file: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    doc_id: str
    doc_title: str
    chunk_index: int
    access_level: AccessLevel
    confidence: float
    excerpt: str  # first 200 chars of chunk content


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    user_identity: str
    user_access_level: AccessLevel = AccessLevel.PUBLIC
    top_k: int = Field(default=5, ge=1, le=20)
    min_confidence: float = Field(default=0.25, ge=0.0, le=1.0)


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: List[Citation]
    abstained: bool
    abstention_reason: Optional[str] = None
    pii_redacted: bool
    trace_id: str
    latency_ms: float
    chunks_evaluated: int
    chunks_returned: int


class IngestRequest(BaseModel):
    file_path: str
    doc_id: str
    doc_title: str
    access_level: AccessLevel
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    doc_id: str
    doc_title: str
    chunks_created: int
    status: str
    message: str = ""


class EvalResult(BaseModel):
    test_id: str
    query: str
    expected_abstain: bool
    actual_abstained: bool
    expected_citations_include: List[str]
    citations_found: List[str]
    pii_in_response: bool
    acl_violation: bool
    latency_ms: float
    passed: bool
    notes: str = ""
