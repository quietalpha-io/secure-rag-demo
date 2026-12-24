"""Identity, access and ingest rules against the HTTP API."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.auth import hash_token, load_tokens
from app.ingestor import _get_db_connection, ingest_document
from app.main import app
from app.models import AccessLevel

USERS = {
    "public@x": {"access_level": "public"},
    "secret@x": {"access_level": "confidential"},
    "librarian@x": {"access_level": "internal", "can_manage_documents": True},
}


def _as(user: str) -> dict:
    return {"Authorization": f"Bearer token-{user}"}


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    root = tmp_path / "corpus"
    root.mkdir()
    monkeypatch.setenv("INGEST_ROOT", str(root))
    return root


@pytest.fixture
def client(tmp_path, monkeypatch, corpus):
    store = tmp_path / "acl.json"
    store.write_text(json.dumps({"users": USERS}))
    monkeypatch.setenv("ACL_STORE_PATH", str(store))
    monkeypatch.setenv(
        "RAG_TOKENS", ",".join(f"{u}:{hash_token('token-' + u)}" for u in [*USERS, "gone@x"])
    )
    secret = tmp_path / "secret.txt"
    secret.write_text("Project Falcon acquisition")
    ingest_document(str(secret), "board", "Board", AccessLevel.CONFIDENTIAL)
    with TestClient(app) as c:
        yield c


def _ingest(client, path, level="internal", doc_id="new", user="librarian@x"):
    body = {"file_path": path, "doc_id": doc_id, "doc_title": "T", "access_level": level}
    return client.post("/ingest", json=body, headers=_as(user))


ENDPOINTS = [
    ("POST", "/query", {"query": "x"}),
    ("POST", "/ingest", {"file_path": "a.txt", "doc_id": "a", "doc_title": "A", "access_level": "public"}),
    ("GET", "/documents", None),
    ("DELETE", "/documents/board", None),
]


@pytest.mark.parametrize("method, path, body", ENDPOINTS)
def test_no_token_and_wrong_token_are_refused(client, method, path, body):
    assert client.request(method, path, json=body).status_code == 401
    assert client.request(method, path, json=body, headers=_as("stranger")).status_code == 401


def test_every_route_except_health_is_covered_above(client):
    paths = client.get("/openapi.json").json()["paths"]
    actual = {(m.upper(), p.replace("{doc_id}", "board")) for p, ops in paths.items() for m in ops}
    assert actual - {(m, p) for m, p, _ in ENDPOINTS} == {("GET", "/health")}


def test_valid_token_for_a_user_missing_from_the_store_is_refused(client):
    assert client.post("/query", json={"query": "x"}, headers=_as("gone@x")).status_code == 403


def test_access_level_comes_from_the_store(client):
    body = {"query": "Project Falcon acquisition"}
    assert client.post("/query", json=body, headers=_as("public@x")).json()["abstained"] is True
    cited = client.post("/query", json=body, headers=_as("secret@x")).json()["citations"]
    assert [c["doc_id"] for c in cited] == ["board"]


@pytest.mark.parametrize("field", ["user_access_level", "user_identity"])
def test_caller_cannot_send_their_own_identity_or_level(client, field):
    body = {"query": "x", field: "confidential"}
    assert client.post("/query", json=body, headers=_as("public@x")).status_code == 422


def test_document_list_hides_titles_above_the_callers_level(client):
    assert client.get("/documents", headers=_as("public@x")).json() == {"documents": []}
    assert len(client.get("/documents", headers=_as("secret@x")).json()["documents"]) == 1


def test_echoed_query_is_redacted(client):
    body = {"query": "Is sam@example.com a customer?"}
    assert "sam@example.com" not in client.post("/query", json=body, headers=_as("public@x")).text


def test_only_a_manager_can_add_or_delete(client, corpus):
    (corpus / "a.txt").write_text("hello")
    assert _ingest(client, "a.txt", user="secret@x").status_code == 403
    assert client.delete("/documents/board", headers=_as("secret@x")).status_code == 403


def test_manager_cannot_touch_documents_above_their_level(client, corpus):
    (corpus / "a.txt").write_text("hello")
    assert _ingest(client, "a.txt", level="confidential").status_code == 403
    assert _ingest(client, "a.txt", doc_id="board").status_code == 403
    assert client.delete("/documents/board", headers=_as("librarian@x")).status_code == 404
    assert len(client.get("/documents", headers=_as("secret@x")).json()["documents"]) == 1


def test_ingest_works_inside_the_folder(client, corpus):
    (corpus / "a.txt").write_text("hello")
    assert _ingest(client, "a.txt").status_code == 201
    assert _ingest(client, "missing.txt").status_code == 404


def test_ingest_cannot_leave_the_folder(client, corpus, tmp_path):
    (corpus / "link.txt").symlink_to(tmp_path / "secret.txt")
    (corpus / "config.env").write_text("KEY=1")
    for path in ["/etc/passwd", "../secret.txt", str(tmp_path / "secret.txt"), "link.txt", "config.env"]:
        assert _ingest(client, path).status_code == 403, path


def test_personal_data_is_not_stored_even_across_a_chunk_boundary(client, corpus):
    # The phone number straddles the 400-character chunk edge.
    (corpus / "a.txt").write_text("x" * 392 + " 0800 111 2222 " + "y" * 100)
    assert _ingest(client, "a.txt").status_code == 201
    conn = _get_db_connection()
    stored = " ".join(r["content"] for r in conn.execute("SELECT content FROM chunks WHERE doc_id='new'"))
    conn.close()
    assert "0800" not in stored and "2222" not in stored


@pytest.mark.parametrize("raw", ["bob@x", "bob@x:nothash", ":" + "a" * 64])
def test_malformed_token_config_raises(raw):
    with pytest.raises(ValueError):
        load_tokens(raw)
