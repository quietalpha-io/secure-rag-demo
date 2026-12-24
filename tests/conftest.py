"""Each test gets an empty database and the small offline embedder."""
from __future__ import annotations

import pytest

import app.ingestor as ingestor


@pytest.fixture(autouse=True)
def isolated_app(tmp_path, monkeypatch):
    monkeypatch.setenv("VECTOR_DB_PATH", str(tmp_path / "vectors.db"))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr(ingestor, "_embedder", ingestor.TFIDFEmbedder())
    ingestor.init_db()
