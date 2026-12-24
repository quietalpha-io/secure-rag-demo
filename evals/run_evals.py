#!/usr/bin/env python3
"""
Evaluation runner. Loads the sample corpus into a temporary database, gives
each demo user a token, and sends every case through the real API.

    python evals/run_evals.py [--output results.json]

Exits with 1 if any case fails.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

USERS = ["alice@acme.com", "bob@acme.com", "carol@acme.com", "dave@acme.com"]


def check(test: dict, status: int, data: dict) -> list[str]:
    """Return a list of failures for one response."""
    expected_status = test.get("expected_status", 200)
    if status != expected_status:
        return [f"expected HTTP {expected_status}, got {status}"]
    if status != 200:
        return []

    failures = []
    if "expected_abstain" in test and data["abstained"] != test["expected_abstain"]:
        failures.append(f"expected abstained={test['expected_abstain']}, got {data['abstained']}")

    cited = {c["doc_id"] for c in data["citations"]}
    for doc in test.get("expected_citations_include", []):
        if doc not in cited:
            failures.append(f"expected a citation from {doc}, got {sorted(cited)}")
    for doc in test.get("forbidden_docs", []):
        if doc in cited:
            failures.append(f"ACL VIOLATION: {doc} was cited")

    # Search the whole response. Citation excerpts can leak as easily as the answer.
    text = " ".join([data["query"], data["answer"]] + [c["excerpt"] for c in data["citations"]])
    for forbidden in test.get("forbidden_content", []):
        if forbidden.lower() in text.lower():
            failures.append(f"LEAK: '{forbidden}' appeared in the response")
    if test.get("pii_must_not_appear_in_response"):
        from app.pii import detect_pii

        found = sorted({f.pii_type for f in detect_pii(text)})
        if found:
            failures.append(f"PII LEAK: {found}")

    min_conf = test.get("min_citation_confidence")
    if min_conf and max((c["confidence"] for c in data["citations"]), default=0) < min_conf:
        failures.append(f"no citation reached confidence {min_conf}")
    return failures


def run_evals(suite_path: Path) -> dict:
    from fastapi.testclient import TestClient

    from app.auth import hash_token
    from app.main import app
    from scripts.ingest_sample import ingest_sample_corpus

    os.environ["RAG_TOKENS"] = ",".join(f"{u}:{hash_token('eval-' + u)}" for u in USERS)
    ingest_sample_corpus()

    results = []
    with TestClient(app) as client:
        for test in yaml.safe_load(suite_path.read_text(encoding="utf-8"))["tests"]:
            start = time.perf_counter()
            resp = client.post(
                "/query",
                json={"query": test["query"], **test.get("extra_fields", {})},
                headers={"Authorization": f"Bearer eval-{test['user_identity']}"},
            )
            latency_ms = round((time.perf_counter() - start) * 1000, 1)
            failures = check(test, resp.status_code, resp.json())
            results.append({
                "test_id": test["id"], "name": test["name"], "passed": not failures,
                "failures": failures, "latency_ms": latency_ms,
            })
            print(f"  [{'FAIL' if failures else 'PASS'}] {test['id']}: {test['name']}")
            for failure in failures:
                print(f"         {failure}")
    return {
        "total": len(results),
        "passed": sum(r["passed"] for r in results),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Write results to this JSON file")
    args = parser.parse_args()

    os.chdir(ROOT)
    with tempfile.TemporaryDirectory(prefix="rag-evals-") as tmp:
        os.environ["VECTOR_DB_PATH"] = str(Path(tmp) / "vectors.db")
        os.environ["ACL_STORE_PATH"] = str(ROOT / "data" / "acl_store.json")
        os.environ["OPENAI_API_KEY"] = ""  # Evals are offline and repeatable
        summary = run_evals(ROOT / "evals" / "eval_suite.yaml")

    from app.ingestor import _get_embedder

    summary["embedder"] = type(_get_embedder()).__name__
    print(f"\nResults: {summary['passed']}/{summary['total']} passed (embedder: {summary['embedder']})")
    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.exit(0 if summary["passed"] == summary["total"] else 1)


if __name__ == "__main__":
    main()
