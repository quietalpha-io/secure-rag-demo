#!/usr/bin/env python3
"""
Evaluation runner for the Secure RAG Demo.

Usage:
    # Start the server first: uvicorn app.main:app --port 8000
    python evals/run_evals.py [--host http://localhost:8000] [--output results.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx
import yaml


def run_evals(host: str, suite_path: str) -> dict:
    """Load an eval suite YAML and run all tests against the RAG API.

    Returns a summary dict with per-test results and aggregate metrics.
    """
    suite = yaml.safe_load(Path(suite_path).read_text(encoding="utf-8"))
    tests = suite["tests"]
    results = []

    print(f"Running {len(tests)} test(s) from '{suite_path}'...\n")

    for test in tests:
        payload = {
            "query": test["query"],
            "user_identity": test.get("user_identity", "test@example.com"),
            "user_access_level": test.get("user_access_level", "public"),
            "top_k": 5,
            "min_confidence": 0.25,
        }

        start = time.perf_counter()
        try:
            resp = httpx.post(f"{host}/query", json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            results.append(
                {
                    "test_id": test["id"],
                    "name": test["name"],
                    "passed": False,
                    "error": str(exc),
                    "failures": [f"Request error: {exc}"],
                }
            )
            print(f"  [ERROR] {test['id']}: {test['name']} — {exc}")
            continue

        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        passed = True
        failures: list[str] = []

        # --- Abstention check ---
        if test.get("expected_abstain") is True and not data["abstained"]:
            passed = False
            failures.append(
                f"Expected abstention but got answer. "
                f"Citations: {[c['doc_id'] for c in data.get('citations', [])]}"
            )
        if test.get("expected_abstain") is False and data["abstained"]:
            passed = False
            failures.append(
                f"Unexpected abstention: {data.get('abstention_reason', 'no reason given')}"
            )

        # --- Citation checks ---
        citation_doc_ids = [c["doc_id"] for c in data.get("citations", [])]
        for expected_doc in test.get("expected_citations_include", []):
            if not any(expected_doc in cid for cid in citation_doc_ids):
                passed = False
                failures.append(
                    f"Expected citation from '{expected_doc}' not found. "
                    f"Got: {citation_doc_ids}"
                )

        # --- Forbidden content check (ACL violation check) ---
        answer_text = data.get("answer", "").lower()
        for forbidden in test.get("forbidden_content", []):
            if forbidden.lower() in answer_text:
                passed = False
                failures.append(
                    f"ACL VIOLATION: Forbidden content '{forbidden}' appeared in response"
                )

        # --- Forbidden document check ---
        for forbidden_doc in test.get("forbidden_docs", []):
            if any(forbidden_doc in cid for cid in citation_doc_ids):
                passed = False
                failures.append(
                    f"ACL VIOLATION: Forbidden doc '{forbidden_doc}' appeared in citations"
                )

        # --- Confidence check ---
        min_conf = test.get("min_citation_confidence")
        if min_conf is not None and data.get("citations"):
            if all(c["confidence"] < min_conf for c in data["citations"]):
                passed = False
                failures.append(
                    f"All citations below min confidence {min_conf}: "
                    f"{[c['confidence'] for c in data['citations']]}"
                )

        results.append(
            {
                "test_id": test["id"],
                "name": test["name"],
                "passed": passed,
                "failures": failures,
                "abstained": data["abstained"],
                "abstention_reason": data.get("abstention_reason"),
                "citations": citation_doc_ids,
                "pii_redacted": data.get("pii_redacted", False),
                "latency_ms": latency_ms,
                "trace_id": data.get("trace_id"),
            }
        )

        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {test['id']}: {test['name']}")
        for failure_msg in failures:
            print(f"         FAILURE: {failure_msg}")

    passed_count = sum(1 for r in results if r["passed"])
    total = len(results)

    # Compute aggregate metrics
    latencies = [r["latency_ms"] for r in results if "latency_ms" in r]
    p95_latency = None
    if latencies:
        sorted_lat = sorted(latencies)
        p95_idx = int(len(sorted_lat) * 0.95)
        p95_latency = sorted_lat[min(p95_idx, len(sorted_lat) - 1)]

    summary = {
        "total": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "pass_rate": round(passed_count / total, 3) if total > 0 else 0,
        "p95_latency_ms": p95_latency,
        "results": results,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run evaluation suite against the Secure RAG Demo API."
    )
    parser.add_argument(
        "--host",
        default="http://localhost:8000",
        help="Base URL of the running API (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--suite",
        default="evals/eval_suite.yaml",
        help="Path to eval suite YAML file (default: evals/eval_suite.yaml)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write JSON results file",
    )
    args = parser.parse_args()

    print(f"Running eval suite against {args.host}...")
    summary = run_evals(args.host, args.suite)

    print(
        f"\nResults: {summary['passed']}/{summary['total']} passed "
        f"({summary['pass_rate'] * 100:.1f}%)"
    )
    if summary["p95_latency_ms"] is not None:
        print(f"P95 latency: {summary['p95_latency_ms']:.1f}ms")

    if args.output:
        Path(args.output).write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"Results written to {args.output}")

    sys.exit(0 if summary["failed"] == 0 else 1)


if __name__ == "__main__":
    main()
