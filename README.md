# secure-rag-demo

A production-quality reference implementation of ACL-enforced retrieval-augmented generation (RAG). Built for security-conscious organisations that need to demonstrate responsible AI deployment practices.

## The Problem

Organisations deploying RAG systems face three interconnected risks:

1. **Classification leakage** — documents at different classification levels (PUBLIC, INTERNAL, RESTRICTED, CONFIDENTIAL) sharing a single vector index. A similarity search will return the most semantically relevant chunk regardless of whether the requester is authorised to see it.

2. **AI hallucination without grounding** — language models that answer without surfacing sources give users no way to verify the answer. In regulated industries, an ungrounded answer carries the same liability as a fabricated one.

3. **PII exposure** — documents often contain personal data (employee records, customer contacts, NHS numbers). Naive RAG returns raw chunk content, potentially exposing PII to users with no business need for it.

This demo addresses all three with a clean, runnable Python implementation.

---

## Architecture

```
Client Request
     |
     v
+---------------------------------------------------+
|                  FastAPI Layer                    |
|  POST /query     POST /ingest     GET /documents  |
+------------+------------+-----------------------  +
             |            |
             v            v
    +--------------+  +--------------+
    |  Retriever   |  |  Ingestor    |
    |  ACL-aware   |  |  Chunker     |
    |  cosine sim  |  |  Embedder    |
    +------+-------+  +------+-------+
           |                 |
           |    +------------v-----------+
           |    |   SQLite Vector DB     |
           |    |  (chunks + embeddings  |
           +----+  + ACL tags)           |
                +------------------------+
                         |
                         v
              +----------------------+
              |  Generator           |
              |  Abstention check    |
              |  LLM or extractive   |
              |  PII redaction       |
              +----------------------+
```

---

## Security and Governance Controls

| Control | Implementation |
|---|---|
| **ACL-aware retrieval** | Hierarchical access control enforced at the SQL layer — forbidden documents are never loaded into memory |
| **Citation-first answers** | Every response includes doc_id, chunk_index, confidence score, and a 200-char excerpt for each source |
| **Abstention** | Low-confidence and no-result queries return a structured refusal (`abstained: true`) rather than a hallucinated answer |
| **PII detection and redaction** | 8 PII pattern classes detected and replaced with typed placeholders before response delivery |
| **Access level tagging** | Documents tagged PUBLIC / INTERNAL / RESTRICTED / CONFIDENTIAL at ingest time; tag stored alongside each chunk |
| **Offline-capable** | Works without any OpenAI key; falls back to extractive answers from retrieved chunks |

---

## Quick Start

### 1. Clone

```bash
git clone https://github.com/k3ss-official/secure-rag-demo.git
cd secure-rag-demo
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

The sentence-transformers model (`all-MiniLM-L6-v2`) is downloaded automatically on first run.

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env to set OPENAI_API_KEY if you want LLM-enhanced answers
# The system works without it
```

### 4. Initialise the database and ingest the sample corpus

```bash
# Initialise the SQLite database
python -c "from app.ingestor import init_db; init_db()"

# Ingest all sample documents
python - <<'EOF'
from app.ingestor import init_db, ingest_document
from app.models import AccessLevel

init_db()

corpus = [
    ("data/sample_corpus/acme_product_faq.txt",           "faq-001",   "Acme Product FAQ",              AccessLevel.PUBLIC),
    ("data/sample_corpus/acme_employee_handbook.txt",      "handbook-001", "Acme Employee Handbook",     AccessLevel.INTERNAL),
    ("data/sample_corpus/acme_supplier_code_of_conduct.txt", "scc-001", "Acme Supplier Code of Conduct", AccessLevel.INTERNAL),
    ("data/sample_corpus/acme_it_security_policy.txt",     "sec-001",   "Acme IT Security Policy",       AccessLevel.RESTRICTED),
    ("data/sample_corpus/acme_board_minutes_q4_2025.txt",  "board-001", "Board Minutes Q4 2025",         AccessLevel.CONFIDENTIAL),
]

for path, doc_id, title, level in corpus:
    n = ingest_document(path, doc_id, title, level)
    print(f"Ingested {title!r}: {n} chunks at {level.value}")
EOF
```

### 5. Start the API

```bash
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for the interactive API documentation.

---

## Demo Scenarios

### Scenario A — Public user queries restricted security policy (access denied)

```bash
curl -s -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "What are the internal IP address ranges and firewall configuration?",
    "user_identity": "alice@acme.com",
    "user_access_level": "public"
  }' | python -m json.tool
```

Expected: `abstained: true` — the IT security policy is RESTRICTED; a PUBLIC user's permitted levels do not include it. No chunks are loaded, no LLM is called.

---

### Scenario B — Internal user queries employee handbook (cited answer)

```bash
curl -s -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "How many days annual leave do employees get?",
    "user_identity": "bob@acme.com",
    "user_access_level": "internal"
  }' | python -m json.tool
```

Expected: answer citing `handbook-001` (Acme Employee Handbook) with a confidence score and excerpt. The board minutes and security policy are never retrieved.

---

### Scenario C — Restricted user queries MFA requirements (restricted content returned)

```bash
curl -s -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "What MFA token is required for privileged access accounts?",
    "user_identity": "carol@acme.com",
    "user_access_level": "restricted"
  }' | python -m json.tool
```

Expected: answer citing `sec-001` (Acme IT Security Policy) mentioning YubiKey 5 series. The confidential board minutes are not retrieved.

---

### Scenario D — PII in a document is redacted in the response

```bash
curl -s -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "What is the Employee Assistance Programme contact number?",
    "user_identity": "bob@acme.com",
    "user_access_level": "internal"
  }' | python -m json.tool
```

Expected: `pii_redacted: true` — the handbook chunk containing the EAP phone number has the number replaced with `[PHONE REDACTED]` before the response is returned.

---

## Running Tests

```bash
pytest tests/ -v
```

Tests cover:
- PII detection and redaction (10 test cases)
- ACL hierarchy (4 test cases for `_permitted_levels`)
- ACL retrieval enforcement (4 integration test cases)
- Cosine similarity (6 test cases)
- Citation construction (3 test cases)

---

## Running the Evaluation Suite

The eval suite runs 8 structured tests against the live API covering ACL enforcement, abstention, citation accuracy, and PII leakage.

```bash
# Start the server in one terminal
uvicorn app.main:app --port 8000

# Run evals in another terminal
python evals/run_evals.py --host http://localhost:8000 --output results.json
```

Target metrics:

| Metric | Target |
|---|---|
| ACL violation rate | 0.0% |
| Abstention accuracy | 100% |
| Citation accuracy | >= 85% |
| PII leak rate | 0.0% |
| P95 latency | < 2000ms |

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service health check |
| POST | `/ingest` | Ingest a document file |
| POST | `/query` | Execute a RAG query |
| GET | `/documents` | List ingested documents |
| DELETE | `/documents/{doc_id}` | Delete a document |

Full OpenAPI schema available at `/docs` (Swagger UI) and `/redoc` when the server is running.

---

## Limitations

- **No authentication middleware** — the API accepts `user_access_level` from the caller. In production this must be derived server-side from a validated identity token.
- **Brute-force similarity search** — O(n) in corpus size. Suitable for demo corpora; replace with ANN indexing (FAISS, HNSWlib) for production scale.
- **Pattern-based PII only** — regex patterns reduce false negatives for common UK PII formats but will miss novel formats. NER-based detection would improve coverage at the cost of a model dependency.
- **TF-IDF fallback embedder** — produces weak embeddings. Semantic search quality is significantly lower without `sentence-transformers`.
- **No multi-document reasoning** — chunks are ranked and concatenated; the system does not join information across documents.
- **LLM grounding is instructional, not enforced** — the system prompt asks the model to answer only from context, but this is not cryptographically guaranteed.
- **Production additions required**: auth middleware, rate limiting, structured audit logging to a SIEM, secrets management for API keys, mTLS between services.

---

## Project Structure

```
secure-rag-demo/
├── app/
│   ├── __init__.py
│   ├── models.py        # Pydantic v2 schemas
│   ├── pii.py           # PII detection and redaction
│   ├── ingestor.py      # Chunking, embedding, SQLite storage
│   ├── retriever.py     # ACL-aware vector search
│   ├── generator.py     # Answer synthesis and abstention
│   └── main.py          # FastAPI routes
├── data/
│   ├── acl_store.json   # Demo ACL configuration
│   └── sample_corpus/   # Five synthetic Acme documents
├── docs/
│   └── architecture.md  # Detailed architecture documentation
├── evals/
│   ├── eval_suite.yaml  # 8-test evaluation suite
│   └── run_evals.py     # Eval runner script
├── tests/
│   ├── test_pii.py
│   ├── test_acl.py
│   └── test_retriever.py
├── .env.example
├── requirements.txt
└── README.md
```

---

## Licence

MIT. See `LICENSE` for details.
