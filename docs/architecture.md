# Secure RAG Demo — Architecture

## Problem Statement

Naive retrieval-augmented generation (RAG) systems treat all documents as equally accessible to all users. This creates three distinct security risks in enterprise deployments:

1. **Classification leakage**: A vector similarity search has no concept of document permissions. If CONFIDENTIAL board minutes and PUBLIC product FAQs share the same vector index, a similarity search will return whichever chunks are most semantically similar — regardless of whether the requesting user is authorised to see them.

2. **Hallucination without grounding**: When a language model answers a question without surfacing its sources, the user has no way to verify the answer. In regulated industries (financial services, healthcare, legal), an ungrounded answer carries the same liability risk as a fabricated one.

3. **PII exposure**: Documents often contain personal data — employee records, customer details, contact information. Naive RAG returns raw chunk content, which may expose PII to users who had no business need for it.

This demo shows one concrete approach to all three problems.

---

## Component Diagram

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

## Data Flow

### Ingest path

1. A user with `can_manage_documents` POSTs `{file_path, doc_id, doc_title, access_level, metadata}` to `/ingest`. The path must resolve inside `INGEST_ROOT`, and the document cannot be above that user's own level.
2. `ingestor.load_text()` reads the file (`.txt`, `.md`, or `.json`), and `redact_pii()` replaces personal data. This happens before chunking, because a chunk boundary can cut a phone number in half and half a number matches no pattern.
3. `_chunk_text()` splits the content into overlapping character-level windows (default 400 chars, 80-char overlap). Overlap prevents important sentences from being split across two chunks and losing context.
4. The embedder (`SentenceTransformer` or `TFIDFEmbedder` fallback) encodes all chunks in a single batch, returning float32 vectors.
5. Existing chunks for the same `doc_id` are deleted (idempotent re-ingest).
6. Each chunk is inserted into the `chunks` SQLite table with its embedding stored as a raw `BLOB` of float32 bytes and its `access_level` stored as a text tag.

### Query path

1. The caller POSTs `{query, top_k, min_confidence}` to `/query` with a bearer token. `auth.current_user()` turns the token into a user, and `data/acl_store.json` into an access level. A request that includes an identity or level is refused.
2. `retriever._permitted_levels()` computes the set of access levels the user can see (all levels up to and including their own).
3. The query string is embedded using the same model as ingest (critical for comparable vector space).
4. SQLite returns all chunks whose `access_level` is in the permitted set. Enforcement is a hard SQL `WHERE` clause — not a post-retrieval filter.
5. Cosine similarity is computed between the query vector and each chunk vector using NumPy.
6. Chunks below `min_confidence` are discarded.
7. Results are sorted descending and top_k returned.
8. `generator.generate()` receives the ranked results.
9. If no results were returned, or if the best score is below `ABSTENTION_THRESHOLD`, the system abstains — returning a structured refusal message rather than an empty list or a hallucinated answer.
10. Otherwise, the query and chunks are redacted again, and the system asks an OpenAI model for an answer if `OPENAI_API_KEY` and `OPENAI_MODEL` are both set. On failure, or if either is missing, it falls back to extractive concatenation of the top chunks.
11. `pii.redact_pii()` scans the answer and replaces any detected PII with typed placeholders (e.g., `[EMAIL REDACTED]`).
12. The response includes all citations (doc_id, title, chunk_index, confidence, redacted excerpt) and a boolean `pii_redacted` flag.

---

## ACL Enforcement Design

The access control decision is made **at retrieval time**, not post-retrieval. This is a deliberate design choice with security implications.

### Why retrieval-time enforcement?

A post-retrieval filter (retrieve everything, then discard forbidden chunks) has two failure modes:

- **Side-channel leakage**: The LLM receives forbidden chunks as context even if they are stripped from the final response. A sufficiently capable model may synthesise information from context it was given but instructed to ignore.
- **Latency**: Embedding, loading, and scoring chunks that will be discarded wastes compute proportional to the size of the corpus.

By filtering at the SQL layer (`WHERE access_level IN (permitted_levels)`), forbidden documents are never loaded into memory during a query. The LLM context window is constructed exclusively from permitted content.

### Hierarchical access model

Access levels are ordered: PUBLIC < INTERNAL < RESTRICTED < CONFIDENTIAL.

A user with RESTRICTED access can see:
- PUBLIC chunks
- INTERNAL chunks
- RESTRICTED chunks

But NOT CONFIDENTIAL chunks. This is computed by `_permitted_levels()`, which returns all levels with a numeric rank <= the user's rank.

### Where the access level comes from

The server decides it. A bearer token identifies the user, and the ACL store gives their level. The store is read on each request, so removing a user takes effect at once. With no tokens configured, every endpoint except `/health` refuses requests.

The tokens are static. In production, use an identity provider with short-lived tokens, and map its verified claims to an access level.

---

## PII Protection Design

PII detection uses compiled regular expressions. They run on the document before it is stored, on the query and chunks before a model sees them, and on the answer, citations and echoed query before they are returned. The approach is:

- **Fast**: no network calls, no model inference
- **Deterministic**: same input always produces same output, making it testable
- **Conservative**: patterns are intentionally broad; they may flag some false positives (e.g., a phone-number-shaped product code)

Patterns cover: email addresses, UK NHS numbers (with the check digit verified), UK National Insurance numbers, UK phone numbers, UK postcodes, dates of birth (two formats), credit card numbers (4-group format), and IPv4 addresses.

When PII is found, the matched span is replaced with a typed placeholder (e.g., `[EMAIL REDACTED]`). The response includes a boolean `pii_redacted: true` flag so the caller knows redaction occurred. The number of redactions is logged. The original values are not.

---

## Abstention Design

Abstention is the system's refusal to generate an answer when it cannot ground the response in relevant, authorised content. This matters for enterprise trust for two reasons:

1. **A wrong confident answer is worse than a correct refusal.** Users who receive a confidently-stated hallucination have no signal that they should verify it. A structured refusal (`abstained: true`, `abstention_reason: "..."`) tells the user they should escalate or consult a human.

2. **Abstention provides an ACL integrity signal.** If a RESTRICTED query returns no results for a PUBLIC user, the correct behaviour is abstention — not an LLM guess based on general training knowledge. The system should not "fill in" classified information from model weights.

Abstention triggers when:
- The retriever returns zero chunks (nothing in the permitted corpus matches at all)
- The best chunk score is below `ABSTENTION_THRESHOLD` (the best match is too dissimilar to be useful)

Raising `ABSTENTION_THRESHOLD` makes the system decline more often. Lowering it makes it answer on weaker matches.

The default is 0.35, set for `all-MiniLM-L6-v2` on this corpus. On 20 questions outside the eval suite, 0.35 answered all 10 that the user's documents could answer and declined 9 of the 10 they could not. The previous default, 0.25, declined only 6 of those 10. That is a small sample. Recheck the value with your own documents and model.

---

## Embedding and Vector Storage

### Embedding model

The default model is `all-MiniLM-L6-v2` from the `sentence-transformers` library. It produces 384-dimension float32 vectors. It runs entirely offline — no API call is made during embedding. The model is downloaded once and cached locally by the `sentence-transformers` library.

If `sentence-transformers` is not installed, `TFIDFEmbedder` is used as a fallback. This produces 256-dimension hash-based bag-of-words vectors. It is fast and dependency-free but produces much weaker semantic representations — similarity scores will be lower and less meaningful.

### Vector storage

Vectors are stored as raw `BLOB` columns in SQLite (little-endian float32 bytes). This eliminates the dependency on an external vector database (Pinecone, Weaviate, Chroma, etc.), which simplifies deployment and keeps the demo self-contained.

Cosine similarity is computed in Python/NumPy after loading all permitted chunks. This is O(n) in corpus size — acceptable for demo corpora of up to ~50,000 chunks, but not suitable for corpora of millions of chunks where approximate nearest-neighbour (ANN) indexing would be required.

---

## Limitations

- **No ANN indexing**: Similarity search is brute-force. For production scale, replace the NumPy loop with an ANN library (e.g., FAISS, HNSWlib) or a dedicated vector database.
- **Semantic similarity only**: The retriever uses embedding similarity. It does not handle keyword-critical queries (exact product codes, contract clause numbers) well. A hybrid BM25 + dense retrieval approach would improve recall.
- **Adversarial queries not evaluated**: The eval suite does not test prompt injection, jailbreak attempts, or queries crafted to elicit information across ACL boundaries via indirect inference.
- **TF-IDF fallback is weak**: The `TFIDFEmbedder` hash-based approach produces low-quality vectors. It is suitable only for testing the pipeline without installing `sentence-transformers`.
- **No multi-document reasoning**: The generator does not cross-reference information across multiple source documents. Each chunk is treated independently.
- **LLM grounding not cryptographically verified**: When the LLM answer is used, there is no formal guarantee that the model did not draw on training-data knowledge beyond the provided context. The system prompt instructs the model to answer only from context, but this is not enforced.
- **Static tokens**: They do not expire. Production needs an identity provider.
- **Production needs**: rate limiting, structured audit logging to a SIEM, request signing, mTLS between services, and a secrets manager for the OpenAI key.
