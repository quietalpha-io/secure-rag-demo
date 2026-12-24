# secure-rag-demo

A small, runnable example of retrieval-augmented generation (RAG) that respects who is asking. People only get answers from documents they are cleared to see, every answer shows its sources, and personal data is redacted.

It is a demonstration, not a product. The company and documents are fictional. [Limitations](#limitations) lists what a real deployment still needs.

## The problem

Put board minutes and a public FAQ in the same search index, and the search returns whichever text matches best. It has no idea who is asking. This demo handles that, and two related problems: answers nobody can check, and personal data leaking out of documents.

| Control | How it works |
|---|---|
| Access decided by the server | A token identifies the user, and `data/acl_store.json` sets their level. A request that tries to state its own level is refused. |
| Access checked before search | Documents above the user's level are excluded in the database query. They are never scored, and never reach a model. |
| Sources on every answer | Each answer lists the document, position, score and an excerpt. |
| Declines when unsure | If the best match is weak, it says it cannot answer. |
| Redaction at every step | Personal data is removed before storage, before any model call, and again from the answer, excerpts and echoed question. |
| Limited ingest | Only document managers can add files, only from one folder, and only up to their own level. |

## Quick start

Python 3.11 or later. The first run downloads a small embedding model.

```bash
git clone https://github.com/quietalpha-io/secure-rag-demo.git
cd secure-rag-demo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python scripts/ingest_sample.py
```

Create tokens for two demo users. Each command prints a token, shown once, and an entry for `RAG_TOKENS`:

```bash
python -m app.auth alice@acme.com   # public documents only
python -m app.auth dave@acme.com    # everything
```

Put both entries in `.env`, separated by a comma, and keep the tokens in your shell:

```bash
export ALICE=...
export DAVE=...
uvicorn app.main:app
```

## Try it

Ask the same question as two people:

```bash
curl -s localhost:8000/query -H "Authorization: Bearer $DAVE" -H 'Content-Type: application/json' \
  -d '{"query": "What acquisition targets did the board discuss?"}'

curl -s localhost:8000/query -H "Authorization: Bearer $ALICE" -H 'Content-Type: application/json' \
  -d '{"query": "What acquisition targets did the board discuss?"}'
```

Dave gets the board minutes with citations. Alice gets `"abstained": true`.

Now have Alice claim a higher level. The request is refused with a 422 error:

```bash
curl -s localhost:8000/query -H "Authorization: Bearer $ALICE" -H 'Content-Type: application/json' \
  -d '{"query": "What acquisition targets did the board discuss?", "user_access_level": "confidential"}'
```

Interactive API docs are at http://localhost:8000/docs.

**Model-written answers are optional.** By default, answers are extracts from the documents and nothing leaves your machine. To have an OpenAI model write them, set both `OPENAI_API_KEY` and `OPENAI_MODEL` in `.env`.

## Tests

```bash
python -m pytest
python evals/run_evals.py
```

The evals load the sample documents into a temporary database and send ten cases through the real API. They cover access, declining, citations and personal data. CI runs both on every pull request.

## Limitations

- **Static tokens.** They do not expire. Use an identity provider in production.
- **Redaction uses patterns.** It finds common UK formats, such as emails, phone numbers, postcodes, and NHS and National Insurance numbers. It does not find names or unusual formats.
- **Document text can carry instructions.** If you turn on a model, it is told to ignore instructions inside documents. That is a request, not a guarantee, and the evals do not test it.
- **The threshold suits this corpus.** Recheck it with your own documents. See [architecture](docs/architecture.md#abstention-design).
- **Search reads every permitted chunk.** That is fine for a demo and slow for millions of documents.
- **The fallback embedder is for tests.** Without `sentence-transformers`, matching is too weak to use, and the evals will not pass.
- **Not included:** rate limiting, an audit log and secrets management. [agentic-ai-harness](https://github.com/quietalpha-io/agentic-ai-harness) shows one approach to the first two.

More detail is in [docs/architecture.md](docs/architecture.md).

## Licence

MIT. See [LICENSE](LICENSE).
