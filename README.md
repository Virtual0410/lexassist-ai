# LexAssist AI

A RAG-based legal document assistant that answers questions about contracts, prenups, and NDAs, and drafts clause suggestions grounded in your document set.

> Not a substitute for legal advice. Every response includes a disclaimer and recommends attorney review.

## Features

- **LangGraph agent pipeline** — classifies intent (question vs. drafting), retrieves relevant clauses, generates a grounded answer, and self-checks confidence before returning it
- **RAG retrieval** via LangChain + ChromaDB, embeddings from `sentence-transformers/all-MiniLM-L6-v2`
- **PII redaction** before ingestion (SSNs, emails, phone numbers, account numbers, names)
- **REST + GraphQL** APIs (FastAPI + Strawberry) backed by one shared query pipeline
- **Redis caching** for repeated queries
- **PostgreSQL** for query logs, session history, and document metadata
- **Evaluation script** measuring retrieval quality (Precision@k, Hit Rate@k)
- **Full test suite + CI** via pytest, ruff, and GitHub Actions

## Architecture

```
PDFs/TXT → ingestion (load → redact → chunk → embed) → ChromaDB
                                                       ↘ Postgres (metadata)

User query → FastAPI / GraphQL → app/pipeline.py → Redis cache check
                                                   → LangGraph agent
                                                     (classify → retrieve → generate → self-check)
                                                   → Postgres (query_logs)
```

## Project Structure

```
lexassist-ai/
├── app/                  # FastAPI + GraphQL + auth + cache + Postgres models
├── agents/               # LangGraph pipeline (nodes, prompts, graph wiring)
├── ingestion/            # PDF/txt loading, PII redaction, chunk + embed + store
├── eval/                 # Retrieval quality evaluation
├── tests/                # pytest suite
├── data/sample_docs/     # Sample legal documents
├── .github/workflows/ci.yml
├── Dockerfile / docker-compose.yml
└── requirements.txt
```

## Setup

### Local

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set ANTHROPIC_API_KEY, DATABASE_URL, REDIS_URL

python -m ingestion.ingest --source data/sample_docs --persist data/chroma_db
uvicorn app.main:app --reload
```

### Docker

```bash
cp .env.example .env   # set ANTHROPIC_API_KEY at minimum
docker compose up --build
docker compose exec app python -m ingestion.ingest
```

## Usage

**REST**

```bash
curl -X POST http://localhost:8000/query \
  -H "X-API-Key: dev-local-api-key" \
  -H "Content-Type: application/json" \
  -d '{"query": "How can either party terminate this agreement?"}'
```

**GraphQL** — `http://localhost:8000/graphql` (same `X-API-Key` header required)

```graphql
query {
  ask(query: "What is the non-compete duration?") {
    intent
    response
    confidence
    lowConfidence
    sources
  }
}
```

## Testing & Evaluation

```bash
ruff check .
pytest tests/ -v
python -m eval.eval_retrieval
```

## Tech Stack

Python 3.11 · LangGraph · LangChain · Hugging Face sentence-transformers · ChromaDB · FastAPI · Strawberry GraphQL · Redis · PostgreSQL · Docker · GitHub Actions

## License

MIT