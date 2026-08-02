# LexAssist AI

A RAG-based legal document assistant. Answers questions about contracts,
prenups, and NDAs, and drafts clause suggestions grounded in your existing
document set. It is **not** a lawyer, does not give legal advice, and says
so on every response.

## The one-paragraph pitch

You upload contracts. They get PII-redacted, chunked, embedded, and stored
in a local vector DB. When someone asks a question or requests a drafted
clause, a 4-step LangGraph agent classifies intent, retrieves relevant
clauses, generates a grounded answer, and self-checks its own confidence
before returning it — flagging anything that isn't well-supported by the
retrieved text. Two API surfaces (REST + GraphQL) share one pipeline.
Redis caches repeat queries. Postgres logs every query for auditability.

## Architecture

```
                     ┌─────────────────────────────┐
   PDFs/TXT   ──────►│  ingestion/                 │
                     │  loader → redact → chunk →  │──────► ChromaDB
                     │  embed (all-MiniLM-L6-v2)   │        (vectors)
                     └─────────────────────────────┘
                                  │
                                  ▼ (doc metadata only, not vectors)
                            PostgreSQL

   User query
       │
       ▼
┌──────────────┐   REST (/query)      ┌───────────────────┐
│ FastAPI/      │ ───────────────────►│                    │
│ Strawberry    │   GraphQL (/graphql)│  app/pipeline.py   │
│ (auth + API)  │◄─────────────────── │  (ONE shared path) │
└──────────────┘                      └─────────┬──────────┘
                                                  │
                              ┌───────────────────┼───────────────────┐
                              ▼                   ▼                   ▼
                        Redis cache        LangGraph agent      Postgres
                        (exact-match)      classify→retrieve→   (query_logs)
                                           generate→self_check
```

## Why these specific decisions (the stuff an interviewer will actually probe)

**Why LangGraph instead of a single LangChain chain?**
Because "classify intent → retrieve → generate → self-check" is a
*pipeline with distinct, testable stages*, not one blob of prompt
engineering. Each node in `agents/nodes.py` is independently unit-testable
(see `tests/test_retrieval.py` — it mocks the vector store and tests
`retrieve_node` in complete isolation from the LLM). A single mega-chain
can't be tested that granularly.

**Why is the graph linear instead of branching?**
Because the only conditional logic that matters — "is this answer
low-confidence, and if so, warn the user" — happens *inside*
`self_check_node`, not as a fork in the graph. I didn't build branching
edges just to look more sophisticated on a diagram. Simpler graph, same
capability, easier to debug.

**Why regex-first for PII redaction, not a heavy NER pipeline by default?**
Structured PII (SSNs, EINs, account numbers, phone numbers, emails) is
exactly the kind of high-precision, low-recall-risk pattern regex is good
at. Names are genuinely hard for regex, so `redact.py` optionally uses
spaCy NER if it's installed, and **falls back honestly** to a conservative
heuristic if not — logging which method redacted names so you always know
the limitation you're operating under. A redaction tool that silently
under-performs is more dangerous than one that's upfront about it.

**Why does the self-check node short-circuit to confidence=0.0 when
retrieval is empty?**
Because asking an LLM "how confident are you in this answer" when there
was *no context at all* is asking it to grade its own hallucination. If
nothing was retrieved, the answer is definitionally unsupported — no LLM
call needed, and it's more reliable than trusting a model to self-report.

**Why is the Redis cache "exact-match" and not semantic similarity?**
Honest limitation, not hidden: `app/cache.py` hashes a normalized version
of the query text. "What's the termination clause?" and "How do I end this
agreement?" won't share a cache entry even though they mean the same
thing. True semantic caching (embed the query, cosine-similarity against
cached query embeddings, cache-hit above a threshold) is the natural next
step and is called out as a stretch improvement below — not faked here.

**Why does Postgres never store embeddings or chunk text?**
Because that's a job split, not a redundancy. ChromaDB is the semantic
search index; Postgres is the structured, queryable audit trail (what was
asked, when, by whom, how confident was the answer, was it a cache hit).
If you ever need to answer "how many low-confidence answers did we give
last week," that's a Postgres query, not a vector search.

**Why is REST and GraphQL not two implementations?**
`app/pipeline.py` is the single source of truth for "check cache → run
agent → log to Postgres." Both `app/main.py` and `app/graphql_schema.py`
call into it. I actually wrote this wrong on the first pass (duplicated
the logic in both files) and refactored it once I noticed — worth
mentioning in an interview, because catching your own duplication is a
better story than pretending you got it right the first time.

**Why is auth just an API key, not OAuth/JWT?**
Because that's what you asked for, and it's honestly what a lot of
internal legal tooling runs at the MVP stage. It is explicitly **not**
sufficient for a multi-tenant public product — no rate limiting, no key
rotation, no scopes. Say that limitation out loud if asked; it shows you
know the difference between "works" and "production-grade."

## Project structure

```
lexassist-ai/
├── app/                  # FastAPI + GraphQL + auth + cache + Postgres models
│   ├── main.py           # REST endpoints
│   ├── graphql_schema.py # GraphQL schema (thin wrapper over pipeline.py)
│   ├── pipeline.py       # SHARED query logic - REST and GraphQL both call this
│   ├── auth.py           # API key middleware
│   ├── cache.py          # Redis caching
│   ├── db.py, models.py  # Postgres (SQLAlchemy)
│   ├── config.py         # pydantic-settings, reads .env
│   └── schemas.py        # Pydantic request/response models
├── agents/               # LangGraph pipeline
│   ├── graph.py          # Wires the 4 nodes together
│   ├── nodes.py          # classify_intent, retrieve, generate, self_check
│   └── prompts.py        # LangChain prompt templates
├── ingestion/            # Document pipeline
│   ├── loader.py         # PDF/txt extraction
│   ├── redact.py         # PII redaction (regex + optional spaCy)
│   └── ingest.py         # Orchestrates load → redact → chunk → embed → store
├── eval/                 # Retrieval quality measurement
│   ├── eval_queries.json # 10 hand-labeled test queries
│   └── eval_retrieval.py # Precision@k / Hit Rate@k report
├── tests/                # pytest suite (redaction, retrieval, API)
├── data/sample_docs/     # 4 synthetic sample docs (NDA, prenup, service, employment)
├── .github/workflows/ci.yml
├── Dockerfile / docker-compose.yml
└── requirements.txt
```

## Running it

### Locally (no Docker)

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in ANTHROPIC_API_KEY, point DATABASE_URL/REDIS_URL
                        # at local instances or use docker-compose for those two

# Ingest the sample docs (or your own PDFs/txt dropped into data/sample_docs/)
python -m ingestion.ingest --source data/sample_docs --persist data/chroma_db

# Run the API
uvicorn app.main:app --reload
```

Then hit it:

```bash
curl -X POST http://localhost:8000/query \
  -H "X-API-Key: dev-local-api-key" \
  -H "Content-Type: application/json" \
  -d '{"query": "How can either party terminate this agreement?"}'
```

Or GraphQL, at `http://localhost:8000/graphql` (GraphiQL playground included):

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

(Note: same `X-API-Key` header required for GraphQL too — it's not a
backdoor around auth.)

### With Docker

```bash
cp .env.example .env   # set ANTHROPIC_API_KEY at minimum
docker compose up --build
# in another terminal, ingest once the app container is healthy:
docker compose exec app python -m ingestion.ingest
```

## Running the eval

```bash
python -m eval.eval_retrieval
```

Reports **Precision@k** and **Hit Rate@k** across 10 hand-labeled queries
(see `eval/eval_queries.json`). Relevance labels are manually assigned, not
LLM-judged — deliberately, since having an LLM grade its own retrieval is
weaker evidence than a human saying "yes, that document is actually
relevant to that question."

Update `eval_queries.json`'s `relevant_doc_ids` if you swap in your own
sample documents (doc_id = filename without extension).

## Tests + CI

```bash
ruff check .
pytest tests/ -v
```

GitHub Actions (`.github/workflows/ci.yml`) runs both on every push, against
**real** Postgres and Redis service containers (not mocked) — because the
FastAPI app's startup lifespan actually connects to Postgres to create
tables, and faking that with just env vars would make CI pass while the
real app crashes on boot.

## Known limitations (say these before someone else finds them)

- **Cache is exact-match, not semantic.** Similar-but-differently-worded
  queries won't hit the cache.
- **API key auth only.** No rate limiting, no key scopes, no rotation —
  fine for internal tooling, not for a public multi-tenant product.
- **Name redaction has two tiers.** spaCy NER if installed, a conservative
  regex heuristic if not. Neither is perfect; the tool tells you which one
  ran so you know what you're trusting.
- **HTTP ingestion endpoint (`/ingest`) is for small batches only.**
  Anything beyond a handful of documents should go through the offline
  `python -m ingestion.ingest` script — embedding hundreds of PDFs inside
  an HTTP request timeout window is a bad idea.
- **No AWS deployment guide included.** I'm not going to write deployment
  steps I haven't actually run and verified — that's how "guides" rot into
  garbage the first time someone follows them. If you deploy this to
  EC2/Lambda yourself, the Dockerfile is the right starting point either
  way (EC2: run it directly; Lambda: wrap `app.main:app` with Mangum and
  adjust the handler — but test that path yourself before trusting it).

## What I'd build next

1. Semantic query caching (embed queries, similarity threshold before
   treating something as a cache hit)
2. Per-session conversation memory in the LangGraph state (right now each
   query is independent — no follow-up-question context)
3. Structured clause extraction (turn each contract into a normalized
   JSON schema of clause type → text, instead of raw chunks) for more
   precise retrieval on specific clause types
4. Real rate limiting and per-client API keys instead of one shared key
