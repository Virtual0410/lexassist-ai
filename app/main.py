from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from sqlalchemy.orm import Session
from strawberry.fastapi import GraphQLRouter

from app.auth import verify_api_key
from app.db import get_db, init_db
from app.graphql_schema import schema
from app.pipeline import execute_query
from app.schemas import IngestResponse, QueryRequest, QueryResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()  # create Postgres tables if they don't exist yet
    yield


app = FastAPI(
    title="LexAssist AI",
    description="RAG-based legal document assistant (contracts, prenups, NDAs).",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
def query(req: QueryRequest, db: Session = Depends(get_db)):
    result = execute_query(req.query, db, session_id=req.session_id)
    return QueryResponse(**result)


@app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(verify_api_key)])
def ingest(source_dir: str = "data/sample_docs", persist_dir: str = "data/chroma_db"):
    """
    Triggers ingestion via HTTP. For anything beyond demo-scale document
    volumes, run `python -m ingestion.ingest` as an offline batch job instead -
    embedding hundreds of PDFs inside an HTTP request is a timeout waiting
    to happen. This endpoint exists for convenience/small batches.
    """
    from ingestion.ingest import build_chunks, embed_and_store, log_document_metadata

    chunks = build_chunks(source_dir)
    if chunks:
        embed_and_store(chunks, persist_dir)
        log_document_metadata(chunks)

    doc_count = len({c.metadata["doc_id"] for c in chunks})
    return IngestResponse(documents_ingested=doc_count, chunks_created=len(chunks))


# --- GraphQL layer, same underlying pipeline, different transport ---
# Same auth dependency as REST - a second API surface with no auth would be
# a backdoor, not a feature.
graphql_router = GraphQLRouter(schema, dependencies=[Depends(verify_api_key)])
app.include_router(graphql_router, prefix="/graphql")
