from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None


class QueryResponse(BaseModel):
    query: str
    intent: str
    response: str
    confidence: float
    low_confidence: bool
    cache_hit: bool
    sources: list[str]


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_created: int
