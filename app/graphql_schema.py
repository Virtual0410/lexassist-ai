"""
GraphQL is a thin wrapper, NOT a parallel implementation. It calls the same
agent graph + cache + logging path that /query uses in main.py. If you ever
catch yourself writing agent logic twice (once for REST, once for GraphQL),
that's a bug waiting to happen - one code path, two transports.
"""
import strawberry

from app.db import SessionLocal
from app.pipeline import execute_query


@strawberry.type
class QueryResult:
    query: str
    intent: str
    response: str
    confidence: float
    low_confidence: bool
    cache_hit: bool
    sources: list[str]


@strawberry.type
class Query:
    @strawberry.field
    def ask(self, query: str, session_id: str | None = None) -> QueryResult:
        db = SessionLocal()
        try:
            result = execute_query(query, db, session_id=session_id)
        finally:
            db.close()
        return QueryResult(**result)


schema = strawberry.Schema(query=Query)
