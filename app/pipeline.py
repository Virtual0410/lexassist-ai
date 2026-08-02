"""
The ONE place that calls the agent graph, checks cache, and logs to Postgres.
Both app/main.py (REST) and app/graphql_schema.py (GraphQL) call into this -
neither reimplements it. This is the fix for the classic "REST and GraphQL
answers slowly drift apart" bug.
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from agents.graph import run_agent
from app.cache import get_cached_response, set_cached_response
from app.models import QueryLog, SessionRecord


def execute_query(query_text: str, db: Session, session_id: str | None = None) -> dict:
    cached = get_cached_response(query_text)
    if cached:
        _log_query(db, query_text, cached, cache_hit=True, session_id=session_id)
        return {**cached, "cache_hit": True}

    state = run_agent(query_text)
    sources = sorted(
        {d["metadata"].get("filename", "unknown") for d in state.get("retrieved_docs", [])}
    )
    payload = {
        "query": query_text,
        "intent": state.get("intent", "question"),
        "response": state.get("response", ""),
        "confidence": state.get("confidence", 0.0),
        "low_confidence": state.get("low_confidence", True),
        "sources": sources,
    }
    set_cached_response(query_text, payload)
    _log_query(db, query_text, payload, cache_hit=False, session_id=session_id)

    return {**payload, "cache_hit": False}


def _log_query(
    db: Session, query_text: str, payload: dict, cache_hit: bool, session_id: str | None
) -> None:
    if session_id and not db.get(SessionRecord, session_id):
        db.add(SessionRecord(session_id=session_id))

    db.add(
        QueryLog(
            session_id=session_id,
            query_text=query_text,
            intent=payload["intent"],
            response_text=payload["response"],
            confidence_score=payload["confidence"],
            low_confidence_flag=int(payload["low_confidence"]),
            cache_hit=int(cache_hit),
        )
    )
    db.commit()
