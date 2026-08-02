import uuid
from datetime import datetime

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from app.db import Base


def _uuid() -> str:
    return str(uuid.uuid4())


class DocumentMetadata(Base):
    """
    One row per ingested source document. Deliberately NOT storing chunk text
    or embeddings here - that's ChromaDB's job. Postgres holds the
    structured, queryable stuff: what documents exist, when, how many pages.
    """
    __tablename__ = "document_metadata"

    doc_id = Column(String, primary_key=True)  # matches Chroma metadata doc_id
    filename = Column(String, nullable=False)
    page_count = Column(Integer, default=1)
    ingested_at = Column(DateTime, default=datetime.utcnow)


class SessionRecord(Base):
    """A conversation session - groups related queries together."""
    __tablename__ = "sessions"

    session_id = Column(String, primary_key=True, default=_uuid)
    created_at = Column(DateTime, default=datetime.utcnow)

    queries = relationship("QueryLog", back_populates="session")


class QueryLog(Base):
    """
    One row per query handled by the agent. This is what you'd show a
    compliance officer to prove the system is auditable: every question,
    every answer, every confidence score, timestamped.
    """
    __tablename__ = "query_logs"

    id = Column(String, primary_key=True, default=_uuid)
    session_id = Column(String, ForeignKey("sessions.session_id"), nullable=True)

    query_text = Column(Text, nullable=False)
    intent = Column(String)          # "question" | "drafting"
    response_text = Column(Text)
    confidence_score = Column(Float)
    low_confidence_flag = Column(Integer, default=0)  # 0/1 as int for simple filtering
    cache_hit = Column(Integer, default=0)

    created_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("SessionRecord", back_populates="queries")
