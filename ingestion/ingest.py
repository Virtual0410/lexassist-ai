"""
Ingestion entrypoint. Run as a script:

    python -m ingestion.ingest --source data/sample_docs --persist data/chroma_db

Pipeline: load -> redact -> chunk -> embed -> store (Chroma) + log metadata (Postgres).

Why chunk *after* redaction, not before: redaction regexes rely on some
surrounding context (e.g. "SSN: 123-45-6789") that chunking could split
across boundaries. Redact the full document text first, then chunk the
clean version.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from ingestion.loader import load_documents
from ingestion.redact import redact_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_chunks(source_dir: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[Document]:
    raw_docs = load_documents(source_dir)
    logger.info("Loaded %d raw documents from %s", len(raw_docs), source_dir)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []
    for raw in raw_docs:
        redaction = redact_text(raw.text)
        if redaction.counts:
            logger.info(
                "Redacted %s in %s (names via: %s)",
                redaction.counts, raw.filename, redaction.names_redacted_by,
            )

        chunks = splitter.split_text(redaction.text)
        for i, chunk in enumerate(chunks):
            all_chunks.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "doc_id": raw.doc_id,
                        "filename": raw.filename,
                        "chunk_index": i,
                        "page_count": raw.page_count,
                    },
                )
            )
    logger.info("Produced %d chunks from %d documents", len(all_chunks), len(raw_docs))
    return all_chunks


def embed_and_store(chunks: list[Document], persist_dir: str) -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="legal_clauses",
    )
    vectordb.persist()
    logger.info("Persisted %d chunks to Chroma at %s", len(chunks), persist_dir)
    return vectordb


def log_document_metadata(chunks: list[Document]) -> None:
    """
    Write one row per source document into Postgres (not per chunk - that's
    what Chroma is for). This is deliberately decoupled: if Postgres is down,
    ingestion into the vector store still succeeds, and you can backfill
    metadata later. Import is local so this module doesn't hard-fail without
    a DB connection during quick local testing.
    """
    try:
        from app.db import SessionLocal
        from app.models import DocumentMetadata
    except Exception as e:  # pragma: no cover - degraded mode is intentional
        logger.warning("Skipping Postgres metadata logging (DB unavailable): %s", e)
        return

    seen_doc_ids = set()
    session = SessionLocal()
    try:
        for chunk in chunks:
            doc_id = chunk.metadata["doc_id"]
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)

            existing = session.get(DocumentMetadata, doc_id)
            if existing:
                continue

            session.add(
                DocumentMetadata(
                    doc_id=doc_id,
                    filename=chunk.metadata["filename"],
                    page_count=chunk.metadata["page_count"],
                )
            )
        session.commit()
        logger.info("Logged metadata for %d documents to Postgres", len(seen_doc_ids))
    finally:
        session.close()


def main():
    parser = argparse.ArgumentParser(description="Ingest legal documents into ChromaDB")
    parser.add_argument("--source", default="data/sample_docs")
    parser.add_argument("--persist", default="data/chroma_db")
    args = parser.parse_args()

    Path(args.persist).mkdir(parents=True, exist_ok=True)

    chunks = build_chunks(args.source)
    if not chunks:
        logger.warning("No documents found in %s - nothing to ingest.", args.source)
        return

    embed_and_store(chunks, args.persist)
    log_document_metadata(chunks)


if __name__ == "__main__":
    main()
