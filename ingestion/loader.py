"""
Loads raw text out of sample_docs/. Supports .pdf and .txt because that's
what real contract libraries look like in practice - scanned/exported PDFs
and plain text exports from e-signature tools.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class RawDocument:
    doc_id: str          # filename stem, used as stable ID across Chroma + Postgres
    filename: str
    text: str
    page_count: int = 1


def _load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_documents(directory: str | Path) -> list[RawDocument]:
    """
    Walk `directory`, load every .pdf/.txt file, return raw (unredacted!) text.
    Caller is responsible for running this through redact.py before embedding.
    """
    directory = Path(directory)
    docs: list[RawDocument] = []

    for path in sorted(directory.iterdir()):
        if path.suffix.lower() == ".pdf":
            text = _load_pdf(path)
            page_count = len(PdfReader(str(path)).pages)
        elif path.suffix.lower() == ".txt":
            text = _load_txt(path)
            page_count = 1
        else:
            continue  # skip .gitkeep and anything else

        if not text.strip():
            continue

        docs.append(
            RawDocument(
                doc_id=path.stem,
                filename=path.name,
                text=text,
                page_count=page_count,
            )
        )

    return docs
