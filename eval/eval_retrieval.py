"""
Retrieval quality evaluation. Run after ingestion:

    python -m eval.eval_retrieval

For each query in eval_queries.json, we retrieve the top-k chunks and check
whether their source doc_id is in the labeled "relevant_doc_ids" set. This is
a manual-relevance-labeling approach, not automatic - someone (you) decided
which documents are actually relevant to each query. That's a deliberate,
honest choice: automatic relevance scoring (e.g. using an LLM to judge
relevance) introduces its own noise, and for a portfolio project, a small
hand-labeled eval set is more defensible than "I had the LLM grade its own
homework."

Metrics reported:
- Precision@k: of the top-k retrieved chunks, what fraction come from a
  labeled-relevant document?
- Hit Rate@k: did AT LEAST ONE relevant document appear in the top-k?
  (Precision@k can look bad even when retrieval "worked" - e.g. k=4 but
  only 1 relevant doc exists - so we report both.)

IMPORTANT: update eval_queries.json's relevant_doc_ids to match the actual
filenames (minus extension) of the sample documents you ingest. The doc_ids
shipped here (nda_sample, prenup_sample, service_agreement_sample,
employment_agreement_sample) are placeholders matching this project's
suggested sample doc naming convention - rename your files to match, or
edit the JSON.
"""
from __future__ import annotations

import json
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from app.config import settings

EVAL_QUERIES_PATH = Path(__file__).parent / "eval_queries.json"


def load_eval_queries() -> list[dict]:
    return json.loads(EVAL_QUERIES_PATH.read_text())


def run_eval(k: int = 4) -> dict:
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    vectordb = Chroma(
        persist_directory=settings.chroma_persist_dir,
        embedding_function=embeddings,
        collection_name="legal_clauses",
    )

    queries = load_eval_queries()
    per_query_results = []
    precisions = []
    hits = []

    for item in queries:
        results = vectordb.similarity_search(item["query"], k=k)
        retrieved_doc_ids = [doc.metadata.get("doc_id", "") for doc in results]

        relevant_set = set(item["relevant_doc_ids"])
        relevant_retrieved = [d for d in retrieved_doc_ids if d in relevant_set]

        precision = len(relevant_retrieved) / k if k else 0.0
        hit = 1.0 if relevant_retrieved else 0.0

        precisions.append(precision)
        hits.append(hit)

        per_query_results.append(
            {
                "query": item["query"],
                "expected_relevant": item["relevant_doc_ids"],
                "retrieved_doc_ids": retrieved_doc_ids,
                "precision_at_k": round(precision, 2),
                "hit": bool(hit),
            }
        )

    summary = {
        "k": k,
        "num_queries": len(queries),
        "mean_precision_at_k": round(sum(precisions) / len(precisions), 3) if precisions else 0.0,
        "hit_rate_at_k": round(sum(hits) / len(hits), 3) if hits else 0.0,
        "per_query": per_query_results,
    }
    return summary


def print_report(summary: dict) -> None:
    print(f"\n=== Retrieval Eval Report (k={summary['k']}) ===")
    print(f"Queries evaluated:  {summary['num_queries']}")
    print(f"Mean Precision@{summary['k']}: {summary['mean_precision_at_k']}")
    print(f"Hit Rate@{summary['k']}:       {summary['hit_rate_at_k']}\n")

    for r in summary["per_query"]:
        status = "✅ HIT" if r["hit"] else "❌ MISS"
        print(f"[{status}] P@k={r['precision_at_k']}  \"{r['query']}\"")
        print(f"    expected: {r['expected_relevant']}")
        print(f"    got:      {r['retrieved_doc_ids']}\n")


if __name__ == "__main__":
    summary = run_eval()
    print_report(summary)
