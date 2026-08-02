"""
Tests the retrieve_node in isolation. We mock the Chroma vector store rather
than hitting a real embedding model + persisted DB - that keeps CI fast and
network-independent (no downloading all-MiniLM-L6-v2 on every push). The
eval/ script (step 5, next file) is where we test *actual* retrieval quality
against the real embedding model - different job, different tool.
"""
from unittest.mock import MagicMock, patch

from langchain.docstore.document import Document

from agents.nodes import retrieve_node


@patch("agents.nodes._get_vectordb")
def test_retrieve_node_returns_docs_and_context(mock_get_vectordb):
    mock_vectordb = MagicMock()
    mock_vectordb.similarity_search_with_relevance_scores.return_value = [
        (
            Document(
                page_content="Either party may terminate this Agreement with 30 days notice.",
                metadata={"filename": "nda_sample.txt", "chunk_index": 2},
            ),
            0.87,
        ),
        (
            Document(
                page_content="This NDA remains in effect for 2 years post-termination.",
                metadata={"filename": "nda_sample.txt", "chunk_index": 3},
            ),
            0.71,
        ),
    ]
    mock_get_vectordb.return_value = mock_vectordb

    state = {"query": "How can this NDA be terminated?"}
    result = retrieve_node(state, k=2)

    assert len(result["retrieved_docs"]) == 2
    assert result["retrieved_docs"][0]["score"] == 0.87
    assert "30 days notice" in result["context"]
    assert "nda_sample.txt" in result["context"]
    mock_vectordb.similarity_search_with_relevance_scores.assert_called_once_with(
        "How can this NDA be terminated?", k=2
    )


@patch("agents.nodes._get_vectordb")
def test_retrieve_node_handles_empty_results(mock_get_vectordb):
    mock_vectordb = MagicMock()
    mock_vectordb.similarity_search_with_relevance_scores.return_value = []
    mock_get_vectordb.return_value = mock_vectordb

    state = {"query": "irrelevant query about spaceships"}
    result = retrieve_node(state, k=4)

    assert result["retrieved_docs"] == []
    assert "No relevant clauses found" in result["context"]
