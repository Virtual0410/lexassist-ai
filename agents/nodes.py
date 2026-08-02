"""
Each function here is one LangGraph node. They all take the shared
AgentState dict, do one job, and return a partial dict of updates -
that's the LangGraph contract: nodes are pure-ish functions over shared state.
"""
from __future__ import annotations

from typing import TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from agents.prompts import CLASSIFY_INTENT_PROMPT, GENERATE_ANSWER_PROMPT, SELF_CHECK_PROMPT
from app.config import settings


class AgentState(TypedDict, total=False):
    query: str
    intent: str                 # "question" | "drafting"
    retrieved_docs: list[dict]  # [{text, metadata, score}]
    context: str
    response: str
    confidence: float
    low_confidence: bool


def _get_llm(temperature: float = 0.0) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.llm_model,
        temperature=temperature,
        api_key=settings.anthropic_api_key,
    )


def _get_vectordb() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return Chroma(
        persist_directory=settings.chroma_persist_dir,
        embedding_function=embeddings,
        collection_name="legal_clauses",
    )


# --- Node 1: classify intent ---
def classify_intent_node(state: AgentState) -> dict:
    llm = _get_llm()
    chain = CLASSIFY_INTENT_PROMPT | llm
    result = chain.invoke({"query": state["query"]})
    intent = result.content.strip().lower()
    if intent not in ("question", "drafting"):
        intent = "question"  # safe default - never silently do nothing
    return {"intent": intent}


# --- Node 2: retrieve relevant clauses via RAG ---
def retrieve_node(state: AgentState, k: int | None = None) -> dict:
    vectordb = _get_vectordb()
    k = k or settings.retrieval_k
    results = vectordb.similarity_search_with_relevance_scores(state["query"], k=k)

    retrieved_docs = [
        {"text": doc.page_content, "metadata": doc.metadata, "score": score}
        for doc, score in results
    ]
    context = "\n\n---\n\n".join(
        f"[Source: {d['metadata'].get('filename', 'unknown')}, "
        f"chunk {d['metadata'].get('chunk_index', '?')}]\n{d['text']}"
        for d in retrieved_docs
    ) or "No relevant clauses found in the document store."

    return {"retrieved_docs": retrieved_docs, "context": context}


# --- Node 3: generate grounded response ---
def generate_node(state: AgentState) -> dict:
    llm = _get_llm(temperature=0.2)
    chain = GENERATE_ANSWER_PROMPT | llm
    result = chain.invoke(
        {"context": state["context"], "intent": state["intent"], "query": state["query"]}
    )
    return {"response": result.content}


# --- Node 4: self-check for low-confidence answers ---
def self_check_node(state: AgentState) -> dict:
    # If retrieval came back empty, don't even bother asking the LLM - it's
    # definitionally unsupported. Saves a call and is more reliable than
    # trusting an LLM to self-report "I made this up."
    if not state["retrieved_docs"]:
        return {"confidence": 0.0, "low_confidence": True}

    llm = _get_llm()
    chain = SELF_CHECK_PROMPT | llm
    result = chain.invoke({"context": state["context"], "answer": state["response"]})

    try:
        confidence = float(result.content.strip())
        confidence = max(0.0, min(1.0, confidence))
    except ValueError:
        confidence = 0.5  # LLM didn't return a clean number - treat as uncertain, not confident

    low_confidence = confidence < settings.low_confidence_threshold
    response = state["response"]
    if low_confidence:
        response += (
            "\n\n⚠️ Confidence flag: this answer may not be fully supported by the "
            "retrieved documents. Please verify against the original document or "
            "consult an attorney before relying on it."
        )

    return {"confidence": confidence, "low_confidence": low_confidence, "response": response}
