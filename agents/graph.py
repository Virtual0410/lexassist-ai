"""
The graph itself. Linear pipeline on purpose:

    classify_intent -> retrieve -> generate -> self_check -> END

Note retrieval happens regardless of intent ("question" or "drafting") -
even a drafting request needs grounding in the existing document's style
and terms, otherwise you get generic boilerplate clauses that don't match
the contract they're supposed to slot into. Intent only changes the
generation PROMPT, not whether we retrieve.

Kept this linear rather than branching because the actual conditional logic
that matters (low confidence -> add warning) happens *inside* self_check_node,
not as a graph-level branch. Fewer moving parts, easier to reason about,
easier to test node-by-node.
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from agents.nodes import (
    AgentState,
    classify_intent_node,
    generate_node,
    retrieve_node,
    self_check_node,
)


def build_agent_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify_intent", classify_intent_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("self_check", self_check_node)

    graph.set_entry_point("classify_intent")
    graph.add_edge("classify_intent", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "self_check")
    graph.add_edge("self_check", END)

    return graph.compile()


# Compiled once, reused across requests (LangGraph compiled graphs are stateless/reentrant)
agent_app = build_agent_graph()


def run_agent(query: str) -> AgentState:
    initial_state: AgentState = {"query": query}
    final_state = agent_app.invoke(initial_state)
    return final_state
