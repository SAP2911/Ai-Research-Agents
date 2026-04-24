"""Builds and compiles the LangGraph research agent graph.

Topology:
    plan → search → reflect ─┬─→ synthesise → END
                              └─→ search  (loop, max 3 iterations)
"""

from langgraph.graph import END, StateGraph

from .nodes import planner, reflector, searcher, synthesiser
from .state import ResearchState


def _should_continue(state: ResearchState) -> str:
    """Routing function: keep searching or move to synthesis."""
    if state.get("sufficient") or state.get("iterations", 0) >= 3:
        return "synthesise"
    return "search"


def build_graph():
    """Create and compile the research agent graph."""
    g = StateGraph(ResearchState)

    # Register nodes
    g.add_node("plan", planner)
    g.add_node("search", searcher)
    g.add_node("reflect", reflector)
    g.add_node("synthesise", synthesiser)

    # Wire edges
    g.set_entry_point("plan")
    g.add_edge("plan", "search")
    g.add_edge("search", "reflect")
    g.add_conditional_edges(
        "reflect",
        _should_continue,
        {"search": "search", "synthesise": "synthesise"},
    )
    g.add_edge("synthesise", END)

    return g.compile()
