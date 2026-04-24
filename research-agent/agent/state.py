"""LangGraph state schema for the research agent."""

from typing import TypedDict


class ResearchState(TypedDict, total=False):
    """Holds every piece of data the agent graph passes between nodes."""

    query: str                    # original user question
    sub_questions: list[str]      # planner-generated sub-questions
    gap_questions: list[str]      # reflector-identified knowledge gaps
    search_results: list[dict]    # [{url, title, snippet, full_text}]
    iterations: int               # how many search→reflect loops so far
    sufficient: bool              # does the reflector think we have enough?
    report: str                   # final synthesised markdown report
    sources: list[str]            # cited URLs
