"""Graph nodes — one function per step in the research loop.

Each node receives the full ResearchState and returns a (partial) update dict.
LangGraph merges the returned dict into the state automatically.
"""

import json
import re
import time

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from rich.console import Console

from .state import ResearchState
from .tools import read_page, web_search

console = Console()

# Lazy LLM initialisation — avoids crash on import when key is not yet set
_llm: ChatOpenAI | None = None


def _get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model="gpt-4o", temperature=0)
    return _llm


# ── helpers ──────────────────────────────────────────────────────────────────
def _parse_json(text: str):
    """Best-effort JSON extraction — handles LLM markdown fences."""
    # Strip ```json ... ``` wrappers if present
    cleaned = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`")
    return json.loads(cleaned)


# ── 1. Planner ───────────────────────────────────────────────────────────────
def planner(state: ResearchState) -> dict:
    """Break the user query into 3-5 focused sub-questions."""
    t0 = time.time()
    console.print("\n[bold cyan]▶ Planner[/bold cyan] — decomposing query …")

    prompt = (
        "You are a research planner. Break this query into 3-5 specific "
        "sub-questions that together would answer it comprehensively.\n"
        "Return ONLY a JSON array of strings. No markdown, no explanation.\n\n"
        f"Query: {state['query']}"
    )
    resp = _get_llm().invoke([HumanMessage(content=prompt)])

    try:
        sub_questions = _parse_json(resp.content)
    except json.JSONDecodeError:
        # Fallback: ask the LLM again with stricter instructions
        console.print("  [yellow]⚠ JSON parse failed, retrying …[/yellow]")
        retry_prompt = (
            "The previous response was not valid JSON. "
            "Return ONLY a JSON array of strings, nothing else.\n\n"
            f"Query: {state['query']}"
        )
        resp = _get_llm().invoke([HumanMessage(content=retry_prompt)])
        sub_questions = _parse_json(resp.content)

    console.print(f"  [dim]Sub-questions ({len(sub_questions)}):[/dim]")
    for i, q in enumerate(sub_questions, 1):
        console.print(f"    {i}. {q}")
    console.print(f"  [dim]⏱ {time.time() - t0:.1f}s[/dim]")

    return {
        "sub_questions": sub_questions,
        "iterations": 0,
        "search_results": [],
        "sufficient": False,
    }


# ── 2. Searcher ──────────────────────────────────────────────────────────────
def searcher(state: ResearchState) -> dict:
    """Run web search + page read for each sub-question (or gap question)."""
    t0 = time.time()
    console.print("\n[bold cyan]▶ Searcher[/bold cyan] — querying the web …")

    all_results: list[dict] = list(state.get("search_results", []))
    seen_urls: set[str] = {r["url"] for r in all_results}

    # On later iterations, only search for gaps identified by the reflector
    questions = state.get("gap_questions") or state.get("sub_questions", [])

    for q in questions:
        console.print(f"  [dim]🔍 Searching: {q[:80]}[/dim]")
        hits = web_search(q, max_results=3)
        for hit in hits:
            if hit["url"] in seen_urls:
                continue
            console.print(f"    → {hit['title'][:70]}")
            hit["full_text"] = read_page(hit["url"])
            all_results.append(hit)
            seen_urls.add(hit["url"])

    console.print(
        f"  [dim]Total sources: {len(all_results)} · ⏱ {time.time() - t0:.1f}s[/dim]"
    )
    return {"search_results": all_results}


# ── 3. Reflector ─────────────────────────────────────────────────────────────
def reflector(state: ResearchState) -> dict:
    """Evaluate whether gathered sources are sufficient or identify gaps."""
    t0 = time.time()
    iteration = state.get("iterations", 0) + 1
    console.print(
        f"\n[bold cyan]▶ Reflector[/bold cyan] — iteration {iteration} …"
    )

    snippets = "\n\n".join(
        f"SOURCE: {r['url']}\n{r['snippet']}"
        for r in state.get("search_results", [])
    )

    prompt = (
        "You are evaluating research completeness.\n\n"
        f"Original query: {state['query']}\n"
        f"Sub-questions to answer: {state.get('sub_questions', [])}\n\n"
        f"Collected information:\n{snippets}\n\n"
        "Reply with JSON (no markdown fences):\n"
        '{\n'
        '  "sufficient": true or false,\n'
        '  "reason": "one sentence explaining your decision",\n'
        '  "gap_questions": ["question if not sufficient", ...]\n'
        '}'
    )
    resp = _get_llm().invoke([HumanMessage(content=prompt)])

    try:
        result = _parse_json(resp.content)
    except json.JSONDecodeError:
        console.print("  [yellow]⚠ JSON parse failed, treating as sufficient[/yellow]")
        result = {"sufficient": True, "reason": "parse error fallback", "gap_questions": []}

    is_sufficient = result.get("sufficient", False)
    console.print(
        f"  Sufficient: {'✅' if is_sufficient else '❌'}  — {result.get('reason', '')}"
    )
    if not is_sufficient and result.get("gap_questions"):
        console.print("  Gaps identified:")
        for gq in result["gap_questions"]:
            console.print(f"    • {gq}")
    console.print(f"  [dim]⏱ {time.time() - t0:.1f}s[/dim]")

    return {
        "sufficient": is_sufficient,
        "gap_questions": result.get("gap_questions", []),
        "iterations": iteration,
    }


# ── 4. Synthesiser ───────────────────────────────────────────────────────────
def synthesiser(state: ResearchState) -> dict:
    """Produce a structured Markdown report with inline citations."""
    t0 = time.time()
    console.print("\n[bold cyan]▶ Synthesiser[/bold cyan] — writing report …")

    full_context = "\n\n".join(
        f"### Source [{i}]: {r['title']}\nURL: {r['url']}\n{r.get('full_text', r.get('snippet', ''))}"
        for i, r in enumerate(state.get("search_results", []), 1)
    )

    prompt = (
        "You are an expert research analyst. Write a comprehensive, "
        "well-structured report answering this query:\n\n"
        f"QUERY: {state['query']}\n\n"
        "Use ONLY the sources below. Cite inline like [1], [2] etc.\n"
        "End with a ## Sources section listing all URLs used.\n\n"
        f"SOURCES:\n{full_context}\n\n"
        "Format: Markdown. Use ## headings, bullet points where appropriate.\n"
        "Aim for 600-1200 words. Be factual and precise."
    )
    resp = _get_llm().invoke([HumanMessage(content=prompt)])

    sources = [r["url"] for r in state.get("search_results", [])]
    console.print(f"  [green]✓ Report generated ({len(resp.content)} chars)[/green]")
    console.print(f"  [dim]⏱ {time.time() - t0:.1f}s[/dim]")

    return {"report": resp.content, "sources": sources}
