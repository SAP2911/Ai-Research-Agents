"""Web search & page-reading tools used by the research agent."""

import os
import httpx
from bs4 import BeautifulSoup
from tavily import TavilyClient

# ── Tavily search client ────────────────────────────────────────────────────
_tavily: TavilyClient | None = None


def _get_tavily() -> TavilyClient:
    """Lazy-initialise the Tavily client so import doesn't crash without key."""
    global _tavily
    if _tavily is None:
        api_key = os.environ.get("TAVILY_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "TAVILY_API_KEY is not set. Add it to your .env file."
            )
        _tavily = TavilyClient(api_key=api_key)
    return _tavily


# ── Public tools ─────────────────────────────────────────────────────────────
def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search the web via Tavily. Returns list of {title, url, snippet}."""
    client = _get_tavily()
    results = client.search(
        query=query,
        max_results=max_results,
        include_raw_content=False,
    )
    return [
        {"title": r["title"], "url": r["url"], "snippet": r["content"]}
        for r in results.get("results", [])
    ]


def read_page(url: str, max_chars: int = 6000) -> str:
    """Fetch a URL and return clean text (noise-stripped).

    Uses httpx for fast async-friendly HTTP and BeautifulSoup for parsing.
    Returns at most *max_chars* characters to keep LLM context manageable.
    """
    try:
        resp = httpx.get(
            url,
            timeout=15,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (ResearchAgent/1.0)"},
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Strip noisy elements
        for tag in soup(["script", "style", "nav", "footer", "header",
                         "aside", "form", "iframe", "noscript"]):
            tag.decompose()

        text = " ".join(soup.get_text(separator=" ").split())
        return text[:max_chars]
    except Exception as exc:
        return f"[Failed to read page: {exc}]"
