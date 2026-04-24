"""CLI entrypoint for the research agent.

Usage:
    python main.py "What are the latest advances in AI agents?"
    python main.py                     # uses a default demo query
"""

import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

# Load .env BEFORE any agent imports (they read env vars at init time)
load_dotenv()

from agent.graph import build_graph  # noqa: E402

console = Console()


def _sanitise_filename(text: str, max_len: int = 60) -> str:
    """Turn a query string into a safe filename slug."""
    slug = re.sub(r"[^\w\s-]", "", text.lower().strip())
    slug = re.sub(r"[\s_]+", "_", slug)
    return slug[:max_len]


def run(query: str) -> str:
    """Run the research pipeline and return the report."""
    console.print(
        Panel(
            f"[bold]Research Agent[/bold]\n[italic]{query}[/italic]",
            border_style="cyan",
        )
    )

    graph = build_graph()
    final_state = graph.invoke({"query": query})

    report: str = final_state.get("report", "⚠ No report generated.")

    # ── Pretty-print report ──────────────────────────────────────────────
    console.print("\n")
    console.print(Panel(Markdown(report), title="Research Report", border_style="green"))

    # ── Save to file ─────────────────────────────────────────────────────
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    filename = _sanitise_filename(query) + ".md"
    out_path = out_dir / filename
    out_path.write_text(report, encoding="utf-8")
    console.print(f"\n[green]✓ Report saved to {out_path}[/green]")

    return report


def main():
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = console.input("[bold cyan]Enter your research query:[/bold cyan] ")
        if not query.strip():
            query = "What are the latest advances in RAG for production LLM systems?"
            console.print(f"[dim]Using default query: {query}[/dim]")

    run(query)


if __name__ == "__main__":
    main()
