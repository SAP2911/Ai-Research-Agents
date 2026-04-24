"""FastAPI web server for the research agent.

Endpoints:
    GET  /           → renders the demo UI
    POST /research   → SSE stream of node progress + final report
"""

import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

load_dotenv()

from agent.graph import build_graph  # noqa: E402

app = FastAPI(title="Research Agent")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the demo frontend."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/research")
async def research(query: str = Form(...)):
    """Run the research pipeline, streaming SSE progress events."""

    async def _stream():
        graph = build_graph()

        # Stream node-by-node events
        for event in graph.stream({"query": query}):
            node_name = list(event.keys())[0]
            node_data = event[node_name]

            payload: dict = {"node": node_name}

            # Surface useful intermediate info
            if node_name == "plan" and "sub_questions" in node_data:
                payload["sub_questions"] = node_data["sub_questions"]
            elif node_name == "search" and "search_results" in node_data:
                payload["sources_count"] = len(node_data["search_results"])
            elif node_name == "reflect":
                payload["sufficient"] = node_data.get("sufficient", False)
                payload["iteration"] = node_data.get("iterations", 0)
                payload["gap_questions"] = node_data.get("gap_questions", [])
            elif node_name == "synthesise" and "report" in node_data:
                payload["done"] = True
                payload["report"] = node_data["report"]
                payload["sources"] = node_data.get("sources", [])

            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(0.05)  # small delay so the UI can process

        yield "data: {\"finished\": true}\n\n"

    return StreamingResponse(_stream(), media_type="text/event-stream")
