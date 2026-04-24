# 🔬 Research Agent

An AI-powered research agent that searches the web, reads sources, and synthesises comprehensive reports with citations.

Built with **LangGraph** · **GPT-4o** · **Tavily** · **FastAPI**

## Architecture

```
User query
    ↓
[Planner]    → breaks query into 3-5 sub-questions
    ↓
[Searcher]   → Tavily web search + page reading
    ↓
[Reflector]  → "do I have enough? what's missing?"
    ↓          (loops back to Searcher, max 3 iterations)
[Synthesiser] → structured markdown report with citations
    ↓
Report saved to /outputs
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your API keys

Copy the example and fill in your keys:

```bash
cp .env.example .env
# Edit .env with your OPENAI_API_KEY and TAVILY_API_KEY
```

- **OpenAI**: Get a key at https://platform.openai.com/api-keys
- **Tavily**: Get a free key (1k searches/month) at https://tavily.com

### 3. Run via CLI

```bash
python main.py "What are the latest advances in AI agents?"
```

The report will be printed in the terminal and saved to `outputs/`.

### 4. Run the Web UI

```bash
uvicorn ui.app:app --reload --port 8000
```

Open http://localhost:8000 and start researching!

## Project Structure

```
research-agent/
├── agent/
│   ├── state.py      # LangGraph state schema
│   ├── nodes.py      # Planner, Searcher, Reflector, Synthesiser
│   ├── tools.py      # Tavily search + page reader
│   └── graph.py      # Graph wiring
├── ui/
│   ├── app.py        # FastAPI server with SSE
│   └── templates/
│       └── index.html
├── outputs/          # Generated reports
├── main.py           # CLI entrypoint
└── requirements.txt
```

## Requirements

- Python ≥ 3.11
- OpenAI API key
- Tavily API key (free tier available)
