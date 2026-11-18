# AtlasFlow AI

**An independently structured agentic travel planner by [Nishant Kumar](https://github.com/nishant0001kr)**

AtlasFlow turns a natural-language trip request into a reviewable travel plan. A
LangGraph supervisor validates the request and selects specialist agents. The
specialists run concurrently, retrieve live weather through MCP, optionally search
the web through Tavily MCP, retrieve local travel guidance through RAG, and combine
their evidence into a draft. The graph pauses for human approval before producing
the final itinerary.

## What makes this implementation different

- New modular Python package rather than a collection of shared global functions.
- Parallel specialist research through a fault-isolated research hub.
- Keyless live weather MCP integration using Open-Meteo.
- Optional Tavily MCP integration for current web research.
- Local source-labelled RAG pipeline with no embedding API dependency.
- Explicit API contracts for starting and resuming a planning thread.
- Human-in-the-loop checkpoint using LangGraph `interrupt()` and `Command`.
- Original responsive interface designed around inspectable agent execution.
- Tests for the UI, health contract, guardrail path, and RAG retrieval.

## User workflow

1. Enter origin, destination, duration, budget, and interests in ordinary language.
2. The guardrail blocks unsafe or non-travel requests.
3. The supervisor extracts a structured trip profile and selects specialists.
4. Flight, stay, weather, budget, and knowledge agents run concurrently.
5. The planner synthesizes the results and clearly labels estimates.
6. Execution pauses at a human-review checkpoint.
7. Approval or feedback resumes the same thread and generates the final plan.

## Architecture

```mermaid
flowchart LR
    U[User request] --> S[Guardrail + supervisor]
    S -->|blocked| X[Safe response]
    S -->|allowed| H[Parallel research hub]
    H --> F[Flight specialist]
    H --> A[Stay specialist]
    H --> W[Weather MCP]
    H --> B[Budget specialist]
    H --> K[Local RAG specialist]
    F --> P[Plan synthesis]
    A --> P
    W --> P
    B --> P
    K --> P
    P --> R{Human review}
    R -->|approve| Z[Final plan]
    R -->|feedback| Z
```

## RAG pipeline

AtlasFlow includes a lightweight, deterministic retrieval-augmented generation
baseline over the Markdown files in `knowledge/`:

```text
Markdown documents
  → paragraph-aware chunks with overlap
  → tokenization and document-frequency index
  → BM25 relevance scoring
  → top-k chunks with source labels
  → research state
  → itinerary synthesis prompt
```

This is **lexical RAG**, not an embedding model or vector database. It is fast,
inspectable, works offline, and provides a strong baseline. A production extension
could replace the retriever behind the same interface with Qdrant, pgvector, or
another semantic vector store.

Included knowledge covers booking verification, resilient budgeting, realistic
itinerary design, and travel-document checks. The content deliberately directs
travelers to official sources for requirements that can change.

## Technology

- Python 3.12
- FastAPI and Uvicorn
- LangGraph and LangChain
- Groq with `openai/gpt-oss-120b`
- Model Context Protocol and `langchain-mcp-adapters`
- Open-Meteo weather and geocoding APIs
- Dependency-free BM25 RAG implementation
- HTML, CSS, and JavaScript

## Quick start on Windows

```powershell
git clone https://github.com/nishant0001kr/AtlasFlow-Agentic-Travel-Planner.git
cd AtlasFlow-Agentic-Travel-Planner
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Add your Groq key:

```env
GROQ_API_KEY=your_key
GROQ_MODEL=openai/gpt-oss-120b

# Optional live web research
TAVILY_API_KEY=
```

Start the application:

```powershell
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Verify the project

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
python -m unittest discover -s tests -v
```

The health endpoint reports only integration readiness booleans; it never returns
secret values.

## API

### Start a plan

`POST /api/plans`

```json
{
  "message": "Plan six days from Bengaluru to Kyoto under ₹2,00,000"
}
```

### Resume after review

`POST /api/plans/{thread_id}/review`

```json
{
  "approved": false,
  "feedback": "Reduce accommodation cost and add one flexible afternoon."
}
```

## Project structure

```text
atlasflow/
├── agents.py             # Supervisor and concurrent specialist implementations
├── api.py                # FastAPI routes and health contract
├── config.py             # Typed environment configuration
├── llm.py                # Deterministic Groq adapter
├── models.py             # Request, routing, and graph state schemas
├── rag.py                # Chunking, BM25 indexing, retrieval, source rendering
├── workflow.py           # LangGraph topology, interrupt, and resume logic
└── mcp/
    ├── client.py         # Isolated MCP tool invocation
    └── weather_server.py # Keyless Open-Meteo MCP server
knowledge/                # Curated local RAG documents
static/                   # Original frontend styles and behavior
templates/                # Application shell
tests/                    # Smoke, guardrail, and retrieval tests
```

## Engineering tradeoffs

- **Parallel research:** lowers end-to-end latency, but requires each specialist
  to fail independently instead of terminating the graph.
- **BM25 before vector search:** makes retrieval reproducible and dependency-free;
  semantic retrieval is the logical next evaluation target.
- **In-memory checkpoints:** simplify evaluation; production should use durable
  per-user storage and authentication.
- **Human review:** adds one interaction but prevents an unverified draft from
  being presented as a finalized booking plan.
- **Optional Tavily:** the core application stays runnable with one LLM key while
  live web research remains an enhancement.

## Responsible-use note

AtlasFlow generates planning guidance, not bookings or legal advice. Travelers
must verify fares, schedules, weather warnings, insurance, entry rules, and local
conditions with official providers before acting.

## License

MIT License. See [LICENSE](LICENSE).

