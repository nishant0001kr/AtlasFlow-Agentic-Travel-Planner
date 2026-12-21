# AtlasFlow AI

**An independently structured agentic travel planner by [Nishant Kumar](https://github.com/nishant0001kr)**

**[Try the public demo](https://atlasflow-agentic-travel-planner.onrender.com/)** · [Source code](https://github.com/nishant0001kr/AtlasFlow-Agentic-Travel-Planner)

AtlasFlow turns a natural-language trip request into a reviewable travel plan. A
LangGraph supervisor validates the request and selects specialist agents. The
specialists run concurrently, retrieve live weather through MCP, optionally search
the web through Tavily MCP, retrieve local travel guidance through RAG, and combine
their evidence into a draft. The graph pauses for human approval before producing
the final itinerary.

## Features

- LangGraph supervisor, parallel specialists, human review and revision.
- Source-grounded planning instructions and a completeness check for itinerary
  sections, day count and budget total before human review.
- Streaming responses and a Planning activity timeline with agent, model and MCP timings.
- Groq, OpenAI, OpenRouter and Anthropic cloud models, with a user-selected model ID.
- Local Ollama support and Groq/Anthropic fallback to Ollama on a local machine.
- Keyless Open-Meteo current weather and five-day forecast through MCP on cloud runs.
- Optional Tavily MCP search for flight, train and stay research. Search snippets
  are not verified fares, schedules, availability or bookings.
- Local BM25 RAG with source labels; a 24-question retrieval regression set.
- Optional LangSmith trace export, Prometheus metrics and Grafana dashboard template.
- Docker deployment, health endpoint and responsive UI.

The public Render service offers a keyless Demo with saved city guides. For
AI-generated plans, choose a cloud provider and enter your own key in the UI.
Render Free may take about a minute to wake after inactivity. Ollama requires a
separate local model service and is not available on the public Render instance.

## Try AtlasFlow without credentials

With a fresh checkout, leave ATLASFLOW_HOST_MODELS unset or set it to 0.
Choose Demo, click a sample city, plan the trip, inspect the activity log,
add a planning note and approve. This uses real local retrieval and LangGraph
checkpoints with curated guides for Kyoto, Singapore, Manali and Lucknow.
It makes no model calls and does not fetch live weather. For generated trips
select a cloud provider and supply your own key, or use Ollama locally.

Choose a cloud provider for the LLM key. Expand Search and tracing for
Tavily and LangSmith. Each supplied key takes precedence for this request.
Blank fields inherit private server defaults only when ATLASFLOW_HOST_MODELS=1.
With no matching key use Demo, or Ollama locally. Tavily is optional for cloud stay
research. A visitor LangSmith key enables trace export to the AWS endpoint for atlasflow/local.
Offline runs skip export. Clear all keys resets the fields. Switching provider
clears the LLM field only. Disable capture of Authorization, X-Tavily-Key and
X-LangSmith-Key in hosting infrastructure. No keys are written to browser storage.
Groq and Anthropic failures can fall back to a locally running Ollama without forwarding the key.
Keep the same provider for revisions. Only enter a key on a trusted host.

For public use serve over HTTPS, disable header/body capture at proxies and
APM services, keep access logs free of Authorization, and use one worker for
in-memory checkpoints. Do not deploy .env or enable ATLASFLOW_HOST_MODELS
on public instances. Set that flag to 1 only for private use of server keys.
Model availability and billing depend on the visitor's account.

## Run diagnostics and evaluation

Open **Planning activity** below the trip profile. Each planning, revision or approval
operation has its own trace ID, wall time, model invocation count and event list.
Specialist timings overlap. Token counts come from provider usage when available.
Counts exclude SDK retries. Approval uses zero model calls and preserves the draft.
A revision pauses the graph again. Checkpoints and caches are process-local, so
use one worker and expect pending reviews to disappear on restart.

The in-process MCP gateway permits only weather_snapshot and tavily_search.
It limits each request to 15 seconds and caches up to 128 weather results for
10 minutes. Search responses are never cached. A fallback badge indicates missing
live evidence. Cloud requests have a 35-second read timeout and local requests
allow 180 seconds. Selected transient errors trigger one retry.

### Optional LangSmith export

Local diagnostics work without an account. For hosted traces set
ATLASFLOW_LANGSMITH=1 and LANGSMITH_API_KEY in the ignored .env file and restart.
Keep global LANGSMITH_TRACING disabled. The AtlasFlow project receives a trace
tree of graph, specialist, model and tool events with timings, status and
reported token counts. The exporter excludes trip text, tool payloads,
generated plans and credentials. Offline runs skip export.

### Reproduce locally

Run from the repository root with the virtual environment active.

    python -m unittest discover -s tests
    python evaluate_rag.py

The offline benchmark uses six hand-written queries per document across four
local travel guides. It ranks distinct sources by first matching chunk. Missing
sources contribute zero to mean reciprocal rank. Baseline results were 18/24
first, 23/24 in the first two, and MRR 0.868. This small regression set measures
document retrieval only. It does not measure generated itinerary quality.

## Architecture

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
7. Feedback returns a revised draft for review. Approval returns exactly the reviewed text.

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
    R -->|feedback| V[Revise draft]
    V --> R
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
- Model gateway for Groq, OpenAI, OpenRouter, Anthropic and local Ollama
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

### Model gateway

Set LLM_PROVIDER in .env and restart. Environment variables take precedence.
Auto selects Groq, OpenRouter, OpenAI, Anthropic, then local Ollama when no cloud key is set.
Groq request failures switch to local Ollama when available. Offline research
skips live weather and search. The model badge and /health show the selected route.
For local use start Ollama, run `ollama pull llama3.2:3b` and set LLM_PROVIDER=ollama.
Valid modes are auto, groq, openrouter, openai, anthropic and ollama. Auto prefers Groq,
then OpenRouter, OpenAI, Anthropic, then local Ollama. Enter a provider key in the UI
to override the private server key for that request. OpenRouter's `openrouter/free`
route uses a free model selected by OpenRouter and may be rate limited.
Visitors can type a model ID for the selected Groq, OpenAI, OpenRouter or Anthropic provider.
The app validates its format and sends it only to that provider's fixed API endpoint.

Tavily is optional. When present, the flight, train and stay specialists use
web search snippets with source URLs. These are not an airline or railway
booking feed and must not be presented as confirmed fares, timetables or seat
availability. Open-Meteo weather and local knowledge retrieval need no key.

```env
LLM_PROVIDER=auto
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
OLLAMA_MODEL=llama3.2:3b
GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-120b
OPENROUTER_API_KEY=
OPENROUTER_MODEL=openrouter/free
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=claude-haiku-5-5

# Optional live web research
TAVILY_API_KEY=
```

Start the application:

```powershell
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

### Public deployment

The included `Dockerfile` and `render.yaml` configure a one-instance Render web
service with HTTPS at the edge and no hosted model, Tavily or LangSmith keys.
Visitors choose a cloud provider and supply their own key in the UI. They may
use the keyless Demo mode without a model. A model key is sent to the selected
provider for that request; Tavily and LangSmith remain optional. Do not add
private keys to Render environment variables for a public bring-your-own-key
service. The server uses in-memory review state, so a restart or free-instance
spin-down loses pending review threads. Free Render instances sleep when idle.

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
├── llm.py                # Cloud and local model gateway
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


## Live responses and monitoring

Windows, from the project directory with the existing virtual environment:

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\start-local.ps1

For a fresh clone without the portable .local runtime, run
.\.venv\Scripts\python.exe app.py and use Demo or a configured provider.
Open http://127.0.0.1:8000. Run one worker for in-memory review and metrics.

The UI sends POST /api/plans/stream and POST /api/plans/{thread_id}/review/stream.
Read newline-delimited JSON activity, delta, reset, result and error events.
Ignore blank heartbeat lines. Only render deltas as text. Replace the preview
with the final result after successful completion. Disable proxy buffering.
Structured local outlines and demo guides deliver activity and a complete draft.
Use an Ollama revision to exercise local token streaming. Closing the browser
does not guarantee cancellation of a running provider request.

Planning activity shows trace IDs, timings and reported usage. The first text
timer starts at the model request, excluding earlier research. The application
logs contain event metadata only. Hosted LangSmith summaries are opt-in for
private server mode. Visitor keys override private defaults. Offline runs skip export.

GET /metrics exposes aggregate Prometheus counters and histograms. For optional
monitoring start a local Prometheus binary with --config.file=monitoring/prometheus.yml
and import monitoring/grafana.json in Grafana, selecting that Prometheus source.
Keep the scrape endpoint internal on public deployments. Counters reset on restart.

## LangSmith experiments and regression checks

Select Groq or Anthropic in the app and enter that provider's key in the masked
field. Tavily and LangSmith keys are optional. A successful weather tool event
appears as `MCP / weather`; Tavily search appears as `MCP / search`. LangSmith
export appears in Planning activity when enabled. A local Ollama fallback is
not a successful cloud test. Traces exclude requests, generated text and keys.
The separate evaluation command uses synthetic questions and references.
Its claim-support judge receives weather and local knowledge evidence. Add
`--with-search` with a local `TAVILY_API_KEY` to include Tavily snippets from
transport and stay research; generated specialist prose is excluded as evidence.
An unsupported claim is not automatically false. The four-trip set is too small
to establish overall answer accuracy.

For private backend testing set GROQ_API_KEY, TAVILY_API_KEY, LANGSMITH_API_KEY,
ATLASFLOW_HOST_MODELS=1 and ATLASFLOW_LANGSMITH=1 in the ignored .env. Restart
FastAPI and repeat with blank UI fields. Never enable host keys on a public demo.

Run from the repo with the virtual environment activated. The first command
needs no model key; it scores 24 retrieval questions locally. `--upload` needs
`LANGSMITH_API_KEY` in the ignored local `.env`. A judged run generates four
synthetic travel drafts and scores relevance, practicality and evidence support.
It consumes the selected model provider's quota. To use Anthropic, set
`ANTHROPIC_API_KEY` only in your local `.env`; do not commit or share it.
The script supplies its own judge rubric in `evaluate_atlas.py` and uploads
numeric scores through code evaluators. LangSmith's dashboard may offer an
"evaluator prompt" form for creating a separate dashboard evaluator; that form
is not needed for this command.

    python evaluate_atlas.py --out logs/baseline.json
    python evaluate_atlas.py --upload
    python evaluate_atlas.py --judge --upload --out logs/quality-baseline.json
    python evaluate_atlas.py --judge --upload --baseline logs/quality-baseline.json --out logs/candidate.json
    python evaluate_atlas.py --judge --provider anthropic --judge-provider anthropic --out logs/anthropic-quality.json
    python evaluate_atlas.py --judge --provider anthropic --judge-provider anthropic --upload --out logs/anthropic-upload.json
    python evaluate_atlas.py --judge --provider anthropic --judge-provider anthropic --with-search --out logs/anthropic-search.json

Use `--model` and `--judge-model` to select model IDs for those providers. Keep
the judge and cases
fixed for comparisons. The optional --calibrate-local command runs two simple
control examples on Ollama. It is not an answer-quality benchmark.
The retrieval dataset has 24 source labels. The v1 trip dataset has four
synthetic travel requests. LLM scoring compares claims to supplied evidence.
Unsupported claims need review and are not necessarily false. A decline over
0.02 on higher-is-better scores or an increase over 0.02 on unsupported or
contradicted claim rates produces exit code 1. Use --tolerance to change this.
Cloud runs consume account quotas. Reports are in ignored logs/.

For a stronger evaluation, use `--suite v2`. It creates a separate six-case
`AtlasFlow-Trips-v2` dataset covering explicit origins, shared budgets,
international and domestic trips, accessibility, family travel and an infeasible
budget. The v2 rubric scores only stated requirements, checks budget feasibility
and distinguishes unsupported claims from contradictions. It also records a
deterministic `complete` score for required sections, days and budget table.
Compare Haiku and Sonnet on the same code version, v2 suite, search setting and
Haiku judge; do not compare v2 scores directly with the four-case v1 results.

    python evaluate_atlas.py --judge --suite v2 --provider anthropic --model claude-haiku-5-5 --judge-provider anthropic --judge-model claude-haiku-5-5 --out logs/haiku-v2.json
    python evaluate_atlas.py --judge --suite v2 --provider anthropic --model claude-sonnet-5-5 --judge-provider anthropic --judge-model claude-haiku-5-5 --baseline logs/haiku-v2.json --out logs/sonnet-v2.json
