from pathlib import Path
import re
from uuid import UUID, uuid4
from atlasflow.telemetry import configure_logging, request_id, log, activity

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from atlasflow import __version__
from dataclasses import replace
from fastapi.responses import JSONResponse, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from atlasflow.telemetry import registry, server_trace_key
from atlasflow.streaming import stream
from atlasflow.config import get_settings, choices, defaults, host_enabled, override
from atlasflow.llm import LocalUnavailable
from atlasflow.models import CreatePlanRequest, ReviewRequest
from atlasflow.workflow import create_plan, review_plan


def provider_error():
    route = get_settings().route
    if route["provider"] == "ollama":
        return HTTPException(503, f"Ollama unavailable. Start Ollama and run ollama pull {route['model']}.")
    return HTTPException(503, f"Check {route['provider']} availability, model and API key.")


ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(
    title="AtlasFlow AI",
    description="Supervisor-driven travel planning with MCP and human review",
    version=__version__,
)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=ROOT / "templates")


configure_logging()
log("configured route", **get_settings().route)


@app.middleware("http")
async def track(request: Request, call_next):
    if request.method != "POST":
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        return response
    options = choices()
    provider = request.headers.get("X-Provider", next(iter(options)))
    if provider not in options:
        return JSONResponse({"detail": "Choose a supported provider."}, 400)
    model = request.headers.get("X-Model", options[provider][0])
    if model not in options[provider]:
        if provider not in ("groq", "openai", "openrouter", "anthropic") or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,127}", model
        ):
            return JSONResponse({"detail": "Check the model name for the selected provider."}, 400)
    auth = request.headers.get("authorization", "")
    tavily = request.headers.get("x-tavily-key", "")
    smith = request.headers.get("x-langsmith-key", "")
    if any((auth, tavily, smith)):
        if request.url.scheme != "https" and request.url.hostname not in {"localhost", "127.0.0.1", "::1", "testserver"}:
            return JSONResponse({"detail": "HTTPS required for API keys."}, 400)
    key = auth.removeprefix("Bearer ")
    if auth and (not auth.startswith("Bearer ") or not key or provider not in ("groq", "openai", "openrouter", "anthropic")):
        return JSONResponse({"detail": "Choose a cloud provider for your LLM key."}, 400)
    for value in (key, tavily, smith):
        if value and (len(value) > 512 or not value.isascii() or not value.isprintable() or " " in value):
            return JSONResponse({"detail": "Check your API key format."}, 400)
    settings = defaults()
    private = host_enabled()
    if provider in ("groq", "openai", "openrouter", "anthropic"):
        if not key and private:
            key = getattr(settings, provider + "_api_key")
        if not key:
            return JSONResponse({"detail": "No key configured for this provider. Enter one or select Demo."}, 400)
    if provider != "auto":
        settings = replace(settings, provider=provider,
                           groq_api_key=key if provider == "groq" else "",
                           openai_api_key=key if provider == "openai" else "",
                           openrouter_api_key=key if provider == "openrouter" else "",
                           anthropic_api_key=key if provider == "anthropic" else "",
                           groq_model=model if provider == "groq" else settings.groq_model,
                           openai_model=model if provider == "openai" else settings.openai_model,
                           openrouter_model=model if provider == "openrouter" else settings.openrouter_model,
                           anthropic_model=model if provider == "anthropic" else settings.anthropic_model)
    settings = replace(settings,
                       tavily_api_key=tavily or (settings.tavily_api_key if private else ""),
                       langsmith_api_key=smith or (server_trace_key() if private else ""))
    provider_token = override.set(settings)
    try:
        run_id = UUID(request.headers.get("X-Run-ID", "")).hex
    except ValueError:
        run_id = uuid4().hex
    token = request_id.set(run_id)
    try:
        resolved_provider = settings.route["provider"]
        has_llm_key = bool(getattr(settings, resolved_provider + "_api_key", ""))
        log("credential source", llm="visitor" if auth else "server" if has_llm_key and private else "none",
            tavily="visitor" if tavily else "server" if private and settings.tavily_api_key else "none",
            langsmith="visitor" if smith else "server" if private and settings.langsmith_api_key else "none")
        log("HTTP", status="received")
        response = await call_next(request)
        response.headers["X-Run-ID"] = run_id
        log("HTTP", status=response.status_code)
        return response
    finally:
        request_id.reset(token)
        override.reset(provider_token)


@app.get("/api/activity/{run_id}")
async def run_activity(run_id: UUID):
    return activity(run_id.hex)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"choices": choices()},
    )


@app.get("/health")
async def health():
    settings = get_settings()
    return {
        "status": "ok",
        "service": "atlasflow",
        "version": __version__,
        "integrations": settings.integrations,
        "llm": settings.route if host_enabled() else {"provider": "demo", "model": "City guide"},
        "persistence": "in_memory",
        "secrets_exposed": False,
    }


@app.post("/api/plans")
def start_plan(payload: CreatePlanRequest):
    try:
        return create_plan(payload.message)
    except LocalUnavailable as exc:
        raise HTTPException(503, detail=f"Local Ollama unavailable. Start Ollama and load {get_settings().ollama_model}.") from exc
    except RuntimeError as exc:
        raise provider_error() from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Planning failed. Check server logs.") from exc


@app.post("/api/plans/{thread_id}/review")
def submit_review(thread_id: str, payload: ReviewRequest):
    try:
        return review_plan(thread_id, payload.approved, payload.feedback)
    except LocalUnavailable as exc:
        raise HTTPException(503, detail=f"Local Ollama unavailable. Start Ollama and load {get_settings().ollama_model}.") from exc
    except RuntimeError as exc:
        raise provider_error() from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Check the review and feedback.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Review could not be applied.") from exc



@app.post("/api/plans/stream")
async def stream_plan(payload: CreatePlanRequest):
    return stream(start_plan, payload)


@app.post("/api/plans/{thread_id}/review/stream")
async def stream_review(thread_id: str, payload: ReviewRequest):
    return stream(submit_review, thread_id, payload)


@app.get("/metrics", include_in_schema=False)
async def metrics():
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
