import traceback
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from atlasflow import __version__
from atlasflow.config import get_settings
from atlasflow.models import CreatePlanRequest, ReviewRequest
from atlasflow.workflow import create_plan, review_plan


ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(
    title="AtlasFlow AI",
    description="Supervisor-driven travel planning with MCP and human review",
    version=__version__,
)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=ROOT / "templates")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/health")
async def health():
    settings = get_settings()
    return {
        "status": "ok",
        "service": "atlasflow",
        "version": __version__,
        "integrations": settings.integrations,
        "persistence": "in_memory",
        "secrets_exposed": False,
    }


@app.post("/api/plans")
async def start_plan(payload: CreatePlanRequest):
    try:
        return create_plan(payload.message, payload.thread_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Planning failed. Check server logs.") from exc


@app.post("/api/plans/{thread_id}/review")
async def submit_review(thread_id: str, payload: ReviewRequest):
    try:
        return review_plan(thread_id, payload.approved, payload.feedback)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Review could not be applied.") from exc

