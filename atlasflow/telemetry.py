"""Per-operation diagnostics. Never include prompts, tool arguments or responses."""
import os
import logging
import json
from collections import OrderedDict, deque
from threading import Lock
from logging.handlers import RotatingFileHandler
from pathlib import Path
from langgraph.errors import GraphInterrupt
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter
from uuid import UUID, uuid4

from atlasflow.config import override
from atlasflow.streaming import stage, emit
from prometheus_client import CollectorRegistry, Counter, Histogram
from langsmith import Client, tracing_context
from datetime import datetime, timedelta, timezone

registry = CollectorRegistry()
runs = Counter("atlasflow_runs", "Planning and review operations", ["operation", "status"], registry=registry)
latency = Histogram("atlasflow_duration_seconds", "Operation wall time", ["operation"],
                    buckets=(.1, .5, 1, 5, 10, 30, 60, 120, 300), registry=registry)
tokens = Counter("atlasflow_tokens", "Reported token usage", ["provider", "direction"], registry=registry)
fallbacks = Counter("atlasflow_fallbacks", "Groq to Ollama switches", registry=registry)
first = Histogram("atlasflow_first_delta_seconds", "Time to first model text", ["provider"], registry=registry)

_parent = ContextVar("parent_span", default=None)
_current = ContextVar("current_run", default=None)


def offline():
    run = _current.get()
    return bool(run and run.get("offline"))


def use_local():
    run = _current.get()
    if run is not None:
        run["offline"] = True


request_id = ContextVar("request_id", default=None)
_history = OrderedDict()
_lock = Lock()
logger = logging.getLogger("atlasflow.activity")


def configure_logging():
    if logger.handlers:
        return
    logger.setLevel(logging.INFO)
    logger.propagate = False
    path = Path(__file__).resolve().parents[1] / "logs"
    path.mkdir(exist_ok=True)
    for handler in (logging.StreamHandler(), RotatingFileHandler(
            path / "atlasflow.log", maxBytes=2_000_000, backupCount=3, encoding="utf8")):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(handler)


def activity(run_id):
    with _lock:
        return list(_history.get(run_id, ()))


def log(step, **fields):
    run = _current.get()
    run_id = run["id"] if run else request_id.get()
    line = {"step": step, **fields}
    emit("activity", line)
    if step == "Groq" and fields.get("status") == "fallback":
        fallbacks.inc()
    if run_id:
        with _lock:
            _history.setdefault(run_id, deque(maxlen=150)).append(line)
            _history.move_to_end(run_id)
            if len(_history) > 100:
                _history.popitem(last=False)
    logger.info("%s %s", (run_id or "server")[:12], json.dumps(line, ensure_ascii=True))


def node(fn):
    @wraps(fn)
    def wrapped(state):
        name = fn.__name__.removesuffix("_node")
        token = stage.set(name)
        try:
            with span(name):
                return fn(state)
        finally:
            stage.reset(token)
    return wrapped


@contextmanager
def span(name):
    event = {"name": name, "status": "ok", "span_id": uuid4().hex,
             "parent_id": _parent.get(), "started": datetime.now(timezone.utc).isoformat()}
    parent_token = _parent.set(event["span_id"])
    start = perf_counter()
    run = _current.get()
    if run is not None:
        run["events"].append(event)
    try:
        log(name, status="started")
        yield event
    except GraphInterrupt:
        event["status"] = "waiting"
        raise
    except BaseException as exc:
        event["error"] = type(exc).__name__
        event["status"] = "failed"
        raise
    finally:
        event["ms"] = round((perf_counter() - start) * 1000, 1)
        if name == "LLM":
            provider = event.get("provider", "unknown")
            for direction in ("input", "output"):
                tokens.labels(provider, direction).inc(max(0, event.get(direction + "_tokens", 0)))
            if "first_delta_ms" in event:
                first.labels(provider).observe(event["first_delta_ms"] / 1000)
        _parent.reset(parent_token)
        log(name, **{k: v for k, v in event.items() if k not in {"name","span_id","parent_id","started"}})


def server_trace_key():
    if os.getenv("ATLASFLOW_LANGSMITH") == "1":
        return os.getenv("LANGSMITH_API_KEY", "").strip()
    return ""


def trace_key():
    current = override.get()
    return current.langsmith_api_key if current is not None else server_trace_key()


def export_reason(exc):
    # Only fixed diagnostic labels may enter the activity stream.
    text = str(exc).lower()
    for marker, label in [
        ("401", "authentication rejected"), ("403", "workspace permission denied"),
        ("unauthorized", "authentication rejected"), ("invalid api key", "authentication rejected"),
        ("workspace id", "workspace selection required"), ("tenant", "workspace selection required"),
        ("not found", "project or endpoint missing"), ("register", "agent registration required"),
        ("429", "rate limit"), ("timeout", "timeout"), ("422", "invalid trace schema"),
        ("400", "invalid request"), ("connection", "connection failed")]:
        if marker in text:
            return label
    return "check LangSmith project and region"


def _publish(metrics):
    end = datetime.now(timezone.utc)
    client = Client(api_url="https://aws.api.smith.langchain.com", api_key=trace_key(),
                    auto_batch_tracing=False, timeout_ms=4000, omit_traced_runtime_info=True)
    try:
        root = uuid4()
        start = datetime.fromisoformat(metrics["started"])
        def order(ts, uid):
            return ts.strftime("%Y%m%dT%H%M%S%fZ") + str(uid)

        paths = {None: order(start, root)}
        client.create_run(name=metrics["operation"], run_type="chain", project_name="atlasflow-local",
                          id=root, trace_id=root, dotted_order=paths[None],
                          inputs={"trace_id": metrics["id"]}, outputs={"status": metrics["status"]},
                          start_time=start, end_time=end)
        for e in metrics["events"]:
            uid = UUID(e["span_id"])
            parent = e["parent_id"]
            ts = datetime.fromisoformat(e["started"])
            paths[e["span_id"]] = paths[parent] + "." + order(ts, uid)
            kind = "llm" if e["name"] == "LLM" else "tool" if e["name"].startswith("MCP /") else "retriever" if e["name"] == "knowledge" else "chain"
            info = {k: e[k] for k in ("provider","model","input_tokens","output_tokens","first_delta_ms","ms") if k in e}
            client.create_run(name=e["name"], run_type=kind, project_name="atlasflow-local",
                              id=uid, trace_id=root, parent_run_id=UUID(parent) if parent else root,
                              dotted_order=paths[e["span_id"]], inputs={}, outputs={"status": e["status"]},
                              extra={"metadata":info}, error=e.get("error"),
                              start_time=ts, end_time=ts + timedelta(milliseconds=e["ms"]))
    finally:
        client.close()
    return root


def observe(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        run = {"started": datetime.now(timezone.utc).isoformat(), "id": request_id.get() or uuid4().hex, "events": [], "operation": fn.__name__}
        token = _current.set(run)
        start = perf_counter()
        run["status"] = "failed"
        log(fn.__name__, status="started")
        try:
            with tracing_context(enabled=False):
                result = fn(*args, **kwargs)
            run["status"] = result["status"]
            result["trace"] = run
            result["llm_calls"] = sum(e["name"] == "LLM" for e in run["events"])
            return result
        finally:
            run["ms"] = round((perf_counter() - start) * 1000, 1)
            runs.labels(fn.__name__, run["status"]).inc()
            latency.labels(fn.__name__).observe(run["ms"] / 1000)
            log(fn.__name__, status=run["status"], ms=run["ms"],
                calls=sum(e["name"] == "LLM" for e in run["events"]))
            _current.reset(token)
            if trace_key() and not run.get("offline"):
                try:
                    root = _publish(run)
                    log("LangSmith", status="submitted", trace_id=str(root))
                except Exception as exc:
                    log("LangSmith", status="failed", error=type(exc).__name__, reason=export_reason(exc))
                    logging.getLogger(__name__).warning("Trace export unavailable")
            else:
                log("LangSmith", status="disabled", reason="offline mode" if run.get("offline") else "no enabled tracing key")
    return wrapped
