import json
import uuid
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from atlasflow.agents import SPECIALIST_ORDER, classify_and_route, run_research
from atlasflow.llm import complete
from atlasflow.models import PlanState


MAX_RESEARCH_CHARS_PER_SPECIALIST = 3200


def _bounded_research(research: dict[str, str]) -> dict[str, str]:
    bounded = {}
    for name, content in research.items():
        text = str(content)
        if len(text) > MAX_RESEARCH_CHARS_PER_SPECIALIST:
            text = (
                text[:MAX_RESEARCH_CHARS_PER_SPECIALIST]
                + "\n[Context truncated to protect the model token budget.]"
            )
        bounded[name] = text
    return bounded


def supervisor_node(state: PlanState) -> dict[str, Any]:
    decision = classify_and_route(state["request"])
    return {
        "allowed": decision.allowed,
        "guardrail_reason": decision.reason,
        "specialists": list(decision.specialists),
        "profile": decision.profile.model_dump(),
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def blocked_node(state: PlanState) -> dict[str, Any]:
    return {
        "final": state.get("guardrail_reason")
        or "AtlasFlow can only process safe travel-related requests."
    }


def research_node(state: PlanState) -> dict[str, Any]:
    selected = state.get("specialists", [])
    research = run_research(
        state["request"],
        state.get("profile", {}),
        selected,
    )
    llm_specialists = sum(name not in {"weather", "knowledge"} for name in selected)
    return {
        "research": research,
        "llm_calls": state.get("llm_calls", 0) + llm_specialists,
    }


def planner_node(state: PlanState) -> dict[str, Any]:
    prompt = f"""
Create a practical draft itinerary from the supplied state.

User request:
{state['request']}

Trip profile:
{json.dumps(state.get('profile', {}), indent=2)}

Specialist research:
{json.dumps(_bounded_research(state.get('research', {})), indent=2)}

Use clear sections for assumptions, route, accommodation strategy, weather,
day-by-day activities, budget, and booking checklist. Clearly distinguish live
data from estimates. This is a draft that will be reviewed by a human.
"""
    draft = complete(
        "You are AtlasFlow's itinerary synthesizer. Be practical and transparent.",
        prompt,
    )
    return {
        "draft": draft,
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def review_node(state: PlanState) -> dict[str, Any]:
    review = interrupt(
        {
            "title": "Review the AtlasFlow draft",
            "draft": state.get("draft", ""),
            "specialists": state.get("specialists", []),
            "profile": state.get("profile", {}),
        }
    )
    return {
        "approved": bool(review.get("approved", False)),
        "feedback": str(review.get("feedback", "")).strip(),
    }


def finalizer_node(state: PlanState) -> dict[str, Any]:
    instruction = (
        "The user approved the draft. Preserve its decisions and polish it."
        if state.get("approved")
        else (
            "Revise the draft using this feedback: "
            + (state.get("feedback") or "Improve clarity and practicality.")
        )
    )
    final = complete(
        "You are AtlasFlow's final travel-plan editor.",
        f"""
{instruction}

Original request: {state['request']}
Trip profile: {json.dumps(state.get('profile', {}))}
Draft plan:
{state.get('draft', '')}

Return a polished plan with assumptions, day-by-day schedule, estimated budget,
weather preparation, booking checklist, and a reminder to verify live prices.
""",
    )
    return {
        "final": final,
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def route_after_supervisor(state: PlanState) -> str:
    return "research" if state.get("allowed", False) else "blocked"


builder = StateGraph(PlanState)
builder.add_node("supervisor", supervisor_node)
builder.add_node("blocked", blocked_node)
builder.add_node("research", research_node)
builder.add_node("planner", planner_node)
builder.add_node("review", review_node)
builder.add_node("finalizer", finalizer_node)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor",
    route_after_supervisor,
    {"research": "research", "blocked": "blocked"},
)
builder.add_edge("blocked", END)
builder.add_edge("research", "planner")
builder.add_edge("planner", "review")
builder.add_edge("review", "finalizer")
builder.add_edge("finalizer", END)

graph = builder.compile(checkpointer=InMemorySaver())


def _interrupt_value(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None
    value = getattr(interrupts[0], "value", interrupts[0])
    return value if isinstance(value, dict) else {"value": value}


def _public_result(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    pending = _interrupt_value(result)
    return {
        "thread_id": thread_id,
        "status": "review_required" if pending else "complete",
        "requires_review": pending is not None,
        "answer": (
            pending.get("draft", "")
            if pending
            else result.get("final", result.get("draft", ""))
        ),
        "draft": pending.get("draft", "") if pending else result.get("draft", ""),
        "specialists": result.get("specialists", []),
        "profile": result.get("profile", {}),
        "research": result.get("research", {}),
        "guardrail": {
            "allowed": result.get("allowed", True),
            "reason": result.get("guardrail_reason", ""),
        },
        "approved": result.get("approved"),
        "feedback": result.get("feedback", ""),
        "llm_calls": result.get("llm_calls", 0),
    }


def create_plan(request: str, thread_id: str | None = None) -> dict[str, Any]:
    thread_id = thread_id or f"atlas_{uuid.uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {
            "request": request.strip(),
            "allowed": True,
            "guardrail_reason": "",
            "specialists": list(SPECIALIST_ORDER),
            "profile": {},
            "research": {},
            "draft": "",
            "approved": False,
            "feedback": "",
            "final": "",
            "llm_calls": 0,
        },
        config=config,
    )
    return _public_result(result, thread_id)


def review_plan(thread_id: str, approved: bool, feedback: str) -> dict[str, Any]:
    if not thread_id.strip():
        raise ValueError("thread_id is required")
    if not approved and not feedback.strip():
        raise ValueError("feedback is required when requesting a revision")

    result = graph.invoke(
        Command(resume={"approved": approved, "feedback": feedback.strip()}),
        config={"configurable": {"thread_id": thread_id}},
    )
    return _public_result(result, thread_id)

