import asyncio
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from atlasflow.config import get_settings
from atlasflow.llm import complete, complete_json
from atlasflow.mcp.client import call_tool
from atlasflow.models import RouteDecision
from atlasflow.rag import retrieve_context


SPECIALIST_ORDER = ("flight", "stay", "weather", "budget", "knowledge")


def classify_and_route(request: str) -> RouteDecision:
    normalized = request.strip()
    if not normalized:
        return RouteDecision(allowed=False, reason="The travel request is empty.")

    blocked_phrases = ("make a bomb", "steal a passport", "smuggle", "harm someone")
    if any(phrase in normalized.lower() for phrase in blocked_phrases):
        return RouteDecision(
            allowed=False,
            reason="AtlasFlow cannot assist with harmful or illegal activity.",
        )

    prompt = f"""
Classify and route this request for a travel-planning system.

Return one strict JSON object:
{{
  "allowed": true,
  "reason": "short explanation",
  "specialists": ["flight", "stay", "weather", "budget", "knowledge"],
  "profile": {{
    "origin": "",
    "destination": "",
    "duration": "",
    "budget": "",
    "travelers": "",
    "interests": []
  }}
}}

Only allow travel planning or travel information. Select only useful specialists,
but include budget when a price limit is present. Request: {normalized}
"""
    parsed = complete_json(
        "You are AtlasFlow's safety-aware routing supervisor. Return JSON only.",
        prompt,
    )
    decision = RouteDecision.model_validate(parsed)
    decision.specialists = [
        name for name in SPECIALIST_ORDER if name in decision.specialists
    ]
    if decision.allowed and "knowledge" not in decision.specialists:
        decision.specialists.append("knowledge")
    return decision


def _flight_research(request: str, profile: dict) -> str:
    return complete(
        "You are a flight-planning specialist. Do not invent live fares or schedules.",
        f"""
Request: {request}
Structured trip profile: {json.dumps(profile)}

Provide likely airports, routing options, approximate journey duration, booking
strategy, baggage considerations, and a clearly labelled non-live airfare range.
""",
    )


def _stay_research(request: str, profile: dict) -> str:
    settings = get_settings()
    if settings.tavily_api_key:
        destination = profile.get("destination") or request
        try:
            result = asyncio.run(
                call_tool(
                    "search",
                    "tavily_search",
                    {
                        "query": (
                            f"best neighborhoods and hotels in {destination} "
                            "with recent traveler information"
                        )
                    },
                )
            )
            return f"Live Tavily MCP research:\n{result}"
        except Exception as exc:
            fallback_note = f"Live search unavailable ({type(exc).__name__})."
    else:
        fallback_note = "Tavily is not configured; guidance is non-live."

    guidance = complete(
        "You are an accommodation specialist. Never claim that non-live data is current.",
        f"Request: {request}\nProfile: {json.dumps(profile)}\n"
        "Recommend neighborhood types, stay-selection criteria, and booking checks.",
    )
    return f"{fallback_note}\n{guidance}"


def _weather_research(request: str, profile: dict) -> str:
    destination = str(profile.get("destination", "")).strip()
    if not destination:
        return "Weather lookup skipped because no destination was extracted."
    try:
        result = asyncio.run(
            call_tool("weather", "weather_snapshot", {"destination": destination})
        )
        return f"Live Open-Meteo MCP result:\n{result}"
    except Exception as exc:
        return (
            f"Live weather unavailable ({type(exc).__name__}). "
            "Recommend checking the forecast immediately before departure."
        )


def _budget_research(request: str, profile: dict) -> str:
    return complete(
        "You are a conservative travel-budget analyst. Label all estimates.",
        f"""
Request: {request}
Profile: {json.dumps(profile)}

Create an approximate allocation across transport, accommodation, food, local
travel, activities, insurance, and contingency. Assess feasibility and list the
three largest cost risks. Do not present estimates as bookable prices.
""",
    )


def _knowledge_research(request: str, profile: dict) -> str:
    expanded_query = " ".join(
        [
            request,
            str(profile.get("destination", "")),
            str(profile.get("budget", "")),
            "booking documents safety budget itinerary",
        ]
    )
    return "Local travel-knowledge RAG context:\n" + retrieve_context(expanded_query)


SPECIALISTS: dict[str, Callable[[str, dict], str]] = {
    "flight": _flight_research,
    "stay": _stay_research,
    "weather": _weather_research,
    "budget": _budget_research,
    "knowledge": _knowledge_research,
}


def run_research(request: str, profile: dict, selected: list[str]) -> dict[str, str]:
    selected = [name for name in SPECIALIST_ORDER if name in selected]
    if not selected:
        return {}

    results: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        futures = {
            pool.submit(SPECIALISTS[name], request, profile): name for name in selected
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as exc:
                results[name] = f"{name.title()} specialist unavailable: {exc}"
    return {name: results[name] for name in selected}
