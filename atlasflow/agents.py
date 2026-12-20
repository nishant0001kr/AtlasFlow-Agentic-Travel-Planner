import asyncio
from contextvars import copy_context
from atlasflow.telemetry import span, offline
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from atlasflow.config import get_settings
from atlasflow.llm import complete, complete_json
from atlasflow.mcp.client import call_tool
from atlasflow.models import RouteDecision
from atlasflow.rag import retrieve_context


SPECIALIST_ORDER = ("flight", "train", "stay", "weather", "budget", "knowledge")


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
  "specialists": ["flight", "train", "stay", "weather", "budget", "knowledge"],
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
    if offline():
        allowed = parsed.get("topic") == "travel"
        parsed = {"allowed": allowed, "reason": "" if allowed else "Please describe a safe travel request."}
    decision = RouteDecision.model_validate(parsed)
    if offline() and decision.allowed:
        # Consolidate generation on low-memory CPUs. Only local retrieval runs separately.
        decision.specialists = ["knowledge"]
        from atlasflow.telemetry import log
        log("offline planning", status="combined", live_tools="disabled")
    decision.specialists = [
        name for name in SPECIALIST_ORDER if name in decision.specialists
    ]
    if decision.allowed and not offline():
        lower = normalized.lower()
        if any(word in lower for word in ("train", "railway", "rail travel")) and "train" not in decision.specialists:
            decision.specialists.append("train")
        if any(word in lower for word in ("flight", "airfare", "fly to")) and "flight" not in decision.specialists:
            decision.specialists.append("flight")
        if decision.profile.destination and "weather" not in decision.specialists:
            decision.specialists.append("weather")
        decision.specialists = [name for name in SPECIALIST_ORDER if name in decision.specialists]
    if decision.allowed and "knowledge" not in decision.specialists:
        decision.specialists.append("knowledge")
    return decision


def _search_snippets(query: str) -> str:
    if not get_settings().tavily_api_key or offline():
        return "Web search unavailable; no current schedules, fares or availability were checked."
    try:
        records = asyncio.run(call_tool("search", "tavily_search", {"query": query[:512]}))
        items = []
        for record in records if isinstance(records, list) else [records]:
            data = json.loads(record.get("text", "{}")) if isinstance(record, dict) else record
            if isinstance(data, dict):
                for hit in data.get("results", [])[:3]:
                    url = str(hit.get("url", ""))
                    if url.startswith("https://"):
                        items.append(f"{hit.get('title', 'Source')}: {url}\n{str(hit.get('content', ''))[:350]}")
        return ("Web search snippets (not a live booking or availability feed; verify with the operator):\n"
                + "\n".join(items[:3])) if items else "Web search returned no usable sources."
    except Exception:
        return "Web search unavailable; no current schedules, fares or availability were checked."


def _transport_search(mode: str, request: str, profile: dict) -> str:
    origin = str(profile.get("origin") or "origin").strip()
    destination = str(profile.get("destination") or "destination").strip()
    query = (f"{mode} {origin} to {destination} official operator route schedule booking "
             f"{request[:160]}")
    return _search_snippets(query)


def _flight_research(request: str, profile: dict) -> str:
    search = _transport_search("flight", request, profile)
    guidance = complete(
        "You are a flight-planning specialist. Do not invent live fares or schedules.",
        f"""
Request: {request}
Structured trip profile: {json.dumps(profile)}

Provide likely airports, route considerations, booking strategy and baggage checks.
Do not provide flight numbers, exact fares, schedules or availability.
""",
    )
    return f"{search}\nNon-live guidance:\n{guidance}"


def _train_research(request: str, profile: dict) -> str:
    search = _transport_search("train railway", request, profile)
    guidance = complete(
        "You are a rail travel specialist. Do not invent train numbers, fares or schedules.",
        f"Request: {request}\nProfile: {json.dumps(profile)}\n"
        "Explain station selection, journey and booking checks. In India, direct users "
        "to official railway booking and status services for current schedules and availability.",
    )
    return f"{search}\nNon-live guidance:\n{guidance}"


def _stay_research(request: str, profile: dict) -> str:
    settings = get_settings()
    if settings.tavily_api_key and not offline():
        destination = profile.get("destination") or request
        result = _search_snippets(f"best neighborhoods and hotels in {destination} with recent traveler information")
        if result.startswith("Web search snippets"):
            return result
        fallback_note = result
    else:
        fallback_note = "Live search unavailable. Guidance is non-live."

    guidance = complete(
        "You are an accommodation specialist. Never claim that non-live data is current.",
        f"Request: {request}\nProfile: {json.dumps(profile)}\n"
        "Recommend neighborhood types, stay-selection criteria, and booking checks.",
    )
    return f"{fallback_note}\n{guidance}"


def _weather_research(request: str, profile: dict) -> str:
    if offline():
        return "Weather lookup skipped in offline mode. No forecast available."
    destination = str(profile.get("destination", "")).strip()
    if not destination:
        return "Weather lookup skipped because no destination was extracted."
    try:
        result = asyncio.run(
            call_tool("weather", "weather_snapshot", {"destination": destination})
        )
        payload = result[0].get("text", "{}") if isinstance(result, list) and result else result
        weather = json.loads(payload) if isinstance(payload, str) else payload
        place = weather.get("place", {})
        current = weather.get("current", {})
        days = weather.get("forecast", [])[:5]
        lines = [f"Open-Meteo for {place.get('name', destination)}, {place.get('country', '')} "
                 f"({place.get('timezone', 'local time')}). Current conditions at "
                 f"{current.get('time', 'unknown time')}: {current.get('temperature_2m', '?')}°C, "
                 f"feels like {current.get('apparent_temperature', '?')}°C, "
                 f"precipitation {current.get('precipitation', '?')} mm, "
                 f"wind {current.get('wind_speed_10m', '?')} km/h.",
                 "Forecast covers the next five days only; it is not a forecast for later trip dates."]
        lines.extend(f"{day.get('date')}: {day.get('min_c')}–{day.get('max_c')}°C; "
                     f"rain probability {day.get('rain_probability')}%." for day in days)
        lines.append("Source: https://open-meteo.com/ (verify before travel).")
        return "\n".join(lines)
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
    "train": _train_research,
    "stay": _stay_research,
    "weather": _weather_research,
    "budget": _budget_research,
    "knowledge": _knowledge_research,
}


def _execute(name, request, profile):
    with span(name) as event:
        result = SPECIALISTS[name](request, profile)
        if result.startswith(("Live search unavailable", "Web search unavailable", "Web search returned no usable",
                              "Live weather unavailable", "Weather lookup skipped", "Tavily is not")):
            event["status"] = "fallback"
        return result


def run_research(request: str, profile: dict, selected: list[str]) -> dict[str, str]:
    selected = [name for name in SPECIALIST_ORDER if name in selected]
    if not selected:
        return {}

    results: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        futures = {
            pool.submit(copy_context().run, _execute, name, request, profile): name for name in selected
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception:
                results[name] = f"{name.title()} specialist unavailable."
    return {name: results[name] for name in selected}
