import json
from functools import lru_cache
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from atlasflow.config import get_settings


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    settings = get_settings()
    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Copy .env.example to .env and add a key."
        )

    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0,
    )


def complete(system: str, prompt: str) -> str:
    result = get_llm().invoke(
        [SystemMessage(content=system), HumanMessage(content=prompt)]
    )
    return str(result.content).strip()


def complete_json(system: str, prompt: str) -> dict[str, Any]:
    raw = complete(system, prompt)
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Model response did not contain a JSON object.")
    return json.loads(raw[start : end + 1])
