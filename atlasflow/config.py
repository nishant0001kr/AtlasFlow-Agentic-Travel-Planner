import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = field(repr=False)
    groq_model: str
    tavily_api_key: str = field(repr=False)
    project_root: Path

    provider: str = "auto"
    openai_api_key: str = field(default="", repr=False)
    openai_model: str = "gpt-4o-mini"
    openrouter_api_key: str = field(default="", repr=False)
    openrouter_model: str = "openrouter/free"
    anthropic_api_key: str = field(default="", repr=False)
    anthropic_model: str = "claude-haiku-5-5"
    ollama_model: str = "llama3.2:3b"
    langsmith_api_key: str = field(default="", repr=False)

    @property
    def route(self) -> dict[str, str]:
        provider = self.provider
        if provider == "auto":
            provider = ("groq" if self.groq_api_key else "openrouter" if self.openrouter_api_key
                        else "openai" if self.openai_api_key else "anthropic" if self.anthropic_api_key
                        else "ollama")
        models = {"demo": "City guide", "groq": self.groq_model, "openai": self.openai_model,
                  "openrouter": self.openrouter_model, "anthropic": self.anthropic_model,
                  "ollama": self.ollama_model}
        if provider not in models:
            raise ValueError("LLM_PROVIDER must be auto, groq, openrouter, openai, anthropic or ollama")
        return {"provider": provider, "model": models[provider]}

    @property
    def integrations(self) -> dict[str, bool]:
        return {
            "groq": bool(self.groq_api_key),
            "openai": bool(self.openai_api_key),
            "openrouter": bool(self.openrouter_api_key),
            "anthropic": bool(self.anthropic_api_key),
            "tavily_mcp": bool(self.tavily_api_key),
            "open_meteo_mcp": True,
        }


@lru_cache(maxsize=1)
def defaults() -> Settings:
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        project_root=PROJECT_ROOT,
        provider=os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto",
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        openrouter_model=os.getenv("OPENROUTER_MODEL", "openrouter/free").strip(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5").strip(),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b").strip(),
    )



override = ContextVar("provider_settings", default=None)


def get_settings() -> Settings:
    return override.get() or defaults()


def host_enabled():
    return os.getenv("ATLASFLOW_HOST_MODELS") == "1"


def choices():
    models = {"demo": ["City guide"],
              "groq": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"],
              "openai": ["gpt-4o-mini", "gpt-4.1-mini"],
              "openrouter": ["openrouter/free"],
              "anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5"],
              "ollama": [defaults().ollama_model]}
    if host_enabled():
        models = {"auto": [defaults().route["model"]], **models}
    return models
