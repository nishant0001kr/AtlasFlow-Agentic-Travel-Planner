import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    tavily_api_key: str
    project_root: Path

    @property
    def integrations(self) -> dict[str, bool]:
        return {
            "groq": bool(self.groq_api_key),
            "tavily_mcp": bool(self.tavily_api_key),
            "open_meteo_mcp": True,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        project_root=PROJECT_ROOT,
    )

