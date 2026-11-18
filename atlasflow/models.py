from typing import Literal, TypedDict

from pydantic import BaseModel, Field


SpecialistName = Literal["flight", "stay", "weather", "budget", "knowledge"]


class TripProfile(BaseModel):
    origin: str = ""
    destination: str = ""
    duration: str = ""
    budget: str = ""
    travelers: str = ""
    interests: list[str] = Field(default_factory=list)


class RouteDecision(BaseModel):
    allowed: bool = True
    reason: str = ""
    specialists: list[SpecialistName] = Field(default_factory=list)
    profile: TripProfile = Field(default_factory=TripProfile)


class PlanState(TypedDict, total=False):
    request: str
    allowed: bool
    guardrail_reason: str
    specialists: list[str]
    profile: dict
    research: dict[str, str]
    draft: str
    approved: bool
    feedback: str
    final: str
    llm_calls: int


class CreatePlanRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = None


class ReviewRequest(BaseModel):
    approved: bool
    feedback: str = Field(default="", max_length=2000)

