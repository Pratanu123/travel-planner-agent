"""Pydantic models used for structured output."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Activity(BaseModel):
    time_of_day: str = Field(description="morning, afternoon or evening")
    title: str
    details: str = ""
    est_cost: float = Field(default=0, ge=0, description="Estimated cost in the trip currency")


class DayPlan(BaseModel):
    day: int = Field(ge=1)
    theme: str = Field(description="One-line theme for the day, e.g. 'Old city and markets'")
    activities: list[Activity] = Field(min_length=1)
    stay_area: str = ""
    food_tips: str = ""


class Itinerary(BaseModel):
    destination: str
    start_date: str | None = Field(default=None, description="ISO date if known, e.g. 2027-01-15")
    travelers: int = Field(default=1, ge=1)
    currency: str = "INR"
    total_budget: float | None = Field(default=None, ge=0)
    days: list[DayPlan] = Field(min_length=1)
    notes: list[str] = Field(default_factory=list, description="Packing, safety or booking notes")

    def to_markdown(self) -> str:
        lines = [f"## {len(self.days)}-day plan for {self.destination}"]
        meta = []
        if self.start_date:
            meta.append(f"Starts {self.start_date}")
        meta.append(f"{self.travelers} traveler(s)")
        if self.total_budget is not None:
            meta.append(f"Budget {self.currency} {self.total_budget:,.0f}")
        lines.append(" · ".join(meta))
        for d in self.days:
            lines.append(f"\n**Day {d.day}: {d.theme}**")
            for a in d.activities:
                cost = f" (~{self.currency} {a.est_cost:,.0f})" if a.est_cost else ""
                details = f" — {a.details}" if a.details else ""
                lines.append(f"- *{a.time_of_day.title()}*: {a.title}{details}{cost}")
            if d.stay_area:
                lines.append(f"- Stay: {d.stay_area}")
            if d.food_tips:
                lines.append(f"- Food: {d.food_tips}")
        if self.notes:
            lines.append("\n**Notes**")
            lines.extend(f"- {n}" for n in self.notes)
        return "\n".join(lines)
