"""Tools the agent can call.

Each tool is a plain function with a docstring the LLM reads to decide when to
call it. Tools that need the user id or the long-term store read them from the
running graph's config/store, so the LLM never has to pass them.
"""

from __future__ import annotations

import math
from typing import Literal

import httpx
from langchain_core.tools import BaseTool, tool
from langgraph.config import get_config, get_store

from .data import DESTINATIONS, find_destination
from .models import Itinerary
from .persistence import TripRepository

WEATHER_TIMEOUT_S = 6.0


def _user_id() -> str:
    return get_config().get("configurable", {}).get("user_id", "anonymous")


def _thread_id() -> str:
    return get_config().get("configurable", {}).get("thread_id", "unknown")


# --------------------------------------------------------------------------- search
@tool
def search_destinations(
    interests: list[str] | None = None,
    month: int | None = None,
    max_daily_budget_inr: float | None = None,
    domestic_only: bool = False,
    limit: int = 5,
) -> list[dict]:
    """Find destinations matching interests (e.g. 'beach', 'mountains', 'heritage',
    'vegetarian friendly'), a travel month (1-12) and/or a max per-person daily
    budget in INR. Use this when the user has NOT decided where to go yet."""
    interests = [i.lower() for i in (interests or [])]
    results = []
    for d in DESTINATIONS:
        if domestic_only and d["country"] != "India":
            continue
        if max_daily_budget_inr is not None and d["daily_cost"]["budget"] > max_daily_budget_inr:
            continue
        score = sum(1 for i in interests if any(i in t for t in d["tags"]))
        if month is not None:
            score += 2 if month in d["best_months"] else -1
        results.append((score, d))
    results.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "name": d["name"], "country": d["country"], "tags": d["tags"],
            "good_in_month": (month in d["best_months"]) if month else None,
            "from_inr_per_day": d["daily_cost"]["budget"], "highlights": d["highlights"][:3],
        }
        for _, d in results[: max(1, min(limit, 10))]
    ]


@tool
def get_attractions(destination: str) -> dict:
    """List top attractions and best months for a specific destination."""
    d = find_destination(destination)
    if not d:
        return {"destination": destination, "found": False,
                "message": "Not in the catalogue; suggest attractions from general knowledge and say so."}
    return {"destination": d["name"], "found": True, "highlights": d["highlights"],
            "best_months": d["best_months"], "tags": d["tags"]}


# --------------------------------------------------------------------------- budget
@tool
def estimate_budget(
    destination: str,
    days: int,
    travelers: int = 1,
    style: Literal["budget", "mid", "luxury"] = "mid",
    transport_inr: float = 0,
) -> dict:
    """Estimate total trip cost in INR for stay, food, local travel and
    activities. Pass round-trip transport cost per person if known.
    Figures are rough catalogue estimates, not live prices."""
    days = max(1, days)
    travelers = max(1, travelers)
    d = find_destination(destination)
    if d:
        per_day = d["daily_cost"][style]
        source = "catalogue estimate"
    else:
        per_day = {"budget": 2500, "mid": 5500, "luxury": 14000}[style]
        source = "generic estimate (destination not in catalogue)"
    # Rough split of a per-person daily spend.
    split = {"stay": 0.45, "food": 0.25, "local_transport": 0.15, "activities": 0.15}
    breakdown = {k: round(per_day * v * days * travelers) for k, v in split.items()}
    transport_total = round(transport_inr * travelers)
    subtotal = sum(breakdown.values()) + transport_total
    buffer = math.ceil(subtotal * 0.10)
    return {
        "destination": d["name"] if d else destination, "days": days, "travelers": travelers,
        "style": style, "currency": "INR", "breakdown": breakdown, "transport": transport_total,
        "buffer_10pct": buffer, "total": subtotal + buffer, "per_person": round((subtotal + buffer) / travelers),
        "source": source,
    }


# --------------------------------------------------------------------------- weather
def _geocode(client: httpx.Client, name: str) -> tuple[float, float, str] | None:
    d = find_destination(name)
    if d:
        return d["lat"], d["lon"], d["name"]
    r = client.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": name, "count": 1})
    r.raise_for_status()
    hits = r.json().get("results") or []
    if not hits:
        return None
    return hits[0]["latitude"], hits[0]["longitude"], hits[0]["name"]


@tool
def get_weather(destination: str, days: int = 5) -> dict:
    """Get the daily weather forecast (up to 7 days ahead) for a destination
    using the free Open-Meteo API. For trips further out, use best_months from
    get_attractions instead."""
    days = max(1, min(days, 7))
    try:
        with httpx.Client(timeout=WEATHER_TIMEOUT_S) as client:
            loc = _geocode(client, destination)
            if not loc:
                return {"destination": destination, "available": False, "reason": "location not found"}
            lat, lon, name = loc
            r = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": days,
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                },
            )
            r.raise_for_status()
            daily = r.json()["daily"]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        return {"destination": destination, "available": False, "reason": f"weather service error: {exc.__class__.__name__}"}
    forecast = [
        {"date": dt, "max_c": hi, "min_c": lo, "rain_chance_pct": rain}
        for dt, hi, lo, rain in zip(
            daily["time"], daily["temperature_2m_max"], daily["temperature_2m_min"],
            daily.get("precipitation_probability_max", [None] * len(daily["time"])),
        )
    ]
    return {"destination": name, "available": True, "source": "open-meteo.com", "forecast": forecast}


# --------------------------------------------------------------------------- preferences
PREF_NAMESPACE = ("preferences",)


@tool
def save_preference(key: str, value: str) -> str:
    """Remember a lasting traveler preference across conversations, e.g.
    key='diet' value='vegetarian', key='flights' value='no flights before 9am',
    key='budget_style' value='mid', key='home_city' value='Bengaluru'.
    Only call this when the user states a preference about themselves."""
    store = get_store()
    store.put(("users", _user_id(), *PREF_NAMESPACE), key.strip().lower(), {"value": value})
    return f"Saved preference {key}={value}"


def load_preferences(store, user_id: str) -> dict[str, str]:
    items = store.search(("users", user_id, *PREF_NAMESPACE), limit=50)
    return {item.key: item.value.get("value", "") for item in items}


def save_preferences(store, user_id: str, prefs: dict[str, str]) -> None:
    """Bulk save used by the onboarding form (same namespace the agent uses)."""
    for key, value in prefs.items():
        if value:
            store.put(("users", user_id, *PREF_NAMESPACE), key.strip().lower(), {"value": str(value)})


def delete_preference(store, user_id: str, key: str) -> None:
    store.delete(("users", user_id, *PREF_NAMESPACE), key)


# Conversation list per traveler, so one user can never open another's thread.
THREADS_NAMESPACE = ("threads",)


def register_thread(store, user_id: str, thread_id: str, title: str) -> None:
    ns = ("users", user_id, *THREADS_NAMESPACE)
    if store.get(ns, thread_id) is None:
        store.put(ns, thread_id, {"title": title[:80]})


def list_threads(store, user_id: str) -> list[tuple[str, str, str]]:
    """[(thread_id, title, updated_at_iso)] newest first."""
    items = store.search(("users", user_id, *THREADS_NAMESPACE), limit=100)
    items = sorted(items, key=lambda i: i.updated_at, reverse=True)
    return [(i.key, i.value.get("title", "Untitled"), i.updated_at.isoformat()) for i in items]


@tool
def recall_preferences() -> dict:
    """Return all saved preferences for the current traveler."""
    return load_preferences(get_store(), _user_id())


# --------------------------------------------------------------------------- itinerary
def make_build_itinerary(trips: TripRepository) -> BaseTool:
    @tool("build_itinerary", args_schema=Itinerary)
    def build_itinerary(**itinerary) -> str:
        """Create and save the final day-by-day itinerary. Call this once the
        destination, number of days and rough budget are known. Fill every day
        with morning/afternoon/evening activities and respect saved preferences."""
        plan = Itinerary.model_validate(itinerary)
        trip_id = trips.save(_user_id(), _thread_id(), plan.model_dump())
        return f"Saved trip {trip_id}.\n\n{plan.to_markdown()}"

    return build_itinerary


def make_get_saved_trips(trips: TripRepository) -> BaseTool:
    @tool("get_saved_trips")
    def get_saved_trips(destination: str | None = None, limit: int = 3) -> str:
        """Fetch itineraries this traveler saved earlier (in any conversation),
        newest first. Use when the user asks to show, continue or modify a
        previous plan. Optionally filter by destination."""
        rows = trips.list_for_user(_user_id(), limit=20)
        if destination:
            needle = destination.strip().lower()
            rows = [r for r in rows if needle in str(r.get("destination", "")).lower()]
        if not rows:
            return "No saved itineraries found for this traveler" + (f" matching '{destination}'." if destination else ".")
        out = []
        for r in rows[: max(1, min(limit, 5))]:
            itinerary = r["itinerary"]
            if isinstance(itinerary, str):
                import json as _json

                itinerary = _json.loads(itinerary)
            plan = Itinerary.model_validate(itinerary)
            out.append(f"Saved {str(r['created_at'])[:10]} (trip {r['id']}):\n{plan.to_markdown()}")
        return "\n\n---\n\n".join(out)

    return get_saved_trips


def build_tools(trips: TripRepository) -> list[BaseTool]:
    return [
        search_destinations, get_attractions, estimate_budget, get_weather,
        save_preference, recall_preferences, make_build_itinerary(trips),
        make_get_saved_trips(trips),
    ]


TOOL_NAMES = [
    "search_destinations", "get_attractions", "estimate_budget", "get_weather",
    "save_preference", "recall_preferences", "build_itinerary", "get_saved_trips",
]
