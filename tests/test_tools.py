import httpx
import pytest
from langgraph.store.memory import InMemoryStore

from travel_agent import tools as T
from travel_agent.data import find_destination
from travel_agent.models import Itinerary
from travel_agent.persistence import InMemoryTripRepository


def test_find_destination_partial_and_case_insensitive():
    assert find_destination("kerala")["name"].startswith("Kerala")
    assert find_destination("GOA")["name"] == "Goa"
    assert find_destination("Atlantis") is None


def test_search_destinations_ranks_by_interest_and_month():
    res = T.search_destinations.invoke({"interests": ["beach"], "month": 12, "domestic_only": True, "limit": 3})
    names = [r["name"] for r in res]
    assert "Goa" in names
    assert all(r["country"] == "India" for r in res)
    assert all(r["good_in_month"] for r in res)


def test_search_destinations_respects_budget_cap():
    res = T.search_destinations.invoke({"max_daily_budget_inr": 1500, "limit": 10})
    assert res and all(r["from_inr_per_day"] <= 1500 for r in res)


def test_estimate_budget_math():
    out = T.estimate_budget.invoke({"destination": "Goa", "days": 4, "travelers": 2, "style": "mid", "transport_inr": 6000})
    per_day = 5500
    expected_sub = per_day * 4 * 2 + 6000 * 2
    assert out["total"] == pytest.approx(expected_sub * 1.10, abs=5)
    assert out["per_person"] == round(out["total"] / 2)
    assert out["source"] == "catalogue estimate"


def test_estimate_budget_unknown_destination_is_flagged():
    out = T.estimate_budget.invoke({"destination": "Reykjavik", "days": 3})
    assert "generic" in out["source"]


def test_get_weather_parses_open_meteo(monkeypatch):
    payload = {"daily": {"time": ["2026-12-09", "2026-12-10"], "temperature_2m_max": [31, 30],
                         "temperature_2m_min": [22, 21], "precipitation_probability_max": [5, 40]}}

    def handler(request: httpx.Request):
        assert "api.open-meteo.com" in str(request.url)
        return httpx.Response(200, json=payload)

    real_client = httpx.Client
    monkeypatch.setattr(T.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    out = T.get_weather.invoke({"destination": "Goa", "days": 2})
    assert out["available"] is True
    assert out["forecast"][1] == {"date": "2026-12-10", "max_c": 30, "min_c": 21, "rain_chance_pct": 40}


def test_get_weather_degrades_gracefully(monkeypatch):
    real_client = httpx.Client
    monkeypatch.setattr(T.httpx, "Client", lambda **kw: real_client(
        transport=httpx.MockTransport(lambda r: httpx.Response(503)), **kw))
    out = T.get_weather.invoke({"destination": "Goa"})
    assert out["available"] is False


def test_itinerary_markdown_and_trip_saved(monkeypatch):
    trips = InMemoryTripRepository()
    tool = T.make_build_itinerary(trips)
    monkeypatch.setattr(T, "get_config", lambda: {"configurable": {"user_id": "u1", "thread_id": "t1"}})
    args = {"destination": "Goa", "travelers": 2, "total_budget": 50000,
            "days": [{"day": 1, "theme": "North beaches",
                      "activities": [{"time_of_day": "morning", "title": "Baga beach", "est_cost": 500}]}]}
    out = tool.invoke(args)
    assert "1-day plan for Goa" in out and "Baga beach" in out
    saved = trips.list_for_user("u1")
    assert saved[0]["destination"] == "Goa" and saved[0]["thread_id"] == "t1"


def test_itinerary_validation_rejects_empty_days():
    with pytest.raises(Exception):
        Itinerary.model_validate({"destination": "Goa", "days": []})


def test_preferences_roundtrip(monkeypatch):
    store = InMemoryStore()
    monkeypatch.setattr(T, "get_store", lambda: store)
    monkeypatch.setattr(T, "get_config", lambda: {"configurable": {"user_id": "u42"}})
    T.save_preference.invoke({"key": "Diet", "value": "vegetarian"})
    T.save_preference.invoke({"key": "flights", "value": "no flights before 9am"})
    assert T.recall_preferences.invoke({}) == {"diet": "vegetarian", "flights": "no flights before 9am"}
    # Other users don't see them.
    assert T.load_preferences(store, "someone-else") == {}


def test_get_saved_trips_is_per_user_and_filterable(monkeypatch):
    trips = InMemoryTripRepository()
    plan = lambda dest: {"destination": dest, "days": [{"day": 1, "theme": "t",
                         "activities": [{"time_of_day": "morning", "title": f"{dest} walk"}]}]}
    trips.save("u1", "t1", plan("Ooty"))
    trips.save("u1", "t2", plan("Goa"))
    trips.save("u2", "t3", plan("Kerala (Alleppey & Munnar)"))
    tool = T.make_get_saved_trips(trips)
    monkeypatch.setattr(T, "get_config", lambda: {"configurable": {"user_id": "u1"}})
    out = tool.invoke({})
    assert "Ooty walk" in out and "Goa walk" in out and "Kerala" not in out
    assert out.index("Goa") < out.index("Ooty")  # newest first
    only = tool.invoke({"destination": "ooty"})
    assert "Ooty walk" in only and "Goa walk" not in only
    monkeypatch.setattr(T, "get_config", lambda: {"configurable": {"user_id": "nobody"}})
    assert tool.invoke({}).startswith("No saved itineraries")
