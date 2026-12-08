"""Small curated destination catalogue.

Costs are rough, illustrative per-person-per-day figures in INR for learning
purposes only. They are NOT live prices. Swap this module for a real data
source (Amadeus, Google Places, your own DB) when you outgrow it.
"""

from __future__ import annotations

DESTINATIONS: list[dict] = [
    {"name": "Goa", "country": "India", "lat": 15.4909, "lon": 73.8278,
     "tags": ["beach", "nightlife", "seafood", "relaxing", "water sports"],
     "best_months": [11, 12, 1, 2, 3],
     "daily_cost": {"budget": 2500, "mid": 5500, "luxury": 14000},
     "highlights": ["Baga & Anjuna beaches", "Old Goa churches", "Fontainhas Latin Quarter", "Dudhsagar Falls", "Saturday night market"]},
    {"name": "Kerala (Alleppey & Munnar)", "country": "India", "lat": 9.4981, "lon": 76.3388,
     "tags": ["backwaters", "nature", "tea gardens", "ayurveda", "relaxing", "vegetarian friendly"],
     "best_months": [9, 10, 11, 12, 1, 2, 3],
     "daily_cost": {"budget": 2200, "mid": 5000, "luxury": 13000},
     "highlights": ["Houseboat on Alleppey backwaters", "Munnar tea estates", "Kathakali show in Kochi", "Fort Kochi heritage walk"]},
    {"name": "Jaipur", "country": "India", "lat": 26.9124, "lon": 75.7873,
     "tags": ["heritage", "forts", "shopping", "culture", "vegetarian friendly"],
     "best_months": [10, 11, 12, 1, 2, 3],
     "daily_cost": {"budget": 1800, "mid": 4500, "luxury": 12000},
     "highlights": ["Amber Fort", "Hawa Mahal", "City Palace", "Johari Bazaar", "Nahargarh sunset"]},
    {"name": "Udaipur", "country": "India", "lat": 24.5854, "lon": 73.7125,
     "tags": ["lakes", "heritage", "romantic", "culture", "vegetarian friendly"],
     "best_months": [9, 10, 11, 12, 1, 2, 3],
     "daily_cost": {"budget": 2000, "mid": 5000, "luxury": 15000},
     "highlights": ["Lake Pichola boat ride", "City Palace", "Bagore ki Haveli dance show", "Sajjangarh sunset"]},
    {"name": "Manali", "country": "India", "lat": 32.2396, "lon": 77.1887,
     "tags": ["mountains", "snow", "adventure", "trekking", "nature"],
     "best_months": [3, 4, 5, 6, 10, 12, 1],
     "daily_cost": {"budget": 1800, "mid": 4200, "luxury": 10000},
     "highlights": ["Solang Valley", "Old Manali cafes", "Hadimba Temple", "Atal Tunnel & Sissu"]},
    {"name": "Rishikesh", "country": "India", "lat": 30.0869, "lon": 78.2676,
     "tags": ["yoga", "spiritual", "rafting", "adventure", "vegetarian friendly", "budget"],
     "best_months": [2, 3, 4, 5, 9, 10, 11],
     "daily_cost": {"budget": 1200, "mid": 3200, "luxury": 9000},
     "highlights": ["Ganga Aarti at Triveni Ghat", "White-water rafting", "Beatles Ashram", "Laxman Jhula"]},
    {"name": "Leh-Ladakh", "country": "India", "lat": 34.1526, "lon": 77.5771,
     "tags": ["mountains", "adventure", "road trip", "monasteries", "high altitude"],
     "best_months": [6, 7, 8, 9],
     "daily_cost": {"budget": 2500, "mid": 5500, "luxury": 12000},
     "highlights": ["Pangong Lake", "Nubra Valley", "Khardung La", "Thiksey Monastery"]},
    {"name": "Coorg", "country": "India", "lat": 12.3375, "lon": 75.8069,
     "tags": ["coffee", "nature", "hills", "relaxing", "weekend getaway"],
     "best_months": [10, 11, 12, 1, 2, 3, 4],
     "daily_cost": {"budget": 2000, "mid": 4800, "luxury": 12000},
     "highlights": ["Abbey Falls", "Coffee plantation walk", "Raja's Seat", "Dubare elephant camp"]},
    {"name": "Pondicherry", "country": "India", "lat": 11.9416, "lon": 79.8083,
     "tags": ["beach", "french quarter", "cafes", "relaxing", "weekend getaway"],
     "best_months": [10, 11, 12, 1, 2, 3],
     "daily_cost": {"budget": 1800, "mid": 4200, "luxury": 10000},
     "highlights": ["White Town walk", "Auroville", "Paradise Beach", "Promenade sunrise"]},
    {"name": "Varanasi", "country": "India", "lat": 25.3176, "lon": 82.9739,
     "tags": ["spiritual", "heritage", "culture", "food", "vegetarian friendly", "budget"],
     "best_months": [10, 11, 12, 1, 2, 3],
     "daily_cost": {"budget": 1300, "mid": 3500, "luxury": 9000},
     "highlights": ["Dashashwamedh Ghat aarti", "Sunrise boat ride", "Sarnath", "Kashi street food walk"]},
    {"name": "Andaman (Havelock)", "country": "India", "lat": 11.9761, "lon": 92.9876,
     "tags": ["beach", "scuba", "islands", "nature", "honeymoon"],
     "best_months": [11, 12, 1, 2, 3, 4],
     "daily_cost": {"budget": 3500, "mid": 7500, "luxury": 18000},
     "highlights": ["Radhanagar Beach", "Scuba at Elephant Beach", "Cellular Jail light show", "Neil Island"]},
    {"name": "Darjeeling", "country": "India", "lat": 27.0410, "lon": 88.2663,
     "tags": ["mountains", "tea gardens", "toy train", "nature", "hills"],
     "best_months": [3, 4, 5, 10, 11],
     "daily_cost": {"budget": 1700, "mid": 4000, "luxury": 10000},
     "highlights": ["Tiger Hill sunrise", "Himalayan toy train", "Happy Valley tea estate", "Batasia Loop"]},
    {"name": "Bali", "country": "Indonesia", "lat": -8.4095, "lon": 115.1889,
     "tags": ["beach", "temples", "international", "honeymoon", "nature", "vegetarian friendly"],
     "best_months": [4, 5, 6, 7, 8, 9],
     "daily_cost": {"budget": 3500, "mid": 8000, "luxury": 20000},
     "highlights": ["Ubud rice terraces", "Uluwatu temple sunset", "Nusa Penida day trip", "Mount Batur sunrise trek"]},
    {"name": "Bangkok", "country": "Thailand", "lat": 13.7563, "lon": 100.5018,
     "tags": ["city", "street food", "shopping", "nightlife", "international", "budget"],
     "best_months": [11, 12, 1, 2],
     "daily_cost": {"budget": 3000, "mid": 7000, "luxury": 18000},
     "highlights": ["Grand Palace", "Wat Arun", "Chatuchak market", "Chao Phraya river cruise"]},
    {"name": "Dubai", "country": "UAE", "lat": 25.2048, "lon": 55.2708,
     "tags": ["city", "luxury", "shopping", "desert", "international"],
     "best_months": [11, 12, 1, 2, 3],
     "daily_cost": {"budget": 6000, "mid": 12000, "luxury": 30000},
     "highlights": ["Burj Khalifa", "Desert safari", "Dubai Mall & fountain", "Old Dubai souks by abra"]},
]

FALLBACK_CLIMATE = {
    "default": "Typical seasonal weather; check a forecast 3–5 days before travel.",
}


def find_destination(name: str) -> dict | None:
    """Case-insensitive lookup that also matches partial names ('kerala', 'leh')."""
    needle = name.strip().lower()
    for dest in DESTINATIONS:
        if needle == dest["name"].lower():
            return dest
    for dest in DESTINATIONS:
        if needle in dest["name"].lower() or dest["name"].lower().split(" (")[0] in needle:
            return dest
    return None
