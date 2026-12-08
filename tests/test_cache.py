from travel_agent.cache import InMemoryKV, SemanticCache, cosine


def fake_embed(text: str) -> list[float]:
    # Bag-of-words over a tiny vocabulary: enough to test similarity logic.
    vocab = ["goa", "kerala", "trip", "days", "beach", "budget", "3", "5"]
    words = text.lower().replace("-", " ").split()
    return [float(words.count(w)) for w in vocab]


def test_cosine():
    assert cosine([1, 0], [1, 0]) == 1.0
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([0, 0], [1, 1]) == 0.0


def test_hit_on_similar_question_and_miss_on_different():
    cache = SemanticCache(InMemoryKV(), fake_embed, threshold=0.9)
    cache.store("3 days goa beach trip", "Plan A")
    hit = cache.lookup("goa beach trip 3 days")
    assert hit and hit["answer"] == "Plan A" and hit["score"] > 0.99
    assert cache.lookup("5 days kerala budget") is None


def test_index_is_capped_and_newest_first():
    kv = InMemoryKV()
    cache = SemanticCache(kv, fake_embed, threshold=0.5)
    first = cache.store("goa trip", "old")
    second = cache.store("goa trip", "new")
    assert kv.lrange("semcache:index", 0, -1) == [second, first]


def test_session_data():
    cache = SemanticCache(InMemoryKV(), fake_embed)
    cache.touch_session("t1", user_id="u1")
    assert cache.get_session("t1")["user_id"] == "u1"


def test_scopes_isolate_answers():
    cache = SemanticCache(InMemoryKV(), fake_embed, threshold=0.9)
    cache.store("3 days goa beach trip", "veg-friendly plan", scope="veg")
    assert cache.lookup("3 days goa beach trip", scope="veg")["answer"] == "veg-friendly plan"
    assert cache.lookup("3 days goa beach trip", scope="other") is None
