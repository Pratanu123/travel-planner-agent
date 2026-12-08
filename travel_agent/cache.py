"""Semantic response cache backed by Redis (or memory as a fallback).

How it works: the first user question of a *new* thread is embedded. If a
previously answered question has cosine similarity >= threshold, the cached
answer is returned and the LLM + tools are skipped entirely.

We only cache first-turn questions because later turns depend on the
conversation history, so caching them would return wrong answers.

Storage layout in Redis (kept deliberately simple, no RediSearch module needed):
  semcache:index[:<scope>] -> list of entry ids (newest first, capped); scope =
                             fingerprint of the traveler's preferences
  semcache:entry:<id>     -> hash {question, answer, embedding(json)} with TTL
  session:<thread_id>     -> hash of lightweight session metadata
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Callable, Protocol

import numpy as np

Embedder = Callable[[str], list[float]]

MAX_ENTRIES = 500


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(va @ vb / denom) if denom else 0.0


class KV(Protocol):
    """The tiny subset of Redis we use, so tests can pass a fake."""

    def lrange(self, key, start, end): ...
    def lpush(self, key, *values): ...
    def ltrim(self, key, start, end): ...
    def hgetall(self, key): ...
    def hset(self, key, mapping=None, **kwargs): ...
    def expire(self, key, seconds): ...


class SemanticCache:
    def __init__(self, kv: KV, embed: Embedder, threshold: float = 0.95, ttl_seconds: int = 86400):
        self.kv, self.embed, self.threshold, self.ttl = kv, embed, threshold, ttl_seconds

    @staticmethod
    def _s(v) -> str:
        return v.decode() if isinstance(v, bytes) else v

    @staticmethod
    def _index(scope: str) -> str:
        return f"semcache:index:{scope}" if scope else "semcache:index"

    def lookup(self, question: str, scope: str = "") -> dict | None:
        """Return {'answer', 'question', 'score'} for the best match above threshold.

        `scope` partitions the cache (we pass a fingerprint of the traveler's
        saved preferences) so an answer tailored to one traveler's preferences
        is never served to someone with different ones.
        """
        query_vec = self.embed(question)
        best: dict | None = None
        for entry_id in self.kv.lrange(self._index(scope), 0, MAX_ENTRIES - 1):
            raw = self.kv.hgetall(f"semcache:entry:{self._s(entry_id)}")
            if not raw:
                continue  # expired
            entry = {self._s(k): self._s(v) for k, v in raw.items()}
            score = cosine(query_vec, json.loads(entry["embedding"]))
            if score >= self.threshold and (best is None or score > best["score"]):
                best = {"answer": entry["answer"], "question": entry["question"], "score": score}
        return best

    def store(self, question: str, answer: str, scope: str = "") -> str:
        entry_id = uuid.uuid4().hex
        key = f"semcache:entry:{entry_id}"
        self.kv.hset(key, mapping={
            "question": question, "answer": answer,
            "embedding": json.dumps(self.embed(question)), "created_at": str(time.time()),
        })
        self.kv.expire(key, self.ttl)
        self.kv.lpush(self._index(scope), entry_id)
        self.kv.ltrim(self._index(scope), 0, MAX_ENTRIES - 1)
        return entry_id

    # ---- fast session data -------------------------------------------------
    def touch_session(self, thread_id: str, **fields: str) -> None:
        key = f"session:{thread_id}"
        self.kv.hset(key, mapping={"last_seen": str(time.time()), **fields})
        self.kv.expire(key, 7 * 86400)

    def get_session(self, thread_id: str) -> dict:
        raw = self.kv.hgetall(f"session:{thread_id}") or {}
        return {self._s(k): self._s(v) for k, v in raw.items()}


class InMemoryKV:
    """Minimal Redis stand-in (no TTL enforcement) for local dev and tests."""

    def __init__(self) -> None:
        self.lists: dict[str, list] = {}
        self.hashes: dict[str, dict] = {}

    def lrange(self, key, start, end):
        items = self.lists.get(key, [])
        return items[start: None if end == -1 else end + 1]

    def lpush(self, key, *values):
        self.lists.setdefault(key, [])[:0] = list(reversed(values))

    def ltrim(self, key, start, end):
        self.lists[key] = self.lrange(key, start, end)

    def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    def hset(self, key, mapping=None, **kwargs):
        self.hashes.setdefault(key, {}).update({**(mapping or {}), **kwargs})

    def expire(self, key, seconds):
        return True


def build_cache(redis_url: str | None, embed: Embedder, threshold: float, ttl: int) -> tuple[SemanticCache, str]:
    if redis_url:
        import redis

        return SemanticCache(redis.Redis.from_url(redis_url), embed, threshold, ttl), "redis"
    return SemanticCache(InMemoryKV(), embed, threshold, ttl), "memory"
