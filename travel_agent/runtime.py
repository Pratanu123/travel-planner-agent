"""Wires LLM, persistence, cache and graph together for the UI and evals."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from .cache import SemanticCache, build_cache
from .config import settings
from .graph import build_graph
from .persistence import Persistence, build_persistence
from .tools import load_preferences, register_thread


def _client_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    if settings.openrouter_api_key:
        kwargs["api_key"] = settings.openrouter_api_key
    return kwargs


def make_llm(temperature: float = 0.2):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=settings.openai_model, temperature=temperature, **_client_kwargs())


def make_embedder():
    from langchain_openai import OpenAIEmbeddings

    kwargs = _client_kwargs()
    if kwargs.get("base_url"):
        # Non-OpenAI endpoints (OpenRouter etc.) expect plain strings, not
        # pre-tokenised arrays, so skip LangChain's client-side tokenisation.
        kwargs["check_embedding_ctx_length"] = False
    emb = OpenAIEmbeddings(model=settings.embedding_model, **kwargs)
    return emb.embed_query


@dataclass
class StreamEvent:
    kind: str  # "token" | "tool_call" | "tool_result" | "cache_hit" | "done"
    data: Any = None


@dataclass
class TravelPlanner:
    persistence: Persistence
    cache: SemanticCache | None
    cache_backend: str
    graph: Any = field(init=False)
    llm: Any = None

    def __post_init__(self) -> None:
        self.llm = self.llm or make_llm()
        p = self.persistence
        self.graph = build_graph(self.llm, p.checkpointer, p.store, p.trips)

    @classmethod
    def from_env(cls) -> "TravelPlanner":
        persistence = build_persistence()
        try:
            cache, backend = build_cache(settings.redis_url, make_embedder(),
                                         settings.cache_threshold, settings.cache_ttl_seconds)
        except Exception:  # cache is an optimisation; never block the app on it
            cache, backend = None, "disabled"
        return cls(persistence=persistence, cache=cache, cache_backend=backend)

    def config(self, thread_id: str, user_id: str, run_id: uuid.UUID | None = None) -> dict:
        cfg: dict[str, Any] = {
            "configurable": {"thread_id": thread_id, "user_id": user_id},
            "metadata": {"prompt_version": settings.prompt_version, "user_id": user_id},
            "tags": [f"prompt:{settings.prompt_version}"],
            "run_name": "travel-planner",
        }
        if run_id:
            cfg["run_id"] = run_id
        return cfg

    def is_new_thread(self, thread_id: str) -> bool:
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return not snap.values.get("messages")

    def stream(self, text: str, thread_id: str, user_id: str,
               run_id: uuid.UUID | None = None) -> Iterator[StreamEvent]:
        """Stream LLM tokens and tool events for one user turn."""
        new_thread = self.is_new_thread(thread_id)
        if new_thread:
            register_thread(self.persistence.store, user_id, thread_id, text)
        scope = self.preference_scope(user_id)
        if new_thread and self.cache:
            hit = self._safe(lambda: self.cache.lookup(text, scope))
            if hit:
                # Record the cached exchange in the thread so history stays consistent.
                self.graph.update_state(
                    {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}},
                    {"messages": [HumanMessage(text), AIMessage(hit["answer"])]},
                    as_node="agent",
                )
                yield StreamEvent("cache_hit", hit)
                yield StreamEvent("done", hit["answer"])
                return

        final = ""
        for mode, payload in self.graph.stream(
            {"messages": [HumanMessage(text)]},
            self.config(thread_id, user_id, run_id),
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                chunk, meta = payload
                if meta.get("langgraph_node") == "agent" and isinstance(chunk, AIMessageChunk) and chunk.content:
                    yield StreamEvent("token", chunk.content if isinstance(chunk.content, str) else str(chunk.content))
            elif mode == "updates":
                for node, update in (payload or {}).items():
                    for msg in (update or {}).get("messages", []) if isinstance(update, dict) else []:
                        if node == "agent" and isinstance(msg, AIMessage):
                            for tc in msg.tool_calls:
                                yield StreamEvent("tool_call", {"name": tc["name"], "args": tc["args"]})
                            if not msg.tool_calls and msg.content:
                                final = msg.content if isinstance(msg.content, str) else str(msg.content)
                        elif node == "tools" and isinstance(msg, ToolMessage):
                            yield StreamEvent("tool_result", {"name": msg.name, "content": str(msg.content)[:1500]})

        if new_thread and self.cache and final:
            self._safe(lambda: self.cache.store(text, final, scope))
        if self.cache:
            self._safe(lambda: self.cache.touch_session(thread_id, user_id=user_id))
        yield StreamEvent("done", final)

    def preference_scope(self, user_id: str) -> str:
        """Same preferences -> same cache partition; different -> isolated."""
        prefs = load_preferences(self.persistence.store, user_id)
        if not prefs:
            return "noprefs"
        return hashlib.sha256(json.dumps(prefs, sort_keys=True).encode()).hexdigest()[:16]

    @staticmethod
    def _safe(fn):
        try:
            return fn()
        except Exception:
            return None
