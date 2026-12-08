"""Central place for environment-driven settings."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _get(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    return value if value not in ("", None) else default


@dataclass(frozen=True)
class Settings:
    # OpenRouter takes priority when its key is set; otherwise any OpenAI-compatible API.
    openrouter_api_key: str | None = _get("OPENROUTER_API_KEY")
    openai_model: str = _get("LLM_MODEL", _get("OPENAI_MODEL", "gpt-4.1-mini"))
    openai_base_url: str | None = _get(
        "OPENAI_BASE_URL", "https://openrouter.ai/api/v1" if _get("OPENROUTER_API_KEY") else None
    )
    embedding_model: str = _get(
        "EMBEDDING_MODEL",
        "openai/text-embedding-3-small" if _get("OPENROUTER_API_KEY") else "text-embedding-3-small",
    )
    database_url: str | None = _get("DATABASE_URL")
    redis_url: str | None = _get("REDIS_URL")
    cache_threshold: float = float(_get("SEMANTIC_CACHE_THRESHOLD", "0.95"))
    cache_ttl_seconds: int = int(_get("SEMANTIC_CACHE_TTL_SECONDS", "86400"))
    prompt_version: str = _get("PROMPT_VERSION", "v2")
    max_context_tokens: int = int(_get("MAX_CONTEXT_TOKENS", "6000"))
    summarize_after_messages: int = int(_get("SUMMARIZE_AFTER_MESSAGES", "24"))
    langsmith_project: str = _get("LANGSMITH_PROJECT", "travel-planner-agent")

    @property
    def tracing_enabled(self) -> bool:
        return (_get("LANGSMITH_TRACING", "false") or "").lower() == "true" and bool(
            _get("LANGSMITH_API_KEY")
        )


settings = Settings()
