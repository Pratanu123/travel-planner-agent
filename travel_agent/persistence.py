"""Durable state: LangGraph checkpointer, long-term Store and trips table.

With DATABASE_URL set (Supabase Postgres), everything is durable:
  * PostgresSaver   -> every graph step is checkpointed (powers replay/fork)
  * PostgresStore   -> long-term user preferences across threads
  * trips table     -> saved itineraries (see migrations/001_init.sql)

Without DATABASE_URL we fall back to in-memory equivalents so the app and
tests run with zero infrastructure.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from .accounts import AccountService, InMemoryAccountRepository, PostgresAccountRepository
from .config import settings


class TripRepository(Protocol):
    def save(self, user_id: str, thread_id: str, itinerary: dict[str, Any]) -> str: ...
    def list_for_user(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]: ...


class InMemoryTripRepository:
    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def save(self, user_id: str, thread_id: str, itinerary: dict[str, Any]) -> str:
        trip_id = str(uuid.uuid4())
        self._rows.append({
            "id": trip_id, "user_id": user_id, "thread_id": thread_id,
            "destination": itinerary.get("destination"), "days": len(itinerary.get("days", [])),
            "itinerary": itinerary, "created_at": datetime.now(timezone.utc).isoformat(),
        })
        return trip_id

    def list_for_user(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = [r for r in self._rows if r["user_id"] == user_id]
        return list(reversed(rows))[:limit]


class PostgresTripRepository:
    def __init__(self, pool) -> None:  # psycopg_pool.ConnectionPool
        self._pool = pool

    def save(self, user_id: str, thread_id: str, itinerary: dict[str, Any]) -> str:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                insert into trips (user_id, thread_id, destination, start_date, days,
                                   total_budget, currency, itinerary)
                values (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                returning id
                """,
                (
                    user_id, thread_id, itinerary.get("destination"), itinerary.get("start_date"),
                    len(itinerary.get("days", [])), itinerary.get("total_budget"),
                    itinerary.get("currency", "INR"), json.dumps(itinerary),
                ),
            ).fetchone()
        return str(row["id"])

    def list_for_user(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "select id, thread_id, destination, days, itinerary, created_at from trips "
                "where user_id = %s order by created_at desc limit %s",
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]


@dataclass
class Persistence:
    checkpointer: BaseCheckpointSaver
    store: BaseStore
    trips: TripRepository
    accounts: AccountService
    backend: str  # "postgres" or "memory"


def build_persistence(database_url: str | None = None) -> Persistence:
    database_url = database_url if database_url is not None else settings.database_url
    if not database_url:
        return Persistence(InMemorySaver(), InMemoryStore(), InMemoryTripRepository(),
                           AccountService(InMemoryAccountRepository()), "memory")

    # Imported lazily so the in-memory path needs no Postgres driver at import time.
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.store.postgres import PostgresStore
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    # prepare_threshold=0 keeps us compatible with Supabase's pgbouncer poolers.
    pool = ConnectionPool(
        conninfo=database_url,
        max_size=5,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    checkpointer = PostgresSaver(pool)
    store = PostgresStore(pool)
    # Idempotent: creates LangGraph's own checkpoint/store tables if missing.
    checkpointer.setup()
    store.setup()
    return Persistence(checkpointer, store, PostgresTripRepository(pool),
                       AccountService(PostgresAccountRepository(pool)), "postgres")
