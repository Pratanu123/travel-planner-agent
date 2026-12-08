"""Traveler accounts for a public demo: unique username + short PIN.

Why not "just search by name"? On a public URL anyone could type someone
else's name and read or overwrite their preferences. A username + PIN keeps
each traveler's preferences, conversations and trips separate without full
auth. Internally everything is keyed by a random user id (UUID), never by the
display name, so two people with the same first name can't collide.

PINs are hashed with scrypt + per-user salt. After MAX_FAILED wrong PINs the
account is locked for LOCK_MINUTES to slow down guessing.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol

USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,30}$")
PIN_RE = re.compile(r"^\d{4,8}$")
MAX_FAILED = 5
LOCK_MINUTES = 15


class AccountError(ValueError):
    """User-facing validation / sign-in error."""


@dataclass
class Account:
    user_id: str
    username: str
    display_name: str


def normalize_username(username: str) -> str:
    return username.strip().lower()


def validate(username: str, pin: str) -> str:
    uname = normalize_username(username)
    if not USERNAME_RE.match(uname):
        raise AccountError("Username must be 3-30 characters: letters, numbers, dot, dash or underscore.")
    if not PIN_RE.match(pin or ""):
        raise AccountError("PIN must be 4 to 8 digits.")
    return uname


def hash_pin(pin: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(pin.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_pin(pin: str, stored: str) -> bool:
    try:
        _, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    candidate = hash_pin(pin, bytes.fromhex(salt_hex)).split("$")[2]
    return hmac.compare_digest(candidate, digest_hex)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class AccountRepository(Protocol):
    def _get(self, username: str) -> dict | None: ...
    def _insert(self, row: dict) -> None: ...
    def _update_attempts(self, username: str, failed: int, locked_until: datetime | None) -> None: ...


class AccountService:
    """Business rules on top of a tiny storage interface."""

    def __init__(self, repo: AccountRepository):
        self.repo = repo

    def exists(self, username: str) -> bool:
        return self.repo._get(normalize_username(username)) is not None

    def register(self, username: str, pin: str, display_name: str = "") -> Account:
        uname = validate(username, pin)
        if self.repo._get(uname):
            raise AccountError("That username is taken. If it's yours, use the \"I've been here before\" tab.")
        row = {
            "user_id": str(uuid.uuid4()), "username": uname,
            "display_name": (display_name or uname).strip()[:60],
            "pin_hash": hash_pin(pin), "failed_attempts": 0, "locked_until": None,
        }
        self.repo._insert(row)
        return Account(row["user_id"], uname, row["display_name"])

    def sign_in(self, username: str, pin: str) -> Account:
        uname = normalize_username(username)
        row = self.repo._get(uname)
        # Same message for unknown user and wrong PIN, so usernames can't be probed via errors.
        generic = AccountError("Username or PIN is incorrect.")
        if not row:
            raise generic
        locked_until = row.get("locked_until")
        if locked_until and locked_until > _now():
            mins = max(1, int((locked_until - _now()).total_seconds() // 60))
            raise AccountError(f"Too many wrong PINs. Try again in about {mins} minute(s).")
        if not verify_pin(pin or "", row["pin_hash"]):
            failed = row.get("failed_attempts", 0) + 1
            lock = _now() + timedelta(minutes=LOCK_MINUTES) if failed >= MAX_FAILED else None
            self.repo._update_attempts(uname, 0 if lock else failed, lock)
            raise generic
        if row.get("failed_attempts") or locked_until:
            self.repo._update_attempts(uname, 0, None)
        return Account(row["user_id"], uname, row["display_name"])


class InMemoryAccountRepository:
    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}

    def _get(self, username: str) -> dict | None:
        row = self.rows.get(username)
        return dict(row) if row else None

    def _insert(self, row: dict) -> None:
        self.rows[row["username"]] = dict(row)

    def _update_attempts(self, username: str, failed: int, locked_until: datetime | None) -> None:
        self.rows[username].update(failed_attempts=failed, locked_until=locked_until)


class PostgresAccountRepository:
    def __init__(self, pool) -> None:
        self._pool = pool

    def _get(self, username: str) -> dict | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "select user_id::text as user_id, username, display_name, pin_hash, failed_attempts, locked_until "
                "from travelers where username = %s", (username,),
            ).fetchone()
        return dict(row) if row else None

    def _insert(self, row: dict) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "insert into travelers (user_id, username, display_name, pin_hash) values (%s, %s, %s, %s)",
                (row["user_id"], row["username"], row["display_name"], row["pin_hash"]),
            )

    def _update_attempts(self, username: str, failed: int, locked_until: datetime | None) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "update travelers set failed_attempts = %s, locked_until = %s where username = %s",
                (failed, locked_until, username),
            )
