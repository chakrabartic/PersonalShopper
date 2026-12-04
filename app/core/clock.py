"""Time source shared by session TTL logic so tests can control 'now'."""

from datetime import UTC, datetime


def utc_now() -> datetime:
    return datetime.now(UTC)
