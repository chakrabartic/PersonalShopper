"""Multi-turn session state persisted in Firestore."""

from datetime import datetime, timedelta
from typing import Literal, Self

from pydantic import BaseModel, Field

from app.domain.catalog import Product
from app.domain.facets import SearchFacets


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str
    created_at: datetime


class CartItem(BaseModel):
    """Cart line supplied by the storefront; used as recommendation context only."""

    sku: str = Field(min_length=1, max_length=64)
    title: str | None = Field(default=None, max_length=200)
    quantity: int = Field(default=1, ge=1, le=99)


class SessionState(BaseModel):
    """Conversation memory for one shopper session.

    Timestamps stay ``datetime`` objects when serialized for Firestore so ``expires_at``
    is stored as a native Timestamp, which Firestore TTL policies require.
    """

    session_id: str
    turns: list[ConversationTurn] = Field(default_factory=list)
    preferences: SearchFacets | None = None
    cart: list[CartItem] = Field(default_factory=list)
    last_results: list[Product] = Field(default_factory=list)
    turn_count: int = 0
    created_at: datetime
    updated_at: datetime
    expires_at: datetime

    @classmethod
    def start(cls, session_id: str, *, now: datetime, ttl: timedelta) -> Self:
        return cls(session_id=session_id, created_at=now, updated_at=now, expires_at=now + ttl)

    def is_expired(self, now: datetime) -> bool:
        return self.expires_at <= now

    def with_exchange(
        self,
        *,
        user_text: str,
        assistant_text: str,
        now: datetime,
        ttl: timedelta,
        max_turns: int,
        preferences: SearchFacets | None,
        last_results: list[Product],
    ) -> Self:
        """Returns the next state after one user/assistant exchange (sliding TTL, bounded history).

        History is truncated to ``max_turns`` to cap both the Firestore document size
        (1 MiB limit) and the prompt tokens spent on every subsequent turn.
        """
        turns = [
            *self.turns,
            ConversationTurn(role="user", text=user_text, created_at=now),
            ConversationTurn(role="assistant", text=assistant_text, created_at=now),
        ]
        return self.model_copy(
            update={
                "turns": turns[-max_turns:],
                "preferences": preferences,
                "last_results": list(last_results),
                "turn_count": self.turn_count + 1,
                "updated_at": now,
                "expires_at": now + ttl,
            }
        )
