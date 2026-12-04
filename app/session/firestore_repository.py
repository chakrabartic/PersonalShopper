"""Session memory layer: Firestore-backed multi-turn state with sliding TTL expiry."""

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime, timedelta

from google.api_core.exceptions import GoogleAPIError
from google.cloud import firestore
from pydantic import ValidationError

from app.core.clock import utc_now
from app.domain.errors import SessionStoreError
from app.domain.session import SessionState

logger = logging.getLogger(__name__)


class FirestoreSessionRepository:
    """Loads and stores one document per session in ``collection``.

    Expiry is enforced on read as well as by the Firestore TTL policy on ``expires_at``:
    TTL deletion is asynchronous (typically within 24h of expiry), so a stale document
    can still be returned by ``get`` and must not be rehydrated.

    Writes are last-writer-wins. Turns within a session are serialized by the client UI,
    and a read-modify-write transaction would have to stay open across multi-second model
    calls, where contention retries cost more than the rare lost concurrent turn.
    """

    def __init__(
        self,
        client: firestore.AsyncClient,
        *,
        collection: str,
        ttl: timedelta,
        timeout_seconds: float,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._client = client
        self._collection = collection
        self._ttl = ttl
        self._timeout_seconds = timeout_seconds
        self._clock = clock

    async def load(self, session_id: str) -> SessionState:
        try:
            # Hard deadline: google-api-core's default retry policy can otherwise stretch a
            # degraded read to tens of seconds on the request path.
            async with asyncio.timeout(self._timeout_seconds):
                snapshot = await self._document(session_id).get()
        except (GoogleAPIError, TimeoutError) as exc:
            raise SessionStoreError(f"Failed to read session {session_id}") from exc

        now = self._clock()
        if not snapshot.exists:
            return SessionState.start(session_id, now=now, ttl=self._ttl)
        try:
            state = SessionState.model_validate(snapshot.to_dict())
        except ValidationError:
            logger.warning("session_document_invalid", exc_info=True)
            return SessionState.start(session_id, now=now, ttl=self._ttl)
        if state.is_expired(now):
            logger.info("session_expired", extra={"expired_at": state.expires_at.isoformat()})
            return SessionState.start(session_id, now=now, ttl=self._ttl)
        return state

    async def save(self, state: SessionState) -> None:
        # mode="python" keeps datetimes native so Firestore stores Timestamps (TTL-eligible).
        document = state.model_dump(mode="python")
        try:
            async with asyncio.timeout(self._timeout_seconds):
                await self._document(state.session_id).set(document)
        except (GoogleAPIError, TimeoutError) as exc:
            raise SessionStoreError(f"Failed to write session {state.session_id}") from exc

    def _document(self, session_id: str) -> firestore.AsyncDocumentReference:
        return self._client.collection(self._collection).document(session_id)
