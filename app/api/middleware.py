"""ASGI middleware binding a correlation ID to each HTTP request."""

import logging
import re
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.structured_logging import correlation_id_var

logger = logging.getLogger(__name__)

# Header values are client-controlled; only propagate IDs that are safe to embed in logs.
_SAFE_CORRELATION_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")


class CorrelationIdMiddleware:
    """Reuses the Apigee-supplied correlation ID (or mints one) and echoes it on responses.

    Implemented as pure ASGI rather than ``BaseHTTPMiddleware`` to avoid an extra task
    per request and so the context variable is visible to the whole downstream stack.
    """

    def __init__(self, app: ASGIApp, header_name: str) -> None:
        self._app = app
        self._header_name = header_name

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        incoming = Headers(scope=scope).get(self._header_name, "")
        correlation_id = incoming if _SAFE_CORRELATION_ID.fullmatch(incoming) else uuid.uuid4().hex
        token = correlation_id_var.set(correlation_id)

        async def send_with_correlation_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).append(self._header_name, correlation_id)
            await send(message)

        try:
            await self._app(scope, receive, send_with_correlation_id)
        except Exception:
            # Logged here, while the correlation ID is still bound, before Starlette's
            # outermost error middleware renders the 500.
            logger.exception("unhandled_request_error")
            raise
        finally:
            correlation_id_var.reset(token)
