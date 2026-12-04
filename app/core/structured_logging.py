"""Structured JSON logging with request-scoped correlation and session IDs.

Records are emitted as one JSON object per line on stdout, which Cloud Logging ingests
as structured payloads (``severity`` maps to the log level). Context IDs live in
contextvars so they follow the request across awaits without being threaded through
every call signature.
"""

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

correlation_id_var: ContextVar[str] = ContextVar("correlation_id", default="-")
session_id_var: ContextVar[str] = ContextVar("session_id", default="-")

_HANDLER_MARKER = "_personal_shopper_json_handler"
# uvicorn attaches an ANSI-colored duplicate of some messages as ``color_message``.
_STANDARD_RECORD_FIELDS = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime", "color_message"}


class RequestContextFilter(logging.Filter):
    """Stamps the active correlation and session IDs onto every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = correlation_id_var.get()
        record.session_id = session_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    """Serializes records, including ``extra=`` fields, as single-line JSON."""

    def __init__(self, service_name: str) -> None:
        super().__init__()
        self._service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "logger": record.name,
            "service": self._service_name,
            "correlation_id": getattr(record, "correlation_id", correlation_id_var.get()),
            "session_id": getattr(record, "session_id", session_id_var.get()),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD_RECORD_FIELDS and key not in payload:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(*, level: str, service_name: str) -> None:
    """Installs the JSON handler on the root logger (idempotent).

    Existing handlers are left in place so test log capture keeps working; uvicorn's
    loggers are re-routed through the root handler to keep access logs structured.
    """
    root = logging.getLogger()
    root.setLevel(level)
    if not any(getattr(handler, _HANDLER_MARKER, False) for handler in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter(service_name))
        handler.addFilter(RequestContextFilter())
        setattr(handler, _HANDLER_MARKER, True)
        root.addHandler(handler)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True


@contextmanager
def bind_session_id(session_id: str) -> Iterator[None]:
    token = session_id_var.set(session_id)
    try:
        yield
    finally:
        session_id_var.reset(token)
