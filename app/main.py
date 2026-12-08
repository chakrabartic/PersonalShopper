"""ASGI entrypoint: ``uvicorn app.main:create_app --factory``."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.api.middleware import CorrelationIdMiddleware
from app.api.routes import router
from app.bootstrap import build_runtime
from app.config import REFERENCE_PROJECT_ID, Settings, get_settings
from app.core.structured_logging import configure_logging
from app.orchestrator.catalog_orchestrator import CatalogOrchestrator

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    # Clients are created once per instance so HTTP/gRPC connection pools are reused
    # across requests instead of paying connection setup on every turn.
    runtime = build_runtime(settings)
    app.state.orchestrator = runtime.orchestrator
    logger.info(
        "service_started",
        extra={
            "version": __version__,
            "fast_model": settings.gemini_fast_model,
            "reasoning_model": settings.gemini_reasoning_model,
            "apigee_auth_enabled": settings.apigee_auth_enabled,
        },
    )
    try:
        yield
    finally:
        await runtime.aclose()
        logger.info("service_stopped")


def create_app(settings: Settings | None = None, *, orchestrator: CatalogOrchestrator | None = None) -> FastAPI:
    """Application factory. Supplying ``orchestrator`` skips SDK client construction."""
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, service_name=settings.service_name)
    if not settings.apigee_auth_enabled:
        logger.warning("apigee_auth_disabled", extra={"detail": "Acceptable for local development only."})
    if settings.gcp_project_id == REFERENCE_PROJECT_ID:
        logger.warning(
            "gcp_project_fallback_in_use",
            extra={
                "gcp_project_id": REFERENCE_PROJECT_ID,
                "detail": "Set GCP_PROJECT_ID or GOOGLE_CLOUD_PROJECT for deployed environments.",
            },
        )

    app = FastAPI(
        title="PersonalShopper",
        version=__version__,
        lifespan=_lifespan if orchestrator is None else None,
    )
    app.state.settings = settings
    if orchestrator is not None:
        app.state.orchestrator = orchestrator
    app.add_middleware(CorrelationIdMiddleware, header_name=settings.correlation_id_header)
    app.include_router(router)
    return app
