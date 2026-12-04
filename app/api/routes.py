"""HTTP routes: v2 typed chat contract, deprecated v1 compatibility shim, health probe."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import ApigeeIdentity, get_orchestrator, require_apigee_identity
from app.api.schemas import ChatRequest, ChatResponse, LegacyChatRequest
from app.core.structured_logging import bind_session_id, correlation_id_var
from app.orchestrator.catalog_orchestrator import CatalogOrchestrator, TurnRequest

logger = logging.getLogger(__name__)

router = APIRouter()

Identity = Annotated[ApigeeIdentity, Depends(require_apigee_identity)]
Orchestrator = Annotated[CatalogOrchestrator, Depends(get_orchestrator)]


@router.get("/v1/healthz", tags=["ops"])
async def healthz() -> dict[str, str]:
    """Liveness probe; unauthenticated and byte-compatible with the v1 response."""
    return {"response": "OK"}


@router.post("/v2/chat", response_model=ChatResponse, tags=["chat"])
async def chat(payload: ChatRequest, identity: Identity, orchestrator: Orchestrator) -> ChatResponse:
    with bind_session_id(payload.session_id):
        # Message text is shopper PII; log its size only.
        logger.info(
            "chat_turn_received",
            extra={"api_version": "v2", "client_id": identity.client_id, "message_chars": len(payload.message)},
        )
        outcome = await orchestrator.handle_turn(
            TurnRequest(session_id=payload.session_id, message=payload.message, cart=payload.cart)
        )
    return ChatResponse.from_outcome(
        outcome, session_id=payload.session_id, correlation_id=correlation_id_var.get()
    )


@router.post("/v1/chat", deprecated=True, tags=["chat"])
async def legacy_chat(payload: LegacyChatRequest, identity: Identity, orchestrator: Orchestrator) -> str:
    """Deprecated v1 contract (``{"query", "sesionId"}`` in, bare reply string out) kept for Apigee consumers mid-migration."""
    with bind_session_id(payload.session_id):
        logger.info(
            "chat_turn_received",
            extra={"api_version": "v1", "client_id": identity.client_id, "message_chars": len(payload.query)},
        )
        outcome = await orchestrator.handle_turn(TurnRequest(session_id=payload.session_id, message=payload.query))
    return outcome.reply
