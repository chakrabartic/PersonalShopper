"""Catalog orchestrator: the per-turn pipeline behind the chat API.

    hydrate session (Firestore) -> analyze turn (fast tier, structured output)
      -> conversational reply (fast tier)
      -> or catalog search (GroupBy) -> recommendation (fast) | comparison (reasoning)
    -> persist session (Firestore)

Every dependency failure maps to a degradation path that still returns a useful reply;
reasons are reported to clients and logs instead of surfacing as HTTP 5xx.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum

from app.catalog.groupby_adapter import GroupBySearchAdapter
from app.core.clock import utc_now
from app.domain.catalog import CatalogStatus, Product
from app.domain.errors import CatalogUnavailableError, LLMError, SessionStoreError
from app.domain.facets import SearchFacets, ShopperIntent, TurnAnalysis
from app.domain.session import CartItem, SessionState
from app.llm.gemini_gateway import GeminiGateway, ModelTier
from app.orchestrator.prompt_context import format_price, render_catalog_input, render_reply_input
from app.orchestrator.turn_analyzer import TurnAnalyzer
from app.prompts import PromptLibrary, PromptName
from app.session.firestore_repository import FirestoreSessionRepository

logger = logging.getLogger(__name__)

_CONVERSATIONAL_PROMPTS: Mapping[ShopperIntent, PromptName] = {
    ShopperIntent.GREETING: PromptName.GREETING,
    ShopperIntent.FAREWELL: PromptName.FAREWELL,
    # No FAQ knowledge source is integrated yet; like the legacy router, FAQ turns use the
    # fallback generator, which redirects shoppers to official service channels.
    ShopperIntent.FAQ: PromptName.FALLBACK,
    ShopperIntent.FALLBACK: PromptName.FALLBACK,
}


class DegradationReason(StrEnum):
    SESSION_STORE_UNAVAILABLE = "session_store_unavailable"
    SESSION_PERSIST_FAILED = "session_persist_failed"
    ASSISTANT_UNAVAILABLE = "assistant_unavailable"
    CATALOG_UNAVAILABLE = "catalog_unavailable"
    RESPONSE_GENERATION_UNAVAILABLE = "response_generation_unavailable"


@dataclass(frozen=True, slots=True)
class TurnRequest:
    session_id: str
    message: str
    cart: Sequence[CartItem] | None = None


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    intent: ShopperIntent
    reply: str
    products: list[Product]
    applied_facets: SearchFacets | None
    catalog_status: CatalogStatus
    degradation_reasons: tuple[DegradationReason, ...]

    @property
    def degraded(self) -> bool:
        return bool(self.degradation_reasons)


@dataclass(slots=True)
class _TurnDraft:
    intent: ShopperIntent
    reply: str
    products: list[Product] = field(default_factory=list)
    applied_facets: SearchFacets | None = None
    catalog_status: CatalogStatus = CatalogStatus.NOT_REQUESTED


class CatalogOrchestrator:
    def __init__(
        self,
        *,
        analyzer: TurnAnalyzer,
        gateway: GeminiGateway,
        catalog: GroupBySearchAdapter,
        sessions: FirestoreSessionRepository,
        prompts: PromptLibrary,
        session_ttl: timedelta,
        session_max_turns: int,
        max_products: int,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._analyzer = analyzer
        self._gateway = gateway
        self._catalog = catalog
        self._sessions = sessions
        self._prompts = prompts
        self._session_ttl = session_ttl
        self._session_max_turns = session_max_turns
        self._max_products = max_products
        self._clock = clock

    async def handle_turn(self, request: TurnRequest) -> TurnOutcome:
        reasons: list[DegradationReason] = []
        session, hydrated = await self._hydrate(request.session_id, reasons)
        if request.cart is not None:
            session = session.model_copy(update={"cart": list(request.cart)})

        try:
            analysis = await self._analyzer.analyze(session, request.message)
        except LLMError:
            reasons.append(DegradationReason.ASSISTANT_UNAVAILABLE)
            draft = _TurnDraft(
                intent=ShopperIntent.FALLBACK,
                reply=self._prompts.get(PromptName.ASSISTANT_UNAVAILABLE),
            )
        else:
            if analysis.intent is ShopperIntent.PRODUCT_RECOMMENDATION:
                draft = await self._product_turn(session, request.message, analysis, reasons)
            else:
                draft = await self._conversational_turn(session, request.message, analysis.intent, reasons)

        if hydrated:
            await self._persist(session, request.message, draft, reasons)
        else:
            # Writing a freshly started state after a failed read could overwrite the
            # shopper's real history once Firestore recovers; skip persistence instead.
            logger.warning("session_persist_skipped", extra={"reason": "hydration_failed"})

        outcome = TurnOutcome(
            intent=draft.intent,
            reply=draft.reply,
            products=draft.products,
            applied_facets=draft.applied_facets,
            catalog_status=draft.catalog_status,
            degradation_reasons=tuple(reasons),
        )
        logger.info(
            "turn_completed",
            extra={
                "intent": outcome.intent.value,
                "catalog_status": outcome.catalog_status.value,
                "product_count": len(outcome.products),
                "degradation_reasons": [reason.value for reason in reasons],
            },
        )
        return outcome

    async def _hydrate(self, session_id: str, reasons: list[DegradationReason]) -> tuple[SessionState, bool]:
        try:
            return await self._sessions.load(session_id), True
        except SessionStoreError:
            logger.warning("session_hydration_failed", exc_info=True)
            reasons.append(DegradationReason.SESSION_STORE_UNAVAILABLE)
            return SessionState.start(session_id, now=self._clock(), ttl=self._session_ttl), False

    async def _conversational_turn(
        self,
        session: SessionState,
        message: str,
        intent: ShopperIntent,
        reasons: list[DegradationReason],
    ) -> _TurnDraft:
        try:
            reply = await self._gateway.generate_text(
                tier=ModelTier.FAST,
                system_instruction=self._prompts.get(_CONVERSATIONAL_PROMPTS[intent]),
                prompt_input=render_reply_input(session, message),
            )
        except LLMError:
            reasons.append(DegradationReason.ASSISTANT_UNAVAILABLE)
            reply = self._prompts.get(PromptName.ASSISTANT_UNAVAILABLE)
        return _TurnDraft(intent=intent, reply=reply)

    async def _product_turn(
        self,
        session: SessionState,
        message: str,
        analysis: TurnAnalysis,
        reasons: list[DegradationReason],
    ) -> _TurnDraft:
        facets = analysis.facets
        query = (analysis.rewritten_query or "").strip() or message
        try:
            result = await self._catalog.search(query=query, facets=facets)
        except CatalogUnavailableError:
            logger.warning("catalog_degraded", exc_info=True)
            reasons.append(DegradationReason.CATALOG_UNAVAILABLE)
            return _TurnDraft(
                intent=analysis.intent,
                reply=self._prompts.get(PromptName.CATALOG_UNAVAILABLE),
                applied_facets=facets,
                catalog_status=CatalogStatus.UNAVAILABLE,
            )
        if not result.products:
            return _TurnDraft(
                intent=analysis.intent,
                reply=self._prompts.get(PromptName.CATALOG_EMPTY_RESULT),
                applied_facets=facets,
                catalog_status=CatalogStatus.EMPTY,
            )

        shortlist = result.products[: self._max_products]
        # Only explicit comparison requests pay for the reasoning tier; single-list
        # recommendations stay on the fast tier to protect p95 latency.
        compare = analysis.requires_comparison and len(shortlist) >= 2
        tier, prompt = (
            (ModelTier.REASONING, PromptName.PRODUCT_COMPARISON)
            if compare
            else (ModelTier.FAST, PromptName.PRODUCT_RECOMMENDATION)
        )
        try:
            reply = await self._gateway.generate_text(
                tier=tier,
                system_instruction=self._prompts.get(prompt),
                prompt_input=render_catalog_input(
                    session,
                    message,
                    facets=facets,
                    products=shortlist,
                    relaxation_level=result.relaxation_level,
                ),
            )
        except LLMError:
            reasons.append(DegradationReason.RESPONSE_GENERATION_UNAVAILABLE)
            reply = self._product_list_fallback(shortlist)
        return _TurnDraft(
            intent=analysis.intent,
            reply=reply,
            products=shortlist,
            applied_facets=facets,
            catalog_status=result.status,
        )

    async def _persist(
        self,
        session: SessionState,
        message: str,
        draft: _TurnDraft,
        reasons: list[DegradationReason],
    ) -> None:
        updated = session.with_exchange(
            user_text=message,
            assistant_text=draft.reply,
            now=self._clock(),
            ttl=self._session_ttl,
            max_turns=self._session_max_turns,
            preferences=draft.applied_facets if draft.applied_facets is not None else session.preferences,
            # Keep the previous list when nothing new was shown so references such as
            # "la primera" still resolve on the next turn.
            last_results=draft.products or session.last_results,
        )
        try:
            await self._sessions.save(updated)
        except SessionStoreError:
            logger.error("session_persist_failed", exc_info=True)
            reasons.append(DegradationReason.SESSION_PERSIST_FAILED)

    def _product_list_fallback(self, products: Sequence[Product]) -> str:
        lines = [self._prompts.get(PromptName.CATALOG_RESULTS_FALLBACK)]
        lines.extend(
            f"{index}. {product.title} — {format_price(product.price)}"
            for index, product in enumerate(products, start=1)
        )
        return "\n".join(lines)
