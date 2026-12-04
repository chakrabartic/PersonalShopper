"""Composition root: wires SDK clients into the layered service graph."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import httpx
from google import genai
from google.cloud import firestore

from app.catalog.groupby_adapter import GroupBySearchAdapter, Sleep, build_groupby_http_client
from app.config import Settings
from app.core.clock import utc_now
from app.llm.gemini_gateway import GeminiGateway, build_genai_client
from app.orchestrator.catalog_orchestrator import CatalogOrchestrator
from app.orchestrator.turn_analyzer import TurnAnalyzer
from app.prompts import PromptLibrary
from app.session.firestore_repository import FirestoreSessionRepository


@dataclass(slots=True)
class ServiceRuntime:
    """Long-lived clients owned by the process; created once per container instance."""

    orchestrator: CatalogOrchestrator
    http_client: httpx.AsyncClient
    genai_client: genai.Client

    async def aclose(self) -> None:
        # Firestore's AsyncClient has no public close(); its gRPC channel ends with the process.
        await self.http_client.aclose()
        await self.genai_client.aio.aclose()


def build_orchestrator(
    settings: Settings,
    *,
    genai_client: genai.Client,
    http_client: httpx.AsyncClient,
    firestore_client: firestore.AsyncClient,
    prompts: PromptLibrary | None = None,
    clock: Callable[[], datetime] = utc_now,
    sleep: Sleep = asyncio.sleep,
) -> CatalogOrchestrator:
    prompts = prompts or PromptLibrary.load()
    gateway = GeminiGateway.from_settings(genai_client, settings)
    return CatalogOrchestrator(
        analyzer=TurnAnalyzer(gateway, prompts),
        gateway=gateway,
        catalog=GroupBySearchAdapter(http_client, settings, sleep=sleep),
        sessions=FirestoreSessionRepository(
            firestore_client,
            collection=settings.firestore_sessions_collection,
            ttl=settings.session_ttl,
            timeout_seconds=settings.firestore_timeout_seconds,
            clock=clock,
        ),
        prompts=prompts,
        session_ttl=settings.session_ttl,
        session_max_turns=settings.session_max_turns,
        max_products=settings.recommendation_max_products,
        clock=clock,
    )


def build_runtime(settings: Settings) -> ServiceRuntime:
    http_client = build_groupby_http_client(settings)
    genai_client = build_genai_client(settings)
    firestore_client = firestore.AsyncClient(project=settings.gcp_project_id, database=settings.firestore_database)
    orchestrator = build_orchestrator(
        settings,
        genai_client=genai_client,
        http_client=http_client,
        firestore_client=firestore_client,
    )
    return ServiceRuntime(orchestrator=orchestrator, http_client=http_client, genai_client=genai_client)
