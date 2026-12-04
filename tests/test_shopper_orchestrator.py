"""Catalog orchestrator tests with mocked genai.Client, Firestore and GroupBy HTTP boundaries.

Covers: structured facet extraction into GroupBy payloads, multi-turn Firestore session
hydration and mutation, and graceful degradation when the catalog is empty or failing.
"""

import asyncio
import time
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from google.api_core.exceptions import DeadlineExceeded, ServiceUnavailable

from app.catalog.groupby_adapter import build_search_plan
from app.domain.catalog import CatalogStatus, Product, RelaxationLevel
from app.domain.facets import AttributeFacet, SearchFacets, ShopperIntent, TurnAnalysis
from app.domain.session import CartItem, ConversationTurn, SessionState
from app.llm.gemini_gateway import build_genai_client
from app.orchestrator.catalog_orchestrator import DegradationReason, TurnRequest
from app.prompts import PromptName

EMPTY_PAGE: dict[str, Any] = {"totalRecordCount": 0, "records": []}
SHOPPER_MESSAGE = "Busco tenis Nike para correr, azules, talla 28, de menos de 2,500 pesos"


def seed_session(firestore_fake, settings, *, session_id: str, state: SessionState) -> None:
    firestore_fake.documents[(settings.firestore_sessions_collection, session_id)] = state.model_dump(mode="python")


def saved_session(firestore_fake, settings, session_id: str) -> SessionState:
    return SessionState.model_validate(firestore_fake.documents[(settings.firestore_sessions_collection, session_id)])


def exchange(now: datetime, *pairs: tuple[str, str]) -> list[ConversationTurn]:
    turns = []
    for user_text, assistant_text in pairs:
        turns.append(ConversationTurn(role="user", text=user_text, created_at=now))
        turns.append(ConversationTurn(role="assistant", text=assistant_text, created_at=now))
    return turns


# --- Structured facet extraction -> GroupBy payloads -------------------------------------


async def test_natural_language_query_is_extracted_into_groupby_payload(
    orchestrator, genai_stub, groupby_stub, analysis, synthetic_catalog_fixture, settings
):
    genai_stub.structured_responses.append(analysis.product())
    genai_stub.text_responses.append("Te recomiendo los Nike Pegasus 41.")
    groupby_stub.script.append(synthetic_catalog_fixture)

    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-0001", message=SHOPPER_MESSAGE))

    analysis_call = genai_stub.calls[0]
    assert analysis_call["model"] == "gemini-4-hydrogen"
    assert analysis_call["generation_config"] == {"thinking_level": "low"}
    assert analysis_call["store"] is False
    assert analysis_call["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": TurnAnalysis.model_json_schema(),
    }
    assert SHOPPER_MESSAGE in analysis_call["input"]
    sampling_params = {"temperature", "top_p", "top_k"}
    assert not sampling_params & set(analysis_call)
    assert not sampling_params & set(analysis_call["generation_config"])

    [request] = groupby_stub.requests
    assert str(request.url) == "https://search.testcustomer.groupbycloud.com/api/search"
    assert request.headers["Authorization"] == "client-key test-client-key"
    assert request.headers["X-Groupby-Customer-ID"] == "testcustomer"
    payload = groupby_stub.payloads[0]
    assert payload["query"] == "tenis para correr hombre"
    assert (payload["collection"], payload["area"], payload["pageSize"]) == ("products", "Production", 12)
    assert payload["refinements"] == [
        {"type": "Value", "navigationName": "brand", "value": "Nike"},
        {"type": "Value", "navigationName": "category", "value": "Tenis"},
        {"type": "Value", "navigationName": "color", "value": "azul"},
        {"type": "Value", "navigationName": "talla", "value": "28"},
        {"type": "Range", "navigationName": "price", "high": 2500.0},
    ]

    assert outcome.intent is ShopperIntent.PRODUCT_RECOMMENDATION
    assert outcome.catalog_status is CatalogStatus.OK
    assert outcome.applied_facets == SearchFacets(
        category="Tenis",
        brand="Nike",
        price_min=None,
        price_max=2500.0,
        attributes=[AttributeFacet(name="color", value="azul"), AttributeFacet(name="talla", value="28")],
    )
    assert [product.sku for product in outcome.products] == ["SYN-1001", "SYN-1002", "SYN-1003"]
    assert (outcome.products[1].brand, outcome.products[1].price) == ("Nike", 1499.0)
    assert outcome.products[1].image_url == "https://catalog.invalid/img/SYN-1002.jpg"
    assert outcome.products[2].price == 1299.0
    assert outcome.products[0].attributes == {"color": "azul", "talla": "27, 28, 29"}
    assert outcome.reply == "Te recomiendo los Nike Pegasus 41."
    assert not outcome.degraded

    recommendation_call = genai_stub.calls[1]
    assert recommendation_call["model"] == "gemini-4-hydrogen"
    assert "response_format" not in recommendation_call
    assert "[SYN-1001] Tenis Nike Pegasus 41 para correr de hombre" in recommendation_call["input"]
    assert "COINCIDENCIA: exacta" in recommendation_call["input"]


async def test_comparison_requests_are_routed_to_reasoning_tier(
    orchestrator, genai_stub, groupby_stub, analysis, synthetic_catalog_fixture, prompts
):
    genai_stub.structured_responses.append(analysis.product(requires_comparison=True))
    genai_stub.text_responses.append("Para maratón, el Pegasus 41 ofrece más amortiguación.")
    groupby_stub.script.append(synthetic_catalog_fixture)

    outcome = await orchestrator.handle_turn(
        TurnRequest(session_id="session-0002", message="¿Cuál de estos me conviene más para un maratón?")
    )

    comparison_call = genai_stub.calls[1]
    assert comparison_call["model"] == "gemini-4-argon"
    assert comparison_call["generation_config"] == {"thinking_level": "medium"}
    assert comparison_call["system_instruction"] == prompts.get(PromptName.PRODUCT_COMPARISON)
    assert "response_format" not in comparison_call
    assert outcome.reply == "Para maratón, el Pegasus 41 ofrece más amortiguación."
    assert len(outcome.products) == 3


def test_search_plan_without_constraints_issues_a_single_request(settings):
    plan = build_search_plan("regalo para papá", SearchFacets.empty(), settings)

    assert [level for level, _ in plan] == [RelaxationLevel.STRICT]
    assert plan[0][1]["query"] == "regalo para papá"
    assert plan[0][1]["refinements"] == []


def test_genai_client_targets_enterprise_endpoint(settings):
    with patch("app.llm.gemini_gateway.genai.Client") as client_cls:
        client = build_genai_client(settings)

    client_cls.assert_called_once_with(enterprise=True, project="test-project", location="global")
    assert client is client_cls.return_value


# --- Multi-turn Firestore session hydration and mutation ---------------------------------


async def test_session_context_is_hydrated_into_prompt_and_mutated_after_turn(
    orchestrator, genai_stub, groupby_stub, firestore_fake, analysis, synthetic_catalog_fixture, settings, clock
):
    session_id = "session-multi-turn"
    created_at = clock.now - timedelta(minutes=10)
    seed_session(
        firestore_fake,
        settings,
        session_id=session_id,
        state=SessionState(
            session_id=session_id,
            turns=exchange(created_at, ("Hola, busco tenis para correr", "¡Claro! ¿Tienes alguna marca o color preferido?")),
            preferences=SearchFacets(
                category="Tenis",
                brand=None,
                price_min=None,
                price_max=None,
                attributes=[AttributeFacet(name="uso", value="correr")],
            ),
            last_results=[Product(sku="SYN-0900", title="Tenis Adidas Runfalcon 3.0", brand="Adidas", price=1199.0)],
            turn_count=1,
            created_at=created_at,
            updated_at=created_at,
            expires_at=created_at + settings.session_ttl,
        ),
    )
    genai_stub.structured_responses.append(analysis.product())
    genai_stub.text_responses.append("Estas son mis opciones Nike en azul.")
    groupby_stub.script.append(synthetic_catalog_fixture)
    cart = [CartItem(sku="SYN-0500", title="Calcetas deportivas", quantity=2)]

    outcome = await orchestrator.handle_turn(
        TurnRequest(session_id=session_id, message="Que sean Nike azules, talla 28, de menos de 2,500", cart=cart)
    )

    analysis_input = genai_stub.calls[0]["input"]
    assert "Usuario: Hola, busco tenis para correr" in analysis_input
    assert "Iris: ¡Claro! ¿Tienes alguna marca o color preferido?" in analysis_input
    assert '"category": "Tenis"' in analysis_input
    assert "[SYN-0900] Tenis Adidas Runfalcon 3.0" in analysis_input
    assert "- [SYN-0500] x2 Calcetas deportivas" in analysis_input

    [(path, document)] = firestore_fake.writes
    assert path == (settings.firestore_sessions_collection, session_id)
    assert isinstance(document["expires_at"], datetime)
    saved = saved_session(firestore_fake, settings, session_id)
    assert [turn.text for turn in saved.turns] == [
        "Hola, busco tenis para correr",
        "¡Claro! ¿Tienes alguna marca o color preferido?",
        "Que sean Nike azules, talla 28, de menos de 2,500",
        "Estas son mis opciones Nike en azul.",
    ]
    assert saved.turn_count == 2
    assert saved.preferences == outcome.applied_facets
    assert saved.preferences is not None and saved.preferences.brand == "Nike"
    assert [product.sku for product in saved.last_results] == ["SYN-1001", "SYN-1002", "SYN-1003"]
    assert saved.cart == cart
    assert saved.created_at == created_at
    assert saved.updated_at == clock.now
    assert saved.expires_at == clock.now + settings.session_ttl


async def test_expired_session_is_not_rehydrated(
    orchestrator, genai_stub, groupby_stub, firestore_fake, analysis, settings, clock, prompts
):
    session_id = "session-expired"
    stale = clock.now - timedelta(hours=3)
    seed_session(
        firestore_fake,
        settings,
        session_id=session_id,
        state=SessionState(
            session_id=session_id,
            turns=exchange(stale, ("Mensaje anterior", "Respuesta anterior")),
            turn_count=1,
            created_at=stale,
            updated_at=stale,
            expires_at=clock.now - timedelta(minutes=1),
        ),
    )
    genai_stub.structured_responses.append(analysis.conversational(ShopperIntent.GREETING))
    genai_stub.text_responses.append("¡Hola! Soy Iris, tu asistente personal.")

    outcome = await orchestrator.handle_turn(TurnRequest(session_id=session_id, message="Hola"))

    analysis_input = genai_stub.calls[0]["input"]
    assert "Mensaje anterior" not in analysis_input
    assert "CONVERSATION HISTORY:\n(sin historial)" in analysis_input
    assert genai_stub.calls[1]["system_instruction"] == prompts.get(PromptName.GREETING)
    assert outcome.intent is ShopperIntent.GREETING
    assert outcome.catalog_status is CatalogStatus.NOT_REQUESTED
    assert groupby_stub.requests == []
    saved = saved_session(firestore_fake, settings, session_id)
    assert [turn.text for turn in saved.turns] == ["Hola", "¡Hola! Soy Iris, tu asistente personal."]
    assert (saved.turn_count, saved.created_at) == (1, clock.now)


async def test_turn_history_window_is_bounded(orchestrator, genai_stub, firestore_fake, analysis, settings, clock):
    session_id = "session-bounded"
    seed_session(
        firestore_fake,
        settings,
        session_id=session_id,
        state=SessionState(
            session_id=session_id,
            turns=exchange(clock.now, ("u0", "a0"), ("u1", "a1"), ("u2", "a2")),
            turn_count=3,
            created_at=clock.now,
            updated_at=clock.now,
            expires_at=clock.now + settings.session_ttl,
        ),
    )
    genai_stub.structured_responses.append(analysis.conversational(ShopperIntent.FALLBACK))
    genai_stub.text_responses.append("¿Podrías reformular tu pregunta?")

    await orchestrator.handle_turn(TurnRequest(session_id=session_id, message="asdfgh"))

    saved = saved_session(firestore_fake, settings, session_id)
    assert settings.session_max_turns == 6
    assert [turn.text for turn in saved.turns] == ["u1", "a1", "u2", "a2", "asdfgh", "¿Podrías reformular tu pregunta?"]
    assert saved.turn_count == 4


async def test_session_read_outage_degrades_to_stateless_turn_without_overwriting(
    orchestrator, genai_stub, firestore_fake, analysis
):
    firestore_fake.read_error = ServiceUnavailable("firestore unavailable")
    genai_stub.structured_responses.append(analysis.conversational(ShopperIntent.GREETING))
    genai_stub.text_responses.append("¡Hola!")

    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-read-outage", message="Hola"))

    assert outcome.reply == "¡Hola!"
    assert outcome.degradation_reasons == (DegradationReason.SESSION_STORE_UNAVAILABLE,)
    assert firestore_fake.writes == []


async def test_session_write_failure_still_returns_reply(orchestrator, genai_stub, firestore_fake, analysis):
    firestore_fake.write_error = DeadlineExceeded("write deadline exceeded")
    genai_stub.structured_responses.append(analysis.conversational(ShopperIntent.FAREWELL))
    genai_stub.text_responses.append("¡Hasta luego!")

    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-write-outage", message="Adiós"))

    assert outcome.reply == "¡Hasta luego!"
    assert outcome.degradation_reasons == (DegradationReason.SESSION_PERSIST_FAILED,)


# --- Graceful degradation: empty catalog, timeouts and upstream failures ------------------


async def test_zero_results_relax_constraints_then_return_empty_result_message(
    orchestrator, genai_stub, groupby_stub, firestore_fake, analysis, settings, prompts
):
    genai_stub.structured_responses.append(analysis.product())
    groupby_stub.fallback = EMPTY_PAGE

    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-empty", message=SHOPPER_MESSAGE))

    strict, price_only, keywords_only = groupby_stub.payloads
    assert len(strict["refinements"]) == 5
    assert price_only["refinements"] == [{"type": "Range", "navigationName": "price", "high": 2500.0}]
    assert price_only["query"] == "tenis para correr hombre Nike azul 28"
    assert keywords_only["refinements"] == []
    assert keywords_only["query"] == price_only["query"]

    assert outcome.catalog_status is CatalogStatus.EMPTY
    assert outcome.reply == prompts.get(PromptName.CATALOG_EMPTY_RESULT)
    assert outcome.products == []
    assert not outcome.degraded
    assert len(genai_stub.calls) == 1
    saved = saved_session(firestore_fake, settings, "session-empty")
    assert saved.preferences == outcome.applied_facets
    assert saved.last_results == []


async def test_relaxed_results_are_flagged_as_partial_match(
    orchestrator, genai_stub, groupby_stub, analysis, synthetic_catalog_fixture
):
    genai_stub.structured_responses.append(analysis.product())
    genai_stub.text_responses.append("No encontré exactamente esa combinación, pero estas opciones se acercan.")
    groupby_stub.script.extend([EMPTY_PAGE, synthetic_catalog_fixture])

    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-relaxed", message=SHOPPER_MESSAGE))

    assert len(groupby_stub.requests) == 2
    assert outcome.catalog_status is CatalogStatus.RELAXED
    assert "COINCIDENCIA: parcial (solo se respetó el rango de precio" in genai_stub.calls[1]["input"]
    assert not outcome.degraded


async def test_catalog_timeouts_retry_with_backoff_then_degrade(
    orchestrator, genai_stub, groupby_stub, firestore_fake, analysis, settings, prompts, backoff_sleeps
):
    async def read_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("scripted read timeout", request=request)

    genai_stub.structured_responses.append(analysis.product())
    groupby_stub.fallback = read_timeout

    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-timeout", message=SHOPPER_MESSAGE))

    assert len(groupby_stub.requests) == settings.groupby_max_attempts == 3
    assert len(backoff_sleeps) == 2
    assert 0 <= backoff_sleeps[0] <= settings.groupby_backoff_base_seconds
    assert 0 <= backoff_sleeps[1] <= settings.groupby_backoff_base_seconds * 2
    assert outcome.catalog_status is CatalogStatus.UNAVAILABLE
    assert outcome.degradation_reasons == (DegradationReason.CATALOG_UNAVAILABLE,)
    assert outcome.reply == prompts.get(PromptName.CATALOG_UNAVAILABLE)
    assert len(genai_stub.calls) == 1
    assert len(firestore_fake.writes) == 1


@pytest.mark.settings_overrides(groupby_total_timeout_seconds=0.05)
async def test_catalog_deadline_bounds_a_stalled_upstream(orchestrator, genai_stub, groupby_stub, analysis):
    async def stall(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json=EMPTY_PAGE)

    genai_stub.structured_responses.append(analysis.product())
    groupby_stub.fallback = stall

    started = time.perf_counter()
    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-stalled", message=SHOPPER_MESSAGE))

    assert time.perf_counter() - started < 2
    assert outcome.catalog_status is CatalogStatus.UNAVAILABLE
    assert outcome.degradation_reasons == (DegradationReason.CATALOG_UNAVAILABLE,)


async def test_transient_upstream_errors_are_retried(
    orchestrator, genai_stub, groupby_stub, analysis, synthetic_catalog_fixture, backoff_sleeps
):
    genai_stub.structured_responses.append(analysis.product())
    genai_stub.text_responses.append("Te comparto tres opciones.")
    groupby_stub.script.extend([503, synthetic_catalog_fixture])

    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-503", message=SHOPPER_MESSAGE))

    assert len(groupby_stub.requests) == 2
    assert len(backoff_sleeps) == 1
    assert outcome.catalog_status is CatalogStatus.OK
    assert not outcome.degraded


async def test_non_retryable_upstream_errors_fail_fast(orchestrator, genai_stub, groupby_stub, analysis, backoff_sleeps):
    genai_stub.structured_responses.append(analysis.product())
    groupby_stub.script.append(401)

    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-401", message=SHOPPER_MESSAGE))

    assert len(groupby_stub.requests) == 1
    assert backoff_sleeps == []
    assert outcome.catalog_status is CatalogStatus.UNAVAILABLE


async def test_generation_failure_falls_back_to_deterministic_listing(
    orchestrator, genai_stub, groupby_stub, analysis, synthetic_catalog_fixture, prompts
):
    genai_stub.structured_responses.append(analysis.product())
    genai_stub.text_responses.append(RuntimeError("upstream 503"))
    groupby_stub.script.append(synthetic_catalog_fixture)

    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-llm-down", message=SHOPPER_MESSAGE))

    assert outcome.degradation_reasons == (DegradationReason.RESPONSE_GENERATION_UNAVAILABLE,)
    assert outcome.reply.startswith(prompts.get(PromptName.CATALOG_RESULTS_FALLBACK))
    assert "1. Tenis Nike Pegasus 41 para correr de hombre — $2,299.00 MXN" in outcome.reply
    assert outcome.catalog_status is CatalogStatus.OK
    assert len(outcome.products) == 3


async def _stalled_model_call(request: dict[str, Any]) -> str:
    await asyncio.sleep(5)
    return "{}"


@pytest.mark.parametrize(
    "structured_output",
    [
        pytest.param('{"intent": "NOT_A_REAL_INTENT"}', id="schema_violation"),
        pytest.param(
            _stalled_model_call,
            id="timeout",
            marks=pytest.mark.settings_overrides(gemini_fast_timeout_seconds=0.05),
        ),
    ],
)
async def test_turn_analysis_failure_returns_assistant_unavailable(
    orchestrator, genai_stub, groupby_stub, firestore_fake, prompts, structured_output
):
    genai_stub.structured_responses.append(structured_output)

    outcome = await orchestrator.handle_turn(TurnRequest(session_id="session-analysis-down", message="Hola"))

    assert outcome.intent is ShopperIntent.FALLBACK
    assert outcome.reply == prompts.get(PromptName.ASSISTANT_UNAVAILABLE)
    assert outcome.degradation_reasons == (DegradationReason.ASSISTANT_UNAVAILABLE,)
    assert groupby_stub.requests == []
    assert len(firestore_fake.writes) == 1
