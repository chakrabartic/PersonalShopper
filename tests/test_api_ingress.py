"""Ingress-layer tests: Apigee X header validation, correlation IDs, API contracts and settings."""

import logging
from collections.abc import AsyncIterator

import httpx
import pytest
from pydantic import ValidationError

from app.config import REFERENCE_PROJECT_ID, Settings
from app.domain.facets import ShopperIntent
from app.main import create_app

GATEWAY_HEADERS = {"x-apigee-gateway-secret": "test-gateway-secret", "x-apigee-client-id": "storefront-web"}
REQUIRED_SETTINGS = {
    "groupby_search_url": "https://search.testcustomer.groupbycloud.com/api/search",
    "groupby_customer_id": "testcustomer",
    "groupby_client_key": "test-client-key",
    "apigee_gateway_secret": "test-gateway-secret",
}


@pytest.fixture
async def api_client(settings, orchestrator) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings, orchestrator=orchestrator)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        yield client


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="missing_secret"),
        pytest.param({**GATEWAY_HEADERS, "x-apigee-gateway-secret": "wrong-secret"}, id="wrong_secret"),
        pytest.param({"x-apigee-gateway-secret": "test-gateway-secret"}, id="missing_client_id"),
    ],
)
async def test_chat_rejects_requests_that_bypass_apigee(api_client, genai_stub, firestore_fake, headers):
    response = await api_client.post(
        "/v2/chat", json={"session_id": "session-api-0001", "message": "Hola"}, headers=headers
    )

    assert response.status_code == 401
    assert genai_stub.calls == []
    assert firestore_fake.reads == []


async def test_chat_returns_typed_response_and_echoes_correlation_id(api_client, genai_stub, analysis):
    genai_stub.structured_responses.append(analysis.conversational(ShopperIntent.GREETING))
    genai_stub.text_responses.append("¡Hola! Soy Iris.")

    response = await api_client.post(
        "/v2/chat",
        json={"session_id": "session-api-0002", "message": "Hola"},
        headers={**GATEWAY_HEADERS, "x-correlation-id": "corr-0002"},
    )

    assert response.status_code == 200
    assert response.headers["x-correlation-id"] == "corr-0002"
    assert response.json() == {
        "session_id": "session-api-0002",
        "correlation_id": "corr-0002",
        "intent": "INTENCION_SALUDO",
        "reply": "¡Hola! Soy Iris.",
        "products": [],
        "applied_facets": None,
        "catalog_status": "not_requested",
        "degraded": False,
        "degradation_reasons": [],
    }


async def test_unsafe_correlation_ids_are_replaced(api_client):
    response = await api_client.get("/v1/healthz", headers={"x-correlation-id": "contains spaces;and=symbols"})

    assert response.status_code == 200
    assert response.json() == {"response": "OK"}
    issued = response.headers["x-correlation-id"]
    assert issued != "contains spaces;and=symbols"
    assert len(issued) == 32


async def test_legacy_v1_contract_is_preserved(api_client, genai_stub, analysis):
    genai_stub.structured_responses.append(analysis.conversational(ShopperIntent.FAREWELL))
    genai_stub.text_responses.append("¡Hasta pronto!")

    response = await api_client.post(
        "/v1/chat", json={"query": "Adiós", "sesionId": "legacy-session-01"}, headers=GATEWAY_HEADERS
    )

    assert response.status_code == 200
    assert response.json() == "¡Hasta pronto!"


async def test_malformed_session_ids_are_rejected(api_client, genai_stub):
    response = await api_client.post(
        "/v2/chat", json={"session_id": "../other-shopper", "message": "Hola"}, headers=GATEWAY_HEADERS
    )

    assert response.status_code == 422
    assert genai_stub.calls == []


@pytest.mark.settings_overrides(apigee_auth_enabled=False, apigee_gateway_secret=None)
async def test_apigee_validation_can_be_disabled_for_local_development(api_client, genai_stub, analysis):
    genai_stub.structured_responses.append(analysis.conversational(ShopperIntent.GREETING))
    genai_stub.text_responses.append("¡Hola!")

    response = await api_client.post("/v2/chat", json={"session_id": "session-local-01", "message": "Hola"})

    assert response.status_code == 200


def test_settings_require_gateway_secret_when_apigee_auth_is_enabled(settings_factory):
    with pytest.raises(ValidationError, match="APIGEE_GATEWAY_SECRET"):
        settings_factory(apigee_gateway_secret=None)


def test_settings_reject_output_caps_below_gemini_4_floor(settings_factory):
    with pytest.raises(ValidationError):
        settings_factory(gemini_max_output_tokens=8192)


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        pytest.param(
            {"GCP_PROJECT_ID": "explicit-project", "GOOGLE_CLOUD_PROJECT": "ambient-project"},
            "explicit-project",
            id="gcp_project_id_wins",
        ),
        pytest.param({"GOOGLE_CLOUD_PROJECT": "ambient-project"}, "ambient-project", id="google_cloud_project"),
        pytest.param({}, REFERENCE_PROJECT_ID, id="reference_placeholder"),
    ],
)
def test_gcp_project_resolution_order(monkeypatch, environment, expected):
    for name in ("GCP_PROJECT_ID", "GOOGLE_CLOUD_PROJECT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    settings = Settings(_env_file=None, **REQUIRED_SETTINGS)

    assert settings.gcp_project_id == expected


def test_empty_google_cloud_project_fails_fast(monkeypatch):
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, **REQUIRED_SETTINGS)


def test_reference_project_placeholder_is_logged(settings_factory, caplog):
    with caplog.at_level(logging.WARNING):
        create_app(settings_factory(gcp_project_id=REFERENCE_PROJECT_ID))

    assert "gcp_project_fallback_in_use" in caplog.messages
