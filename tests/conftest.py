"""Test doubles for the three external boundaries: genai.Client, Firestore and GroupBy HTTP."""

import copy
import json
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from google import genai
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

from app.bootstrap import build_orchestrator
from app.catalog.groupby_adapter import build_groupby_http_client
from app.config import Settings
from app.domain.facets import SearchFacets, ShopperIntent
from app.orchestrator.catalog_orchestrator import CatalogOrchestrator
from app.prompts import PromptLibrary

FIXTURES_DIR = Path(__file__).parent / "fixtures"
START_TIME = datetime(2026, 12, 1, 18, 0, tzinfo=UTC)

_BASE_SETTINGS: dict[str, Any] = {
    "gcp_project_id": "test-project",
    "groupby_search_url": "https://search.testcustomer.groupbycloud.com/api/search",
    "groupby_customer_id": "testcustomer",
    "groupby_client_key": "test-client-key",
    "apigee_gateway_secret": "test-gateway-secret",
    "session_max_turns": 6,
}


class IsolatedSettings(Settings):
    """Ignores process environment variables and .env files so tests stay hermetic."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


class FakeSnapshot:
    def __init__(self, data: dict[str, Any] | None) -> None:
        self._data = data

    @property
    def exists(self) -> bool:
        return self._data is not None

    def to_dict(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._data)


class FakeDocumentReference:
    def __init__(self, store: "FakeFirestore", path: tuple[str, str]) -> None:
        self._store = store
        self._path = path

    async def get(self, **_: Any) -> FakeSnapshot:
        self._store.reads.append(self._path)
        if self._store.read_error is not None:
            raise self._store.read_error
        return FakeSnapshot(self._store.documents.get(self._path))

    async def set(self, document: dict[str, Any], **_: Any) -> None:
        if self._store.write_error is not None:
            raise self._store.write_error
        self._store.documents[self._path] = copy.deepcopy(document)
        self._store.writes.append((self._path, copy.deepcopy(document)))


class FakeCollectionReference:
    def __init__(self, store: "FakeFirestore", name: str) -> None:
        self._store = store
        self._name = name

    def document(self, document_id: str) -> FakeDocumentReference:
        return FakeDocumentReference(self._store, (self._name, document_id))


class FakeFirestore:
    """In-memory stand-in for the ``firestore.AsyncClient`` collection/document surface."""

    def __init__(self) -> None:
        self.documents: dict[tuple[str, str], dict[str, Any]] = {}
        self.reads: list[tuple[str, str]] = []
        self.writes: list[tuple[tuple[str, str], dict[str, Any]]] = []
        self.read_error: Exception | None = None
        self.write_error: Exception | None = None

    def collection(self, name: str) -> FakeCollectionReference:
        return FakeCollectionReference(self, name)


GenaiScript = dict[str, Any] | str | Exception | Callable[[dict[str, Any]], Awaitable[Any]]


class GenaiStub:
    """``genai.Client`` mock whose ``aio.interactions.create`` replays scripted outputs.

    Schema-constrained calls (those carrying ``response_format``) and free-text calls
    are scripted independently so tests read in pipeline order.
    """

    def __init__(self) -> None:
        self.structured_responses: deque[GenaiScript] = deque()
        self.text_responses: deque[GenaiScript] = deque()
        self.client = MagicMock(spec=genai.Client)
        self.client.aio = MagicMock()
        self.client.aio.interactions.create = AsyncMock(side_effect=self._create)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return [call.kwargs for call in self.client.aio.interactions.create.await_args_list]

    async def _create(self, **request: Any) -> SimpleNamespace:
        queue = self.structured_responses if "response_format" in request else self.text_responses
        if not queue:
            raise AssertionError(f"Unscripted Gemini call to {request.get('model')}")
        item = queue.popleft()
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = await item(request)
        text = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        return SimpleNamespace(id="interaction-test", output_text=text)


GroupByScript = dict[str, Any] | int | Callable[[httpx.Request], Awaitable[httpx.Response]]


class GroupByStub:
    """``httpx.MockTransport`` handler recording GroupBy requests and replaying a script.

    Script items: a dict is a 200 JSON body, an int is an error status, and an async
    callable can raise transport errors or stall. ``fallback`` serves unscripted calls.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.script: deque[GroupByScript] = deque()
        self.fallback: GroupByScript | None = None

    @property
    def payloads(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.script.popleft() if self.script else self.fallback
        if item is None:
            raise AssertionError("Unscripted GroupBy request")
        if isinstance(item, int):
            return httpx.Response(item, json={"error": "scripted failure"})
        if isinstance(item, dict):
            return httpx.Response(200, json=item)
        return await item(request)


class AnalysisFactory:
    """Builds TurnAnalysis JSON payloads as the fast-tier model would emit them."""

    def product(self, *, facets: dict[str, Any] | None = None, **overrides: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "intent": ShopperIntent.PRODUCT_RECOMMENDATION.value,
            "rewritten_query": "tenis para correr hombre",
            "facets": {
                "category": "Tenis",
                "brand": "Nike",
                "price_min": None,
                "price_max": 2500.0,
                "attributes": [{"name": "color", "value": "azul"}, {"name": "talla", "value": "28"}],
                **(facets or {}),
            },
            "requires_comparison": False,
        }
        payload.update(overrides)
        return payload

    def conversational(self, intent: ShopperIntent) -> dict[str, Any]:
        return {
            "intent": intent.value,
            "rewritten_query": None,
            "facets": SearchFacets.empty().model_dump(),
            "requires_comparison": False,
        }


def make_settings(**overrides: Any) -> Settings:
    return IsolatedSettings(**{**_BASE_SETTINGS, **overrides})


@pytest.fixture
def settings_factory() -> Callable[..., Settings]:
    return make_settings


@pytest.fixture
def settings(request: pytest.FixtureRequest) -> Settings:
    marker = request.node.get_closest_marker("settings_overrides")
    return make_settings(**(marker.kwargs if marker else {}))


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(START_TIME)


@pytest.fixture
def prompts() -> PromptLibrary:
    return PromptLibrary.load()


@pytest.fixture
def analysis() -> AnalysisFactory:
    return AnalysisFactory()


@pytest.fixture
def firestore_fake() -> FakeFirestore:
    return FakeFirestore()


@pytest.fixture
def genai_stub() -> GenaiStub:
    return GenaiStub()


@pytest.fixture
def groupby_stub() -> GroupByStub:
    return GroupByStub()


@pytest.fixture
def synthetic_catalog_fixture() -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / "synthetic_catalog_fixture.json").read_text(encoding="utf-8"))


@pytest.fixture
def backoff_sleeps() -> list[float]:
    return []


@pytest.fixture
async def groupby_http_client(settings: Settings, groupby_stub: GroupByStub) -> AsyncIterator[httpx.AsyncClient]:
    client = build_groupby_http_client(settings, transport=httpx.MockTransport(groupby_stub.handler))
    yield client
    await client.aclose()


@pytest.fixture
def orchestrator(
    settings: Settings,
    genai_stub: GenaiStub,
    groupby_http_client: httpx.AsyncClient,
    firestore_fake: FakeFirestore,
    clock: FakeClock,
    prompts: PromptLibrary,
    backoff_sleeps: list[float],
) -> CatalogOrchestrator:
    async def record_backoff(delay: float) -> None:
        backoff_sleeps.append(delay)

    return build_orchestrator(
        settings,
        genai_client=genai_stub.client,
        http_client=groupby_http_client,
        firestore_client=firestore_fake,
        prompts=prompts,
        clock=clock,
        sleep=record_backoff,
    )
