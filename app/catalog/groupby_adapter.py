"""Catalog tool layer: GroupBy search adapter with retries and empty-result relaxation."""

import asyncio
import json
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

import httpx

from app.config import Settings
from app.domain.catalog import CatalogSearchResult, Product, RelaxationLevel
from app.domain.errors import CatalogUnavailableError
from app.domain.facets import SearchFacets

logger = logging.getLogger(__name__)

_CUSTOMER_ID_HEADER = "X-Groupby-Customer-ID"
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

Sleep = Callable[[float], Awaitable[None]]
SearchPlan = list[tuple[RelaxationLevel, dict[str, Any]]]


def build_groupby_http_client(
    settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None
) -> httpx.AsyncClient:
    """Pooled HTTP client shared by all requests for the process lifetime.

    Keep-alive pooling avoids a TLS handshake per catalog call; per-attempt timeouts are
    tighter than the overall search budget so a stalled connection leaves room to retry.
    """
    return httpx.AsyncClient(
        transport=transport,
        timeout=httpx.Timeout(
            connect=settings.groupby_connect_timeout_seconds,
            read=settings.groupby_read_timeout_seconds,
            write=settings.groupby_read_timeout_seconds,
            pool=settings.groupby_connect_timeout_seconds,
        ),
        limits=httpx.Limits(
            max_connections=settings.groupby_max_connections,
            max_keepalive_connections=settings.groupby_max_keepalive_connections,
        ),
        headers={
            "Authorization": f"client-key {settings.groupby_client_key.get_secret_value()}",
            _CUSTOMER_ID_HEADER: settings.groupby_customer_id,
            "Accept": "application/json",
        },
    )


def build_search_plan(query: str, facets: SearchFacets, settings: Settings) -> SearchPlan:
    """Builds GroupBy payloads from strict to progressively relaxed constraint sets.

    LLM-extracted facet values seldom match navigation values verbatim (accents, plurals,
    synonyms), so exact ``Value`` refinements are retried as keyword terms before an
    empty result is reported. The numeric price range survives the first relaxation
    because budget is the constraint shoppers least expect to be ignored.
    """
    candidates = [
        _value_refinement(settings.groupby_brand_field, facets.brand),
        _value_refinement(settings.groupby_category_field, facets.category),
        *(_value_refinement(attribute.name.strip().lower(), attribute.value) for attribute in facets.attributes),
    ]
    value_refinements = [refinement for refinement in candidates if refinement is not None]
    price = _price_refinement(settings.groupby_price_field, facets)
    price_refinements = [price] if price is not None else []
    keyword_query = _merge_keywords(
        query, [facets.brand, facets.category, *(attribute.value for attribute in facets.attributes)]
    )

    plan: SearchPlan = []
    seen: set[str] = set()
    for level, level_query, refinements in (
        (RelaxationLevel.STRICT, query, [*value_refinements, *price_refinements]),
        (RelaxationLevel.PRICE_ONLY, keyword_query, price_refinements),
        (RelaxationLevel.KEYWORDS_ONLY, keyword_query, []),
    ):
        fingerprint = json.dumps([level_query, refinements], sort_keys=True)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        plan.append((level, _payload(settings, level_query, refinements)))
    return plan


def parse_search_response(body: dict[str, Any]) -> tuple[list[Product], int]:
    """Normalizes GroupBy records, tolerating both ``allMeta``-wrapped and flat layouts.

    Record layouts differ between GroupBy tenants (Searchandiser ``allMeta`` vs. the
    retail-schema ``priceInfo``/``brands``/``images`` fields); records without an ID or
    title are skipped rather than failing the whole page.
    """
    products: list[Product] = []
    for record in body.get("records") or []:
        if not isinstance(record, dict):
            continue
        meta = record.get("allMeta") if isinstance(record.get("allMeta"), dict) else record
        sku = _first_text(meta, "sku", "id", "productId") or _first_text(record, "id")
        title = _first_text(meta, "title", "name")
        if not sku or not title:
            continue
        products.append(
            Product(
                sku=sku,
                title=title,
                brand=_first_text(meta, "brand") or _first_list_text(meta.get("brands")),
                price=_price(meta),
                url=_first_text(meta, "url", "uri", "productUrl"),
                image_url=_first_text(meta, "imageUrl", "image") or _first_image_uri(meta.get("images")),
                attributes=_attributes(meta.get("attributes")),
            )
        )
    total = body.get("totalRecordCount")
    return products, (total if isinstance(total, int) else len(products))


class GroupBySearchAdapter:
    """Executes a search plan within one latency budget, retrying transient failures."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        settings: Settings,
        *,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._client = http_client
        self._settings = settings
        self._search_url = str(settings.groupby_search_url)
        self._sleep = sleep

    async def search(self, *, query: str, facets: SearchFacets) -> CatalogSearchResult:
        plan = build_search_plan(query, facets, self._settings)
        budget = self._settings.groupby_total_timeout_seconds
        started = time.perf_counter()
        try:
            # One deadline spans every relaxation level and retry so the catalog step has
            # a predictable worst case on the conversational critical path.
            async with asyncio.timeout(budget):
                for level, payload in plan:
                    products, total = parse_search_response(await self._post_with_retry(payload))
                    if products:
                        logger.info(
                            "catalog_search_completed",
                            extra={
                                "relaxation_level": level.value,
                                "result_count": len(products),
                                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                            },
                        )
                        return CatalogSearchResult(products=products, total_count=total, relaxation_level=level)
                    logger.info("catalog_level_empty", extra={"relaxation_level": level.value})
        except TimeoutError as exc:
            raise CatalogUnavailableError(f"GroupBy search exceeded its {budget}s budget") from exc
        return CatalogSearchResult(products=[], total_count=0, relaxation_level=plan[-1][0])

    async def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        max_attempts = self._settings.groupby_max_attempts
        last_error: Exception | None = None
        outcome = "not_attempted"
        for attempt in range(1, max_attempts + 1):
            try:
                response = await self._client.post(self._search_url, json=payload)
            except httpx.TransportError as exc:
                last_error, outcome = exc, f"transport:{type(exc).__name__}"
            else:
                if response.status_code < 400:
                    return _decode(response)
                if response.status_code not in _RETRYABLE_STATUS_CODES:
                    raise CatalogUnavailableError(f"GroupBy rejected the search with HTTP {response.status_code}")
                last_error, outcome = None, f"http_{response.status_code}"
            if attempt < max_attempts:
                delay = self._backoff_delay(attempt)
                logger.warning(
                    "catalog_request_retry",
                    extra={"attempt": attempt, "outcome": outcome, "backoff_s": round(delay, 3)},
                )
                await self._sleep(delay)
        raise CatalogUnavailableError(
            f"GroupBy search failed after {max_attempts} attempts ({outcome})"
        ) from last_error

    def _backoff_delay(self, attempt: int) -> float:
        # Full jitter de-synchronizes retries from concurrent requests during an outage.
        ceiling = min(
            self._settings.groupby_backoff_max_seconds,
            self._settings.groupby_backoff_base_seconds * 2 ** (attempt - 1),
        )
        return random.uniform(0, ceiling)


def _payload(settings: Settings, query: str, refinements: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "query": query,
        "collection": settings.groupby_collection,
        "area": settings.groupby_area,
        "pageSize": settings.groupby_page_size,
        "skip": 0,
        "fields": ["*"],
        "refinements": refinements,
    }


def _value_refinement(navigation_name: str, value: str | None) -> dict[str, Any] | None:
    if not navigation_name or not value or not value.strip():
        return None
    return {"type": "Value", "navigationName": navigation_name, "value": value.strip()}


def _price_refinement(navigation_name: str, facets: SearchFacets) -> dict[str, Any] | None:
    # Open-ended ranges omit the missing bound instead of inventing a sentinel value.
    if facets.price_min is None and facets.price_max is None:
        return None
    refinement: dict[str, Any] = {"type": "Range", "navigationName": navigation_name}
    if facets.price_min is not None:
        refinement["low"] = facets.price_min
    if facets.price_max is not None:
        refinement["high"] = facets.price_max
    return refinement


def _merge_keywords(query: str, terms: Iterable[str | None]) -> str:
    merged = query.strip()
    for term in terms:
        phrase = (term or "").strip()
        if phrase and not re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", merged, re.IGNORECASE):
            merged = f"{merged} {phrase}".strip()
    return merged


def _decode(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError as exc:
        raise CatalogUnavailableError("GroupBy returned a non-JSON body") from exc
    if not isinstance(body, dict):
        raise CatalogUnavailableError("GroupBy returned an unexpected payload shape")
    return body


def _first_text(source: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = source.get(key)
        if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip():
            return str(value).strip()
    return None


def _first_list_text(values: Any) -> str | None:
    if isinstance(values, list) and values and isinstance(values[0], str):
        return values[0]
    return None


def _first_image_uri(images: Any) -> str | None:
    if isinstance(images, list) and images and isinstance(images[0], dict):
        return _first_text(images[0], "uri", "url")
    return None


def _price(meta: dict[str, Any]) -> float | None:
    price_info = meta.get("priceInfo")
    candidates = (meta.get("price"), price_info.get("price") if isinstance(price_info, dict) else None)
    for candidate in candidates:
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            return float(candidate)
        if isinstance(candidate, str):
            try:
                return float(candidate.replace(",", ""))
            except ValueError:
                continue
    return None


def _attributes(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    attributes: dict[str, str] = {}
    for key, value in raw.items():
        if isinstance(value, list):
            value = ", ".join(str(item) for item in value if isinstance(item, (str, int, float)))
        if isinstance(value, (str, int, float)) and not isinstance(value, bool) and str(value):
            attributes[str(key)] = str(value)
    return attributes
