"""Inference & reasoning engine layer: Gemini 4 through the google-genai Interactions API.

Model tiering keeps the per-turn critical path on the fast tier:

* ``ModelTier.FAST`` (default ``gemini-4-hydrogen``, thinking ``low``): intent and facet
  extraction, query rewriting, conversational replies and single-list recommendations.
* ``ModelTier.REASONING`` (default ``gemini-4-argon``, thinking ``medium``): multi-item
  comparative reasoning, invoked only when the shopper asks to compare products.

Sampling parameters (temperature/top_p/top_k) used by the PaLM 2 / Gemini 1.5 chains are
intentionally absent: Gemini 4 ignores them, and output determinism comes from the
response schema plus ``thinking_level``.
"""

import asyncio
import functools
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeVar

from google import genai
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.domain.errors import LLMResponseError, LLMTimeoutError, LLMUnavailableError

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class ModelTier(StrEnum):
    FAST = "fast"
    REASONING = "reasoning"


@dataclass(frozen=True, slots=True)
class TierConfig:
    model: str
    thinking_level: str
    timeout_seconds: float


def build_genai_client(settings: Settings) -> genai.Client:
    """Creates the process-wide SDK client.

    On Cloud Run the enterprise endpoint (Gemini Enterprise Agent Platform, formerly
    Vertex AI) authenticates with the service account through ADC, so no API key is
    deployed with the service.
    """
    if settings.genai_use_enterprise:
        return genai.Client(
            enterprise=True,
            project=settings.gcp_project_id,
            location=settings.gcp_location,
        )
    api_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
    return genai.Client(api_key=api_key)


@functools.cache
def _json_schema_for(schema: type[BaseModel]) -> dict[str, Any]:
    # JSON Schema generation walks the full model graph; keep it off the per-request path.
    return schema.model_json_schema()


class GeminiGateway:
    """Async facade that applies tier routing, latency budgets and schema enforcement."""

    def __init__(
        self,
        client: genai.Client,
        tiers: Mapping[ModelTier, TierConfig],
        *,
        max_output_tokens: int | None = None,
    ) -> None:
        self._client = client
        self._tiers = dict(tiers)
        self._max_output_tokens = max_output_tokens

    @classmethod
    def from_settings(cls, client: genai.Client, settings: Settings) -> "GeminiGateway":
        return cls(
            client,
            {
                ModelTier.FAST: TierConfig(
                    model=settings.gemini_fast_model,
                    thinking_level=settings.gemini_fast_thinking_level,
                    timeout_seconds=settings.gemini_fast_timeout_seconds,
                ),
                ModelTier.REASONING: TierConfig(
                    model=settings.gemini_reasoning_model,
                    thinking_level=settings.gemini_reasoning_thinking_level,
                    timeout_seconds=settings.gemini_reasoning_timeout_seconds,
                ),
            },
            max_output_tokens=settings.gemini_max_output_tokens,
        )

    async def generate_structured(
        self,
        *,
        tier: ModelTier,
        system_instruction: str,
        prompt_input: str,
        response_schema: type[SchemaT],
    ) -> SchemaT:
        """Runs a schema-constrained call and validates the JSON against ``response_schema``.

        The Pydantic model is passed as the Interactions API ``response_format`` schema
        (the successor of generateContent's ``response_schema``); local validation still
        runs because constraints such as string lengths are not enforced server-side.
        """
        response_format = {
            "type": "text",
            "mime_type": "application/json",
            "schema": _json_schema_for(response_schema),
        }
        text = await self._create(
            tier=tier,
            system_instruction=system_instruction,
            prompt_input=prompt_input,
            response_format=response_format,
        )
        try:
            return response_schema.model_validate_json(text)
        except ValidationError as exc:
            raise LLMResponseError(
                f"{self._tiers[tier].model} output does not match {response_schema.__name__}"
            ) from exc

    async def generate_text(self, *, tier: ModelTier, system_instruction: str, prompt_input: str) -> str:
        return await self._create(
            tier=tier,
            system_instruction=system_instruction,
            prompt_input=prompt_input,
            response_format=None,
        )

    async def _create(
        self,
        *,
        tier: ModelTier,
        system_instruction: str,
        prompt_input: str,
        response_format: dict[str, Any] | None,
    ) -> str:
        config = self._tiers[tier]
        generation_config: dict[str, Any] = {"thinking_level": config.thinking_level}
        if self._max_output_tokens is not None:
            generation_config["max_output_tokens"] = self._max_output_tokens
        request: dict[str, Any] = {
            "model": config.model,
            "system_instruction": system_instruction,
            "input": prompt_input,
            "generation_config": generation_config,
            # Firestore owns conversation state, so server-side storage is disabled: no
            # previous_interaction_id chains, and shopper PII stays out of the
            # Interactions retention window.
            "store": False,
        }
        if response_format is not None:
            request["response_format"] = response_format

        log_fields = {"model": config.model, "tier": tier.value, "structured": response_format is not None}
        started = time.perf_counter()
        try:
            # A hard client-side deadline bounds SDK retries and continuation hops alike.
            async with asyncio.timeout(config.timeout_seconds):
                interaction = await self._client.aio.interactions.create(**request)
        except TimeoutError as exc:
            logger.warning("gemini_call_timeout", extra={**log_fields, "budget_s": config.timeout_seconds})
            raise LLMTimeoutError(f"{config.model} exceeded its {config.timeout_seconds}s budget") from exc
        except Exception as exc:
            # google-genai raises from disjoint hierarchies (google.genai.errors for
            # generateContent, the private google.genai._interactions tree for
            # Interactions) plus raw transport errors; translate them all at this boundary.
            logger.warning("gemini_call_failed", extra=log_fields, exc_info=True)
            raise LLMUnavailableError(f"{config.model} call failed: {type(exc).__name__}") from exc

        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        text = interaction.output_text
        if not text:
            logger.warning("gemini_empty_output", extra={**log_fields, "latency_ms": latency_ms})
            raise LLMResponseError(f"{config.model} returned no text output")
        logger.info("gemini_call_completed", extra={**log_fields, "latency_ms": latency_ms})
        return text
