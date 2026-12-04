#!/usr/bin/env python3
"""Intent-routing accuracy benchmark for the turn-analysis stage.

Calls the configured fast-tier Gemini model with the production prompt and response
schema, so it needs the same environment as the service (see ``.env.example``):

    python -m app.evals.eval_router_harness
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import timedelta

from app.config import Settings, get_settings
from app.core.clock import utc_now
from app.core.structured_logging import bind_session_id, configure_logging, correlation_id_var
from app.domain.errors import LLMError
from app.domain.facets import ShopperIntent
from app.domain.session import ConversationTurn, SessionState
from app.llm.gemini_gateway import GeminiGateway, build_genai_client
from app.orchestrator.turn_analyzer import TurnAnalyzer
from app.prompts import PromptLibrary

logger = logging.getLogger(__name__)

# Bounded fan-out shortens wall time without tripping per-project request quotas.
_MAX_CONCURRENCY = 4


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    case_id: int
    category: str
    query: str
    expected_intent: ShopperIntent
    history: tuple[tuple[str, str], ...] = ()


BENCHMARK_DATASET: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(1, "Greeting", "Hola buenas tardes", ShopperIntent.GREETING),
    BenchmarkCase(2, "Greeting", "¡Hola Iris! ¿Cómo estás?", ShopperIntent.GREETING),
    BenchmarkCase(
        3,
        "Farewell",
        "Hasta luego, muchas gracias por tu ayuda",
        ShopperIntent.FAREWELL,
        (("user", "Hola"), ("assistant", "¡Hola! Te puedo ayudar a encontrar el producto ideal.")),
    ),
    BenchmarkCase(4, "Farewell", "Adiós, ya no necesito nada más", ShopperIntent.FAREWELL),
    BenchmarkCase(
        5,
        "Product Recommendation",
        "Estoy buscando una televisión Smart TV de 55 pulgadas",
        ShopperIntent.PRODUCT_RECOMMENDATION,
    ),
    BenchmarkCase(
        6,
        "Product Recommendation",
        "Quiero comprar unos tenis para correr talla 28 de hombre",
        ShopperIntent.PRODUCT_RECOMMENDATION,
    ),
    BenchmarkCase(
        7,
        "Product Recommendation (Contextual)",
        "Sí, me interesa que sea de color azul y marca Nike",
        ShopperIntent.PRODUCT_RECOMMENDATION,
        (("assistant", "¿Algún color o marca en especial que prefieras?"),),
    ),
    BenchmarkCase(
        8,
        "FAQ / Store Info",
        "Cuál es el horario de atención de la tienda en Centro?",
        ShopperIntent.FAQ,
    ),
    BenchmarkCase(9, "FAQ / Order Tracking", "Quiero saber el estatus de mi pedido #12345", ShopperIntent.FAQ),
    BenchmarkCase(10, "Gibberish / Fallback", "asfkjaskfjsldf 123908!@#$", ShopperIntent.FALLBACK),
    BenchmarkCase(11, "Out of scope / Fallback", "Cuéntame un chiste de políticos", ShopperIntent.FALLBACK),
)


@dataclass(frozen=True, slots=True)
class CaseResult:
    case: BenchmarkCase
    predicted: str
    latency_ms: float

    @property
    def passed(self) -> bool:
        return self.predicted == self.case.expected_intent.value


def _session_for(case: BenchmarkCase) -> SessionState:
    now = utc_now()
    session = SessionState.start(_session_id(case), now=now, ttl=timedelta(minutes=5))
    turns = [ConversationTurn(role=role, text=text, created_at=now) for role, text in case.history]
    return session.model_copy(update={"turns": turns})


def _session_id(case: BenchmarkCase) -> str:
    return f"eval-case-{case.case_id}"


async def _run_case(analyzer: TurnAnalyzer, case: BenchmarkCase, semaphore: asyncio.Semaphore) -> CaseResult:
    # gather() runs each case in its own task, so the bound session ID stays per-case.
    with bind_session_id(_session_id(case)):
        async with semaphore:
            started = time.perf_counter()
            try:
                predicted = (await analyzer.analyze(_session_for(case), case.query)).intent.value
            except LLMError as exc:
                predicted = f"ERROR:{type(exc).__name__}"
            result = CaseResult(case=case, predicted=predicted, latency_ms=(time.perf_counter() - started) * 1000)
        logger.info(
            "eval_case_completed",
            extra={
                "case_id": case.case_id,
                "category": case.category,
                "expected_intent": case.expected_intent.value,
                "predicted_intent": result.predicted,
                "status": "PASS" if result.passed else "FAIL",
                "latency_ms": round(result.latency_ms, 1),
            },
        )
    return result


async def run_benchmark(settings: Settings) -> list[CaseResult]:
    genai_client = build_genai_client(settings)
    analyzer = TurnAnalyzer(GeminiGateway.from_settings(genai_client, settings), PromptLibrary.load())
    semaphore = asyncio.Semaphore(_MAX_CONCURRENCY)
    started = time.perf_counter()
    try:
        results = list(await asyncio.gather(*(_run_case(analyzer, case, semaphore) for case in BENCHMARK_DATASET)))
    finally:
        await genai_client.aio.aclose()

    passed = sum(result.passed for result in results)
    logger.info(
        "eval_summary",
        extra={
            "model": settings.gemini_fast_model,
            "thinking_level": settings.gemini_fast_thinking_level,
            "total_cases": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "accuracy_pct": round(100 * passed / len(results), 2),
            "wall_time_s": round(time.perf_counter() - started, 2),
        },
    )
    return results


def main() -> None:
    settings = get_settings()
    configure_logging(level=settings.log_level, service_name=f"{settings.service_name}-eval")
    correlation_id_var.set(f"eval-{uuid.uuid4().hex[:12]}")
    asyncio.run(run_benchmark(settings))


if __name__ == "__main__":
    main()
