"""Fast-tier structured extraction of intent, consolidated facets and a rewritten query."""

from app.domain.facets import TurnAnalysis
from app.domain.session import SessionState
from app.llm.gemini_gateway import GeminiGateway, ModelTier
from app.orchestrator.prompt_context import render_turn_analysis_input
from app.prompts import PromptLibrary, PromptName


class TurnAnalyzer:
    """Single schema-constrained call per turn.

    Intent routing, facet extraction and query rewriting share one fast-tier request:
    the legacy design spent a full model round trip on routing alone before any
    downstream generation could start.
    """

    def __init__(self, gateway: GeminiGateway, prompts: PromptLibrary) -> None:
        self._gateway = gateway
        self._system_instruction = prompts.get(PromptName.TURN_ANALYSIS)

    async def analyze(self, session: SessionState, message: str) -> TurnAnalysis:
        return await self._gateway.generate_structured(
            tier=ModelTier.FAST,
            system_instruction=self._system_instruction,
            prompt_input=render_turn_analysis_input(session, message),
            response_schema=TurnAnalysis,
        )
