"""Loads system instructions and static fallback copy from ``templates/``.

Static copy (catalog/assistant unavailability messages) is served without a model call
so degraded paths never depend on the dependency that is failing.
"""

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Self

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


class PromptName(StrEnum):
    TURN_ANALYSIS = "turn_analysis"
    GREETING = "hello_generator"
    FAREWELL = "farewell_generator"
    FALLBACK = "fallback_generator"
    PRODUCT_RECOMMENDATION = "product_recommendation"
    PRODUCT_COMPARISON = "product_comparison"
    CATALOG_EMPTY_RESULT = "catalog_empty_result"
    CATALOG_UNAVAILABLE = "catalog_unavailable"
    CATALOG_RESULTS_FALLBACK = "catalog_results_fallback"
    ASSISTANT_UNAVAILABLE = "assistant_unavailable"


class PromptLibrary:
    """Immutable prompt registry, loaded eagerly so a missing file fails at startup."""

    def __init__(self, templates: Mapping[PromptName, str]) -> None:
        missing = set(PromptName) - set(templates)
        if missing:
            raise ValueError(f"Missing prompt templates: {sorted(name.value for name in missing)}")
        self._templates = dict(templates)

    @classmethod
    def load(cls, directory: Path = _TEMPLATE_DIR) -> Self:
        templates: dict[PromptName, str] = {}
        for name in PromptName:
            text = (directory / f"{name.value}.txt").read_text(encoding="utf-8").strip()
            if not text:
                raise ValueError(f"Prompt template {name.value}.txt is empty")
            templates[name] = text
        return cls(templates)

    def get(self, name: PromptName) -> str:
        return self._templates[name]
