"""Turn-analysis contract shared by the Gemini response schema and the catalog layer.

These models are sent verbatim to Gemini as the structured-output JSON schema.
Nullable fields are declared required (no defaults): constrained decoding builds a
smaller grammar for required properties, and the schema stays free of ``default``
keywords. Field descriptions live on scalar/array fields and class docstrings only,
which keeps every ``$ref`` node free of sibling keywords for portable schema compilation.
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, Field


class ShopperIntent(StrEnum):
    """Shopper intent label. Values match the Spanish routing prompt and the eval dataset."""

    GREETING = "INTENCION_SALUDO"
    FAREWELL = "INTENCION_DESPEDIDA"
    PRODUCT_RECOMMENDATION = "INTENCION_RECOMENDACION_PRODUCTO"
    FAQ = "INTENCION_PREGUNTAS_FRECUENTES"
    FALLBACK = "INTENCION_FALLBACK"


class AttributeFacet(BaseModel):
    """A product attribute constraint expressed by the shopper."""

    name: str = Field(description="Attribute name in lowercase Spanish, e.g. 'color', 'talla', 'material'.")
    value: str = Field(description="Requested attribute value, e.g. 'azul', '28', 'piel'.")


class SearchFacets(BaseModel):
    """Consolidated catalog constraints for the shopper's current need."""

    category: str | None = Field(description="Product category or type, e.g. 'Tenis', 'Pantallas', 'Vestidos'.")
    brand: str | None = Field(description="Brand explicitly requested by the shopper; null if none.")
    price_min: float | None = Field(description="Lower price bound in MXN; null if not stated.")
    price_max: float | None = Field(description="Upper price bound in MXN; null if not stated.")
    attributes: list[AttributeFacet] = Field(
        description="Additional constraints such as color, talla, material or resolución."
    )

    @classmethod
    def empty(cls) -> Self:
        return cls(category=None, brand=None, price_min=None, price_max=None, attributes=[])


class TurnAnalysis(BaseModel):
    """Structured interpretation of one shopper turn produced by the fast-tier model."""

    intent: ShopperIntent
    rewritten_query: str | None = Field(
        description=(
            "Self-contained Spanish keyword query for the catalog search engine that merges the "
            "current request with conversation context; null unless intent is "
            "INTENCION_RECOMENDACION_PRODUCTO."
        )
    )
    facets: SearchFacets
    requires_comparison: bool = Field(
        description="True when the shopper asks to compare products or to choose between options."
    )
