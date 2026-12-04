"""Catalog read models returned by the GroupBy adapter."""

from enum import StrEnum

from pydantic import BaseModel, Field

# Prices in the GroupBy collection are published in Mexican pesos.
CATALOG_CURRENCY = "MXN"


class Product(BaseModel):
    """Catalog item normalized from a GroupBy record."""

    sku: str
    title: str
    brand: str | None = None
    price: float | None = None
    url: str | None = None
    image_url: str | None = None
    attributes: dict[str, str] = Field(default_factory=dict)


class RelaxationLevel(StrEnum):
    """How much of the extracted constraint set was enforced when results were found."""

    STRICT = "strict"
    PRICE_ONLY = "price_only"
    KEYWORDS_ONLY = "keywords_only"


class CatalogStatus(StrEnum):
    """Catalog outcome of a turn, surfaced to API clients and logs."""

    NOT_REQUESTED = "not_requested"
    OK = "ok"
    RELAXED = "relaxed"
    EMPTY = "empty"
    UNAVAILABLE = "unavailable"


class CatalogSearchResult(BaseModel):
    """Products for the first relaxation level that returned results (or the last level tried)."""

    products: list[Product]
    total_count: int
    relaxation_level: RelaxationLevel

    @property
    def status(self) -> CatalogStatus:
        if not self.products:
            return CatalogStatus.EMPTY
        if self.relaxation_level is RelaxationLevel.STRICT:
            return CatalogStatus.OK
        return CatalogStatus.RELAXED
