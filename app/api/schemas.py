"""Request/response contracts of the public chat API."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field

from app.domain.catalog import CATALOG_CURRENCY, CatalogStatus, Product
from app.domain.facets import SearchFacets, ShopperIntent
from app.domain.session import CartItem
from app.orchestrator.catalog_orchestrator import TurnOutcome

# Session IDs become Firestore document IDs: no '/', and no leading '.' or '_' (which
# excludes the reserved '.', '..' and '__*__' names).
_SESSION_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: str = Field(min_length=8, max_length=128, pattern=_SESSION_ID_PATTERN)
    message: str = Field(min_length=1, max_length=2000)
    cart: list[CartItem] | None = Field(
        default=None,
        description="Current storefront cart. Omit to keep the stored cart; send [] to clear it.",
    )


class ProductCard(BaseModel):
    sku: str
    title: str
    brand: str | None
    price: float | None
    currency: str = CATALOG_CURRENCY
    url: str | None
    image_url: str | None

    @classmethod
    def from_product(cls, product: Product) -> Self:
        return cls(
            sku=product.sku,
            title=product.title,
            brand=product.brand,
            price=product.price,
            url=product.url,
            image_url=product.image_url,
        )


class ChatResponse(BaseModel):
    session_id: str
    correlation_id: str
    intent: ShopperIntent
    reply: str
    products: list[ProductCard]
    applied_facets: SearchFacets | None
    catalog_status: CatalogStatus
    degraded: bool
    degradation_reasons: list[str]

    @classmethod
    def from_outcome(cls, outcome: TurnOutcome, *, session_id: str, correlation_id: str) -> Self:
        return cls(
            session_id=session_id,
            correlation_id=correlation_id,
            intent=outcome.intent,
            reply=outcome.reply,
            products=[ProductCard.from_product(product) for product in outcome.products],
            applied_facets=outcome.applied_facets,
            catalog_status=outcome.catalog_status,
            degraded=outcome.degraded,
            degradation_reasons=[reason.value for reason in outcome.degradation_reasons],
        )


class LegacyChatRequest(BaseModel):
    """Body of the deprecated v1 endpoint; the ``sesionId`` spelling is kept for wire compatibility."""

    query: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(alias="sesionId", min_length=1, max_length=128, pattern=_SESSION_ID_PATTERN)
