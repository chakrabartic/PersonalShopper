"""Renders session state into the plain-text context blocks consumed by the prompts.

Interactions are created with ``store=False``, so every model call carries an explicit,
bounded context window rendered from Firestore state instead of relying on a
server-side ``previous_interaction_id`` chain.
"""

import json
from collections.abc import Sequence

from app.domain.catalog import CATALOG_CURRENCY, Product, RelaxationLevel
from app.domain.facets import SearchFacets
from app.domain.session import CartItem, ConversationTurn, SessionState

_ROLE_LABELS = {"user": "Usuario", "assistant": "Iris"}
_MATCH_LABELS = {
    RelaxationLevel.STRICT: "exacta (se aplicaron todas las facetas)",
    RelaxationLevel.PRICE_ONLY: "parcial (solo se respetó el rango de precio; marca, categoría y atributos se usaron como palabras clave)",
    RelaxationLevel.KEYWORDS_ONLY: "parcial (búsqueda solo por palabras clave; no se aplicaron filtros)",
}


def format_price(price: float | None) -> str:
    return f"${price:,.2f} {CATALOG_CURRENCY}" if price is not None else "precio no disponible"


def render_history(turns: Sequence[ConversationTurn]) -> str:
    if not turns:
        return "(sin historial)"
    return "\n".join(f"{_ROLE_LABELS[turn.role]}: {turn.text}" for turn in turns)


def render_facets(facets: SearchFacets | None) -> str:
    if facets is None:
        return "(ninguna)"
    return json.dumps(facets.model_dump(exclude_none=True), ensure_ascii=False)


def render_cart(cart: Sequence[CartItem]) -> str:
    if not cart:
        return "(vacío)"
    return "\n".join(f"- [{item.sku}] x{item.quantity} {item.title or ''}".rstrip() for item in cart)


def render_products(products: Sequence[Product]) -> str:
    if not products:
        return "(ninguno)"
    lines = []
    for index, product in enumerate(products, start=1):
        details = [f"marca: {product.brand}" if product.brand else None, f"precio: {format_price(product.price)}"]
        details.extend(f"{name}: {value}" for name, value in product.attributes.items())
        if product.url:
            details.append(f"url: {product.url}")
        lines.append(f"{index}. [{product.sku}] {product.title} | " + " | ".join(d for d in details if d))
    return "\n".join(lines)


def render_turn_analysis_input(session: SessionState, message: str) -> str:
    return "\n".join(
        [
            "CONVERSATION HISTORY:",
            render_history(session.turns),
            "",
            "PREFERENCIAS GUARDADAS:",
            render_facets(session.preferences),
            "",
            "CARRITO:",
            render_cart(session.cart),
            "",
            "ÚLTIMOS PRODUCTOS MOSTRADOS:",
            render_products(session.last_results),
            "",
            f"USER_QUERY: {message}",
        ]
    )


def render_reply_input(session: SessionState, message: str) -> str:
    return "\n".join(["CONVERSATION HISTORY:", render_history(session.turns), "", f"USER_QUERY: {message}"])


def render_catalog_input(
    session: SessionState,
    message: str,
    *,
    facets: SearchFacets,
    products: Sequence[Product],
    relaxation_level: RelaxationLevel,
) -> str:
    return "\n".join(
        [
            "CONVERSATION HISTORY:",
            render_history(session.turns),
            "",
            "FACETAS APLICADAS:",
            render_facets(facets),
            "",
            f"COINCIDENCIA: {_MATCH_LABELS[relaxation_level]}",
            "",
            "CARRITO:",
            render_cart(session.cart),
            "",
            "CATÁLOGO DISPONIBLE:",
            render_products(products),
            "",
            f"USER_QUERY: {message}",
        ]
    )
