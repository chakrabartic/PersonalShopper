"""FastAPI dependencies: application state accessors and Apigee X request validation."""

import hmac
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from app.config import Settings
from app.orchestrator.catalog_orchestrator import CatalogOrchestrator

_MAX_CLIENT_ID_LENGTH = 128


@dataclass(frozen=True, slots=True)
class ApigeeIdentity:
    client_id: str


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_orchestrator(request: Request) -> CatalogOrchestrator:
    return request.app.state.orchestrator


async def require_apigee_identity(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> ApigeeIdentity:
    """Admits only traffic that traversed the Apigee X proxy.

    Apigee terminates consumer authentication (API key / OAuth) and forwards a shared
    gateway secret plus the resolved developer-app ID. Header names are configuration
    so the proxy contract can change without a code release; Cloud Run ingress should
    additionally be restricted to the Apigee egress path.
    """
    if not settings.apigee_auth_enabled:
        return ApigeeIdentity(client_id="apigee-auth-disabled")

    expected = settings.apigee_gateway_secret.get_secret_value() if settings.apigee_gateway_secret else ""
    presented = request.headers.get(settings.apigee_gateway_secret_header, "")
    # Constant-time comparison avoids leaking the secret through response timing.
    if not expected or not hmac.compare_digest(presented.encode(), expected.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing gateway credentials.")

    client_id = request.headers.get(settings.apigee_client_id_header, "").strip()
    if not client_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Apigee client identity.")
    return ApigeeIdentity(client_id=client_id[:_MAX_CLIENT_ID_LENGTH])
