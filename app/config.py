"""Typed runtime configuration.

Every deployment-specific value (GCP project, Firestore collection, Apigee X header
contract, GroupBy endpoint and credentials, Gemini model routing) is resolved from the
environment so one container image can be promoted unchanged across environments.
Field names map 1:1 to upper-case environment variables (see ``.env.example``).
"""

import os
from datetime import timedelta
from functools import lru_cache
from typing import Literal, Self

from pydantic import AnyHttpUrl, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ThinkingLevel = Literal["low", "medium", "high", "xhigh"]

# Neutral placeholder so no customer project ID is ever committed; create_app() logs a
# warning whenever it is in effect.
REFERENCE_PROJECT_ID = "reference-retail-project"

# Gemini 4 thinking tokens share the max_output_tokens window; caps below 32K truncate
# answers instead of making the model think less (lower thinking_level for that).
_MIN_GEMINI_4_OUTPUT_TOKENS = 32_768


class Settings(BaseSettings):
    """Service configuration resolved from environment variables and an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Service
    service_name: str = "personal-shopper-reference-microservice"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Google Cloud. Resolution order: GCP_PROJECT_ID (environment or .env), then the
    # standard GOOGLE_CLOUD_PROJECT process variable, then the reference placeholder.
    # Defaults are validated, so an empty GOOGLE_CLOUD_PROJECT fails at startup.
    gcp_project_id: str = Field(
        default_factory=lambda: os.environ.get("GOOGLE_CLOUD_PROJECT", REFERENCE_PROJECT_ID),
        min_length=1,
    )
    gcp_location: str = "global"

    # Gemini 4 via google-genai (Interactions API)
    genai_use_enterprise: bool = True
    gemini_api_key: SecretStr | None = None
    gemini_fast_model: str = "gemini-4-hydrogen"
    gemini_fast_thinking_level: ThinkingLevel = "low"
    gemini_fast_timeout_seconds: float = Field(default=8.0, gt=0)
    gemini_reasoning_model: str = "gemini-4-argon"
    gemini_reasoning_thinking_level: ThinkingLevel = "medium"
    gemini_reasoning_timeout_seconds: float = Field(default=25.0, gt=0)
    gemini_max_output_tokens: int | None = Field(default=None, ge=_MIN_GEMINI_4_OUTPUT_TOKENS)
    recommendation_max_products: int = Field(default=5, ge=1, le=10)

    # Firestore session memory
    firestore_database: str = "(default)"
    firestore_sessions_collection: str = "personal_shopper_sessions"
    firestore_timeout_seconds: float = Field(default=2.0, gt=0)
    session_ttl_seconds: int = Field(default=3600, ge=60)
    session_max_turns: int = Field(default=20, ge=2, le=200)

    # GroupBy catalog search
    groupby_search_url: AnyHttpUrl
    groupby_customer_id: str = Field(min_length=1)
    groupby_client_key: SecretStr
    groupby_collection: str = "products"
    groupby_area: str = "Production"
    groupby_page_size: int = Field(default=12, ge=1, le=100)
    groupby_brand_field: str = "brand"
    groupby_category_field: str = "category"
    groupby_price_field: str = "price"
    groupby_connect_timeout_seconds: float = Field(default=1.0, gt=0)
    groupby_read_timeout_seconds: float = Field(default=2.5, gt=0)
    groupby_total_timeout_seconds: float = Field(default=6.0, gt=0)
    groupby_max_attempts: int = Field(default=3, ge=1, le=5)
    groupby_backoff_base_seconds: float = Field(default=0.2, ge=0)
    groupby_backoff_max_seconds: float = Field(default=1.5, ge=0)
    groupby_max_connections: int = Field(default=50, ge=1)
    groupby_max_keepalive_connections: int = Field(default=20, ge=0)

    # Apigee X ingress contract
    apigee_auth_enabled: bool = True
    apigee_gateway_secret_header: str = "x-apigee-gateway-secret"
    apigee_gateway_secret: SecretStr | None = None
    apigee_client_id_header: str = "x-apigee-client-id"
    correlation_id_header: str = "x-correlation-id"

    @model_validator(mode="after")
    def _validate_cross_field_constraints(self) -> Self:
        if self.apigee_auth_enabled and not _has_secret(self.apigee_gateway_secret):
            raise ValueError("APIGEE_GATEWAY_SECRET is required when APIGEE_AUTH_ENABLED is true")
        if not self.genai_use_enterprise and not _has_secret(self.gemini_api_key):
            raise ValueError("GEMINI_API_KEY is required when GENAI_USE_ENTERPRISE is false")
        if self.groupby_backoff_max_seconds < self.groupby_backoff_base_seconds:
            raise ValueError("GROUPBY_BACKOFF_MAX_SECONDS must be >= GROUPBY_BACKOFF_BASE_SECONDS")
        return self

    @property
    def session_ttl(self) -> timedelta:
        return timedelta(seconds=self.session_ttl_seconds)


def _has_secret(value: SecretStr | None) -> bool:
    return value is not None and bool(value.get_secret_value())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings; tests construct ``Settings`` explicitly instead."""
    return Settings()
