"""Domain-level failures raised by adapters at the edges of the service.

Adapters translate vendor exceptions (google-genai, httpx, google-api-core) into these
types so the orchestrator's degradation policy never depends on SDK error hierarchies.
"""


class PersonalShopperError(Exception):
    """Base class for recoverable dependency failures."""


class LLMError(PersonalShopperError):
    """A Gemini call failed or returned unusable output."""


class LLMTimeoutError(LLMError):
    """A Gemini call exceeded its latency budget."""


class LLMUnavailableError(LLMError):
    """A Gemini call failed at the transport or API level."""


class LLMResponseError(LLMError):
    """Gemini returned empty output or output that violates the response schema."""


class CatalogUnavailableError(PersonalShopperError):
    """GroupBy search failed after retries or exceeded its latency budget."""


class SessionStoreError(PersonalShopperError):
    """Firestore session state could not be read or written."""
