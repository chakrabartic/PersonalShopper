# PersonalShopper

PersonalShopper powers **Iris**, the Spanish-language conversational shopping assistant for the Liverpool department-store catalog. Each turn is interpreted by Gemini 4 into a structured search intent, resolved against the GroupBy catalog, and answered with grounded recommendations, while multi-turn context lives in Cloud Firestore.

## Q4 2026 Architecture Modernization Note

> [!IMPORTANT]
> PersonalShopper was originally built in 2024–2025 for the Liverpool customer delivery as LangChain chains over PaLM 2 (`text-bison`) and Gemini 1.5 (`gemini-1.5-pro-preview-0409`) on the Vertex AI SDK. In Q4 2026 it was refactored to target **Gemini 4** through the unified `google-genai` SDK (Interactions API), with async FastAPI orchestration, Firestore session persistence and GroupBy catalog integration. The pre-migration code is preserved at git tag `v1.0-2025-baseline`.

| Area | 2024–2025 baseline | Q4 2026 |
| --- | --- | --- |
| Inference | LangChain `VertexAI` completions, one Gemini 1.5 preview model for every step | `google-genai` Interactions API with a fast tier and a reasoning tier of Gemini 4 |
| Model output | Free-text intent label matched by string comparison | Pydantic schema-constrained JSON (`TurnAnalysis`): intent, search facets, rewritten query |
| Routing | Product-recommendation and FAQ intents silently fell through to the fallback reply | Product turns run catalog search plus recommendation or comparison |
| Reply context | Greeting, farewell and fallback templates had no input variables, so replies never saw the shopper's message | Every reply receives the rendered conversation history and current message |
| I/O model | Blocking chain calls inside `async` endpoints (stalled the event loop) | End-to-end async: pooled `httpx.AsyncClient`, Firestore `AsyncClient`, `client.aio` |
| Conversation state | None (history hardcoded to an empty list) | Firestore sessions with bounded history and sliding TTL |
| Configuration | GCP project ID and model names hardcoded | Typed Pydantic `Settings` (`app/config.py`) and `.env.example` |
| Ingress | Unauthenticated | Apigee X gateway-secret and client-ID validation, correlation IDs |
| Observability | `print()` | Structured JSON logs carrying correlation and session IDs |
| Runtime | Python 3.9 image running as root, with unused system packages (ffmpeg, libsm6, libxext6) | Python 3.12 slim image (google-genai 3.x requires 3.11+), non-root user, `$PORT`-aware entrypoint |

> [!NOTE]
> **Model IDs.** The modernization brief named `gemini-4-flash` and `gemini-4-pro`, which are not published model codes. The Gemini 4 family ships as `gemini-4-hydrogen`, `gemini-4-argon`, `gemini-4-neon` and `gemini-4-carbon`. The low-latency ("flash") role defaults to **`gemini-4-hydrogen`** and the comparative-reasoning ("pro") role to **`gemini-4-argon`**. Both are configuration (`GEMINI_FAST_MODEL`, `GEMINI_REASONING_MODEL`); `gemini-4-carbon` is a drop-in when maximum reasoning depth matters more than latency.

## Architecture

```mermaid
flowchart LR
    shopper["Shopper (web / app)"] --> apigee["Apigee X proxy"]
    apigee -->|"gateway secret, client ID, correlation ID"| api
    subgraph run["Cloud Run: PersonalShopper"]
        api["FastAPI ingress"] --> orch["Catalog orchestrator"]
        orch --> mem["Session memory layer"]
        orch --> llm["Gemini 4 gateway"]
        orch --> tool["Catalog tool layer"]
    end
    mem --> firestore[("Cloud Firestore")]
    llm --> gemini["Gemini 4 via Interactions API"]
    tool --> groupby["GroupBy Search API"]
```

A product-search turn:

```mermaid
sequenceDiagram
    participant A as Apigee X
    participant F as FastAPI on Cloud Run
    participant S as Firestore
    participant G as Gemini 4
    participant B as GroupBy
    A->>F: POST /v2/chat
    F->>S: Load session (2 s deadline)
    F->>G: Fast tier: TurnAnalysis (response schema)
    alt Product intent
        F->>B: Search, strict then relaxed (6 s budget)
        F->>G: Fast tier recommendation or reasoning tier comparison
    else Greeting, farewell, FAQ or fallback
        F->>G: Fast tier reply
    end
    F->>S: Save session (sliding TTL)
    F-->>A: ChatResponse
```

| Layer | Modules | Responsibility |
| --- | --- | --- |
| API / ingress | `app/api/` | Routes, Pydantic request/response models, Apigee X header validation, correlation-ID middleware |
| Orchestration | `app/orchestrator/` | Turn pipeline (`catalog_orchestrator.py`), structured turn analysis, prompt context rendering, degradation policy |
| Inference | `app/llm/`, `app/prompts/` | Gemini 4 tier routing, latency budgets, schema enforcement; versioned Spanish prompts and static fallback copy |
| Session memory | `app/session/` | Firestore repository: hydration, sliding TTL, bounded history |
| Catalog tool | `app/catalog/` | GroupBy adapter: payload mapping, retries with backoff, empty-result relaxation, record normalization |
| Domain | `app/domain/` | Facet, catalog and session models; domain errors that isolate callers from SDK exception hierarchies |
| Composition | `app/main.py`, `app/bootstrap.py`, `app/config.py` | App factory, lifespan-managed clients, typed settings |

## Inference and structured output

| Step | Tier | Default model | `thinking_level` | Budget |
| --- | --- | --- | --- | --- |
| Turn analysis: intent, facets, query rewrite | Fast | `gemini-4-hydrogen` | `low` | 8 s |
| Greeting, farewell, FAQ and fallback replies | Fast | `gemini-4-hydrogen` | `low` | 8 s |
| Single-list recommendation | Fast | `gemini-4-hydrogen` | `low` | 8 s |
| Multi-item comparison (`requires_comparison`) | Reasoning | `gemini-4-argon` | `medium` | 25 s |

- **One call per turn for understanding.** Intent routing, facet extraction (category, brand, MXN price bounds, attributes) and query rewriting share a single schema-constrained request; the baseline spent a full model round trip on routing alone.
- **Schema enforcement.** `TurnAnalysis` is passed as the Interactions API `response_format` schema (the successor of generateContent's `response_schema`) and re-validated with Pydantic; invalid output degrades the turn instead of propagating.
- **No server-side state.** Requests use `store=False`: Firestore owns conversation memory, and shopper PII stays out of the Interactions retention window.
- **Gemini 4 parameters.** Sampling parameters (`temperature`, `top_p`, `top_k`) were removed because Gemini 4 ignores them; latency and cost are controlled with `thinking_level`. `max_output_tokens` stays unset (65,536 default) and settings reject caps below 32,768 because thinking tokens share that window.

## Resilience and graceful degradation

Dependency failures never surface as HTTP 5xx. The response reports `catalog_status`, `degraded` and `degradation_reasons`.

| Failure | Behavior | Reported as |
| --- | --- | --- |
| Firestore read fails or exceeds 2 s | Turn runs stateless; persistence is skipped so a recovered store is not overwritten | `session_store_unavailable` |
| Firestore write fails | Reply is still returned | `session_persist_failed` |
| Turn analysis fails (timeout, API error, schema violation) | Static apology copy; no catalog call | `assistant_unavailable` |
| GroupBy returns zero items | Strict refinements, then price-only, then keywords-only; finally a static refine prompt | `catalog_status: relaxed` or `empty` |
| GroupBy 429/5xx or transport error | Up to 3 attempts with full-jitter exponential backoff inside a 6 s budget | `catalog_unavailable` |
| GroupBy non-retryable 4xx | Fails fast | `catalog_unavailable` |
| Recommendation or comparison generation fails | Deterministic product list built from the catalog results | `response_generation_unavailable` |

## Session memory

One document per session in `FIRESTORE_SESSIONS_COLLECTION` holds the bounded turn history (`SESSION_MAX_TURNS`), consolidated search preferences, the storefront cart context, the last products shown (so "la primera" resolves on the next turn) and timestamps. Every turn slides `expires_at` forward by `SESSION_TTL_SECONDS`. Enable the Firestore TTL policy once per project:

```bash
gcloud firestore fields ttls update expires_at \
  --collection-group=personal_shopper_sessions \
  --enable-ttl \
  --project="$GOOGLE_CLOUD_PROJECT"
```

TTL deletion is asynchronous (typically within 24 hours), so the repository also treats expired documents as new sessions on read. Writes are last-writer-wins: turns within a session are serialized by the client, and a transaction held open across multi-second model calls would cost more than it protects.

## API

All chat routes require the Apigee X headers `x-apigee-gateway-secret` and `x-apigee-client-id` (names are configurable). `x-correlation-id` is reused when present and safe, otherwise generated, and is echoed on every response.

`POST /v2/chat`

```json
{
  "session_id": "4f6c2a9e-session",
  "message": "Busco tenis Nike para correr, azules, de menos de 2,500 pesos",
  "cart": [{"sku": "1098765432", "title": "Calcetas deportivas", "quantity": 2}]
}
```

```json
{
  "session_id": "4f6c2a9e-session",
  "correlation_id": "7d1e0c5b2f9a4d3e8b6c1a0f9e8d7c6b",
  "intent": "INTENCION_RECOMENDACION_PRODUCTO",
  "reply": "Te recomiendo estas opciones...",
  "products": [{"sku": "1123456789", "title": "Tenis Nike Pegasus 41", "brand": "Nike", "price": 2299.0, "currency": "MXN", "url": "...", "image_url": "..."}],
  "applied_facets": {"category": "Tenis", "brand": "Nike", "price_min": null, "price_max": 2500.0, "attributes": [{"name": "color", "value": "azul"}]},
  "catalog_status": "ok",
  "degraded": false,
  "degradation_reasons": []
}
```

`POST /v1/chat` (deprecated) keeps the baseline wire contract, `{"query": "...", "sesionId": "..."}` in and a bare reply string out, so existing Apigee consumers can migrate on their own schedule. `GET /v1/healthz` is unauthenticated and unchanged.

## Configuration

All settings are environment variables documented in [`.env.example`](.env.example) and typed in [`app/config.py`](app/config.py): GCP project and location, Gemini model routing and budgets, Firestore database/collection/TTL, GroupBy endpoint, collection, navigation names, timeouts and retry policy, and the Apigee X header contract. Supply `GROUPBY_CLIENT_KEY` and `APIGEE_GATEWAY_SECRET` from Secret Manager in deployed environments.

The GCP project resolves from `GCP_PROJECT_ID`, then the standard `GOOGLE_CLOUD_PROJECT` variable, then the neutral `reference-retail-project` placeholder, so no customer project ID lives in the code. The service logs `gcp_project_fallback_in_use` at startup whenever the placeholder is active.

## Local development

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # fill in values; APIGEE_AUTH_ENABLED=false only for local runs
gcloud auth application-default login
uvicorn app.main:create_app --factory --reload
```

## Testing

```bash
python -m pytest -v 2>&1 | tee pytest_verification.log
```

The suite needs no network or credentials. It mocks the three external boundaries: `genai.Client` (scripted `aio.interactions.create`), Firestore (an in-memory `AsyncClient` stand-in) and GroupBy HTTP (`httpx.MockTransport` serving `tests/fixtures/synthetic_catalog_fixture.json`). `tests/test_shopper_orchestrator.py` covers facet extraction into GroupBy payloads, model-tier routing, Firestore session hydration and mutation (including TTL expiry and history bounds) and degradation on empty, failing or stalled catalog calls; `tests/test_api_ingress.py` covers Apigee X validation, correlation IDs, API contracts and settings validation.

## Intent evaluation harness

```bash
python -m app.evals.eval_router_harness
```

Runs the routing benchmark against the live fast-tier model with the production prompt and response schema, and logs per-case results plus an accuracy summary as structured JSON.

## Deployment

`cloudbuild/dev-cloudbuild.yaml` builds the image, pushes it to Artifact Registry and deploys it to Cloud Run. Runtime configuration is attached to the service, for example:

```bash
gcloud run services update conversational-search-backend-api \
  --region=us-central1 \
  --set-env-vars=GOOGLE_CLOUD_PROJECT=your-gcp-project-id,GROUPBY_SEARCH_URL=https://search.your-customer-id.groupbycloud.com/api/search,GROUPBY_CUSTOMER_ID=your-customer-id \
  --set-secrets=GROUPBY_CLIENT_KEY=groupby-client-key:latest,APIGEE_GATEWAY_SECRET=apigee-gateway-secret:latest
```

The Cloud Run service account needs Vertex AI User (`roles/aiplatform.user`) for Gemini and Cloud Datastore User (`roles/datastore.user`) for Firestore. Restrict service ingress so that only the Apigee X egress path can reach it.
