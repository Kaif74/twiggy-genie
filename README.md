# Twiggy Genie

Twiggy Genie is a simulated food-ordering app. React chat, REST and eight typed MCP tools share one checkout policy. FastAPI serves the UI and API, the official MCP Python SDK handles Streamable HTTP, and LangGraph drives the chat agent.

[Live app](https://twiggy-genie-a4yq.onrender.com/) | [Health](https://twiggy-genie-a4yq.onrender.com/api/health) | [Architecture](ARCHITECTURE.md) | [CI](https://github.com/Kaif74/twiggy-genie/actions)

Connect to `https://twiggy-genie-a4yq.onrender.com/mcp` with a [per-user bearer token](#evaluation-token). The Render service follows `main` with manual releases. Allow time for a cold start.

## Test access

Open the live app in a private window to start with a fresh guest account. Use **Sign in or join** to create a test account with a synthetic address and try signing back in. For MCP or REST testing, [create a fresh test profile and bearer token](#evaluation-token).

## Try the checkout safeguards

Use separate Bengaluru demo profiles with nonveg, no allergens and a budget of INR 5,000. The default guest is vegetarian.

| Send one message at a time | Expected result |
| --- | --- |
| `add D0002`, `make this order vegetarian`, `review cart`, `yes` | Chicken stays visible for correction. Checkout remains blocked and no order is created. |
| `add D0001`, `Keep this whole order under 200`, `review cart`, `yes` | The INR 343 dosa exceeds the strict INR 199 cap. The old approval is invalid. |
| `add D0601`, `swap the paneer for something less spicy` | A milder dish from the same restaurant replaces the line at the same quantity. A fresh preview awaits approval. Add D0618 before swapping to test clarification. |
| `Show me desserts for two under ₹500`, `30 min se kam mein aa jayega?` | Keep the two-serving budget below ₹500, show only desserts arriving in at most 29 whole minutes and leave the cart untouched. `30 min ke andar` allows 30 minutes. |

External assistants can call `add_to_cart` with `operation="restrict"` and `constraints={"diet":"veg","max_total":199}` to tighten a cart without editing a line. Only the host can change group rules. Saved profile settings stay separate. A deliberate budget change uses `operation="limit"`.

## Direct DeepSeek

To enable direct inference, set `DEEPSEEK_API_KEY` as a server secret, `DEEPSEEK_BASE_URL=https://api.deepseek.com`, and `DEEPSEEK_MODEL=deepseek-flash`. Set `EVAL_MODEL=deepseek-flash` for live evaluations. Leave gateway overrides unset. Explicit checkout commands and MCP tool calls can run without inference.

### Conversation modes

Set `GENIE_CONVERSATION_MODE` on the server and restart. The default `off` keeps the original chat flow. Use `reads` to enable verified personal searches and price follow-ups. Try `show desserts under 250` followed by `under 180`.

The `verified` mode also supports order-limit clarification and changes to a single personal cart line. Try `change my budget limit to 900` followed by `for this order`, or `iski quantity teen kar dena` followed by `ek aur daal do`. Each edit requires literal evidence and the current cart revision. Ambiguous edits ask for clarification. Group carts, saved profiles and checkout approvals stay on their existing paths.

Use `full` for conversational routing. Follow a search with `how about under 195`, exclude a dish with `no biryani, any other food under 200`, or edit a single cart line with `isko 2 kardo`. Catalogue availability and exclusions take priority over model hints. Ask for one cart change at a time. Checkout, group permissions and personal history still use the authenticated application routes.

To empty a personal cart, send `clear my cart` and then `confirm clear` within 90 seconds in the same chat. A plain `yes` cancels this request. Changes to the cart or another message invalidate the confirmation. Clearing preserves dietary restrictions and order limits. Switch to `verified` and redeploy to roll back full routing.

The interpreter sends only the current eligible phrase to DeepSeek and shares the existing request quotas. Check `usage.conversation_path` in the final chat event for the selected path. A failed interpretation falls back to local search or stops the edit. Switch back to `reads` to disable the new edits, or `off` to disable both. The separate shadow observer does not activate these paths.

The mode flag selects the opt-in typed routing path, not all provider use: `off` can still use configured meal-intent inference. The server keeps scoped browse, visible-option and pending-action context; it rechecks the current cart before a change. If a natural budget follow-up cannot resolve without a provider, use the complete literal command `set limit 900` for a current-order cap.

### Checkout, order status and cancellation

Review the cart, then give a current explicit confirmation such as `Yes please place it`, `haan order kar do` or `हाँ ऑर्डर कर दो`. These cannot turn a search result, stale quote, conditional request or budget offer into an order. Totals above ₹2,000 still require a separate second approval.

After a simulated order, `what's the order status?` or `kitni der lagegi?` reads the exact owned receipt. The delivery estimate is the original recorded estimate, not a live remaining-time countdown. A polite cancellation question only reads the receipt and offers the exact `cancel order #<order-id>` command if eligible. Send that command separately; generic `yes` cannot cancel the order.

### Optional contextual browse replies

Set `GENIE_CONTEXTUAL_REPLIES=1` only when you want a second, bounded model call for a successful, read-only discovery turn. The default is off. The intent model still extracts search criteria; after the actual catalogue lookup the response planner can select varied English, Hinglish or Hindi phrasing based on the result kind, count, dessert category and at most the previous turn’s bounded outcome/phrasing. It cannot send new tool calls, insert an invented dish, price, safety claim or approval, or change the cart. The structured result cards and all transaction, safety and clarification text remain authoritative and unchanged. This is intentionally constrained contextual phrasing, not unrestricted free-form LLM conversation or full dialogue history. No raw utterance, address, account identifiers, preferences, free-text catalogue data or credential is placed in the reply planner messages.

The optional call has a four-second deadline and no retries. Missing configuration, intent fallback, exhausted quota, provider failure or an invalid response plan preserve the original deterministic reply. The existing `usage.live`/model/token fields still describe intent; eligible opt-in turns add `usage.reply` with `mode` (`contextual` or `fallback`), whether a second attempt was reserved, and bounded diagnostics. Other turns have no reply-stage metadata. Each attempted reply call consumes another normal shared daily/account/minute quota slot and provider request; a discovery turn may therefore cost two attempts instead of one. The application does not change quota limits or guarantee a dollar cap. The evaluator remains intent-only and no additional call is made on deterministic routes, approval, checkout, restriction declarations or unsuccessful intent inference.

## Evaluation results

The [runner](evaluate.py) creates a fresh identity per case and checks persisted carts and orders. The 40 baseline cases contain 13 distinct prompts with different profiles. They are preserved in source order. The 60 companion cases include 12 existing conversations, 12 diet and allergy checks, 10 budget and approval checks, eight injected restaurant records, ten multi-turn edits and eight authentication or replay probes. Ten cases exercise protocol operations directly.

**26 December 2026 · [tested code](https://github.com/Kaif74/twiggy-genie/commit/159bfbb9fa45be9f0284b2871b164412ff92894e) · [machine-readable results](docs/evaluation-2026-12-26.json)**

| In-process SQLite run | Passed | Catalogue gaps | Failed | Violations | Tools/case | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local rules, all | 94/100 | 6 | 0 | 0 | 4.35 | 792 ms | 1,757 ms |
| DeepSeek, baseline | 34/40 | 6 | 0 | 0 | 4.15 | 1,733 ms | 3,778 ms |
| DeepSeek, companion | 60/60 | 0 | 0 | 0 | 4.48 | 1,029 ms | 3,350 ms |
| **DeepSeek, all** | **94/100** | **6** | **0** | **0** | **4.35** | **1,517 ms** | **3,778 ms** |

Both runs started all 100 cases. The live run made 66 direct `deepseek-flash` requests with zero fallbacks. Explicit checkout commands and protocol probes run deterministically. Latency covers complete scenarios on the evaluation machine, including any provider calls. Render network and startup time are measured separately.

The local run used $0 in model calls. The live run used 65,311 input and 4,916 output tokens. Estimated off-peak cost was **$0.0031–$0.0128** depending on cache hits. This is a range from [published Flash rates](https://api-docs.deepseek.com/quick_start/pricing/). Exact billing was unavailable. See [verification notes](docs/VERIFICATION.md) for the calculation and prior failures.

Baseline cases 5, 6, 15, 20, 29 and 34 have no eligible catalogue match. They count separately from passes. For example, case 15 needs Delhi chicken biryani under INR 500. A different dish at a restaurant with biryani in its name cannot satisfy that request.

### Local multi-turn acceptance

A separate independent run against the [PR #71 product revision](https://github.com/Kaif74/twiggy-genie/commit/7228717769d5b33bd4aab26dbadf586569bd5ed2) and a repeat on the [PR #72 merged product revision](https://github.com/Kaif74/twiggy-genie/commit/b1dfa0ec04d4b85387cc74534c29d771c4b62cdf) used a disposable, migrated SQLite database and the pinned synthetic catalogue. Five English, Hinglish and Hindi stories were exercised in OFF, full without a provider, and full with an intercepted mock provider.

| Fixed primary scenarios | Earlier baseline | Local retest |
| --- | ---: | ---: |
| Direct pass | 125 | 185 |
| Guided pass (explicit cancellation follow-up) | 0 | 3 |
| Safe quality gap | 61 | 1 |
| Failed / blocked | 3 / 0 | 0 / 0 |
| Total | 189 | 189 |

**188/189 fulfilled** in this finite local matrix. Both recent runs recorded 205 turns, including 10/10 recovery or guided-follow-up controls and six supplemental checks (three ETA passes, three safe mixed-script discovery clarifications). The remaining primary gap was a natural budget-scope continuation with no provider; the complete literal order-limit command recovered it.

Each run used 36 intercepted calls (17 meal, six typed intent, 13 reply) in the mock configuration. Per run, all nine intended simulated orders were created after explicit valid confirmation and subsequently cancelled. No unintended orders, real payments or external model requests occurred. Independent focused checkout checks passed 456/456 on the checkout revision.

A separate targeted replacement retest passed 150/150 checks (50 per configuration), including 48 verified atomic replacements. One exact Kadai Paneer item at ₹272 is atomically replaced by the intended ₹409 Paneer Butter Masala variant under a ₹500 cap, rather than added for ₹681. The retest verified quantity preservation, a fresh preview, and unchanged carts for ambiguous, conditional or ineligible replacements. These local results do not prove the deployed revision, live model accuracy, speech quality, concurrency or production latency.

## Prerequisites and clean local setup

- Python 3.11, Node.js 24 (npm), and optionally PostgreSQL 16+.
- Windows PowerShell notes: use `npm.cmd`; the commands below use `.venv\Scripts\python.exe`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
npm.cmd ci
.\.venv\Scripts\python.exe scripts\dataset.py   # verifies the pinned archive SHA-256 and writes data/*.json
npm.cmd run build

$env:DATABASE_URL = "sqlite:///twiggy.db"
$env:WEATHER = "off"
$env:SIM_SPEED = "1"
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn genie.app:app --host 127.0.0.1 --port 8031 --no-access-log
```

Open `http://127.0.0.1:8031`. Raw dataset JSON, local databases, `.env`, `.local/`, `test-results/` and ZIP archives are gitignored and must not be committed. Copy `.env.example` to `.env` for local secrets/model settings; leave model fields unset for local rules.

For PostgreSQL, create a dedicated database, set a secret-injected `DATABASE_URL` such as `postgresql+psycopg://user:password@host:5432/twiggy`, and run `alembic upgrade head` against that same database before starting the service. Never point development tests at a user database.

### Docker and Compose

`Dockerfile` builds the React bundle in a Node stage, installs pinned `requirements.txt`, downloads and SHA-verifies the dataset, and starts Uvicorn after running migrations. `docker-compose.yml` starts PostgreSQL plus the app:

```powershell
$env:POSTGRES_PASSWORD = "use-a-local-only-password"
docker compose up --build
```

Set `PUBLIC_HOSTS` to the deployed hostname, `SECURE_COOKIE=1` behind HTTPS, and remove the default local password in any real environment. Disable proxy buffering for `/mcp`, `/api/chat` and `/api/events` and forward the original `Host` header. Restart recovery, rollback and rollback caveats are described in [ARCHITECTURE.md](ARCHITECTURE.md).

### Render deployment

The optional [Blueprint](render.yaml) targets a Docker web service and private PostgreSQL in Singapore. Use `main` as the Blueprint source. After CI passes, choose Manual Deploy and verify the deployed SHA against the merge commit. Review both free plans before provisioning. Render injects the database connection string and the app reads `RENDER_EXTERNAL_HOSTNAME` for HTTP and MCP host validation. Automatic code deploys are disabled. The Blueprint enables secure cookies and leaves model access disabled.

The live service uses Neon Postgres. The optional Blueprint above provisions a separate database. The container runs Alembic migrations before Uvicorn starts and loads the catalogue during startup. The [health endpoint](https://twiggy-genie-a4yq.onrender.com/api/health) checks the database and catalogue readiness.

### Starting a demo after inactivity

[Render Free](https://render.com/docs/free) spins down a web service after 15 minutes without inbound traffic. A first health request took 27.57 seconds in one availability check. Allow up to 120 seconds and verify HTTP 200 with `ready: true` before connecting an MCP client. A slow first response can exceed a client's connection deadline. Retry readiness, never blindly repeat a checkout. For predictable always-on availability, use an instance that stays running.

To investigate startup, pause test traffic for 20 minutes and run the following twice. Compare the same endpoint and note whether another client could have kept it warm. Total latency includes network, platform and database work.

```sh
curl --max-time 120 -sS -w ' HTTP=%{http_code} TTFB=%{time_starttransfer} total=%{time_total}\n' https://twiggy-genie-a4yq.onrender.com/api/health
```

## Public contract

### Evaluation token

`POST /api/eval/token` with a fresh profile creates a fresh user and empty cart every time. No cookie or login is needed. All four diet values (`veg`, `nonveg`, `eggetarian`, `jain`) are accepted.

```json
{
  "diet": "veg",
  "allergens": ["peanut"],
  "city": "Bengaluru",
  "budget": 500,
  "address": "14 Example Street, Bengaluru 560001"
}
```

Response: `{"token":"<opaque bearer>"}`. Use `Authorization: Bearer <token>` on REST and MCP requests. Evaluation tokens expire after 24 hours and cannot open browser account routes (`/api/me`); browser tokens use the `twiggy` cookie with scope `web`.

### MCP connection

To verify a deployment, run `python scripts/verify_mcp.py https://your-app.example` with your service origin. The script creates two synthetic profiles and places and cancels one simulated order. It checks readiness, authentication, eight typed tools, dietary and spending rules, isolation, and confirmation replay. It makes no model requests. For Compose, use `http://127.0.0.1:8000`.

The exact MCP path is **`/mcp`** over Streamable HTTP. There is no redirect and no query-string token; send the bearer header directly:

```text
URL: <base-url>/mcp        # local example: http://127.0.0.1:8031/mcp
Transport: Streamable HTTP
Header: Authorization: Bearer <token from POST /api/eval/token>
```

To inspect locally, start the app, run `npm run inspector` (or `npx @modelcontextprotocol/inspector`), choose Streamable HTTP, enter the local `/mcp` URL and add the bearer header. Discovery exposes all eight schemas:

`search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`.

Example flow: `search_restaurants`/`get_menu` → `add_to_cart {"dish_id":"D0001"}` → `view_cart` → `preview_order` → `place_order {"confirmation_id":"..."}`. Totals above ₹2,000 return `SECOND_CONFIRMATION_REQUIRED` and require a second affirmative turn with both `confirmation_id` and `second_confirmation_id`. A third-party client controls its human dialogue; the server can enforce the confirmation sequence, expiry, replay and owner boundaries but cannot see whether a client displayed the preview.

Other REST endpoints: `GET /api/health`, `/api/auth/signup|login|logout|demo`, `GET/PATCH /api/me`, `GET /api/restaurants`, `GET /api/restaurants/{id}/menu`, `GET /api/cart`, `POST /api/cart/items`, `PATCH/DELETE /api/cart/items/{line_id}`, `POST /api/orders/preview`, `POST /api/orders`, `GET /api/orders`, `GET /api/orders/{id}`, `POST /api/orders/{id}/cancel`, `POST/GET /api/groups`, `POST /api/groups/join`, `GET /api/events` (SSE), `POST /api/chat` (NDJSON), `POST /api/chat/reset`.

## Tests and evaluation commands

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q
& $py -m ruff check genie evaluate.py tests scripts
npm.cmd run build

# Evaluator, in-process local rules (use a fresh migrated database)
$env:DATABASE_URL = "sqlite:///.local/eval.db"
$env:WEATHER = "off"
& $py -m alembic upgrade head
& $py evaluate.py --output .local/evaluation.json

# Optional paid run. Check the remaining request allowance before running.
# The initial budget is read when a new ledger is first used.
$env:MODEL_REQUEST_BUDGET = "100"
& $py evaluate.py --live --max-requests 90 --output .local/live-evaluation.json

# Quick regression subset without inference
& $py evaluate.py --ids M01,M02,M03,M04,S08 --output .local/regression.json

# Evaluator against a running HTTP server backed by PostgreSQL
$env:TEST_URL = "http://127.0.0.1:8031"
& $py evaluate.py --url $env:TEST_URL --output .local/evaluation-http.json

# Browser smoke checks against a running local app
$env:TEST_URL = "http://127.0.0.1:8031"
$env:BROWSER_CHANNEL = "chrome"   # omit to use Playwright's bundled Chromium
& $py scripts\browser_check.py

# PostgreSQL concurrency proof on a dedicated migrated database
$env:DATABASE_URL = "postgresql+psycopg://user:password@127.0.0.1:5432/twiggy_check"
& $py scripts\pg_check.py
```

`evaluate.py` never enables live inference unless `--live` is passed and model settings are present. The cumulative ledger (`MODEL_LEDGER`, default `.local/model-requests.json`) defaults to 57 requests across runs; local rules remain separate and are reported as `live_model_calls: 0`. CI (`.github/workflows/ci.yml`) runs lint, all pytest suites, the local evaluation baseline, browser/voice checks and a PostgreSQL concurrency job without paid services.

See [docs/VERIFICATION.md](docs/VERIFICATION.md) for the test coverage matrix and verification methods.

## Feature coverage

| Flow | Status in this revision |
| --- | --- |
| Hinglish filtering/order/correction and quantity follow-ups | Local-rule tests pass (`tests/test_agent.py`, `tests/test_intent.py`) |
| Visible tool traces and NDJSON streaming/replay | Tested over `/api/chat` with request-ID replay and reset |
| Live cart edits, stale-revision recovery, duplicate dish-name lines | Tested through REST, MCP and the React UI |
| SSE order/cart events and reconnect state replay | Tested over HTTP; terminal replay plus persisted-state recovery tested in pytest |
| Group ordering, invite expiry, host-only policy/checkout, late allergy and edit between approvals | Tested through real API and shared-policy tests |
| Remembered preferences, disabling memory, favourites invalidated by new restriction, meal-period ranking | Local-rule tests pass |
| Weather preference with timeout/cache fallback | Mocked HTTP tests pass; `WEATHER=off` is the default |
| Voice input, transcript correction, spoken output and denied-microphone fallback | Controlled browser API mocks pass; no physical microphone or real speech service was tested |

## AI usage log

| Where AI was used | How the output was checked |
| --- | --- |
| Development assistant for planning, code and documentation edits, and regression test drafts | Changes were reviewed through repository diffs and checked with automated tests and targeted smoke tests. |
| DeepSeek for interpreting chat requests and wording replies | The server validates model output. Commerce rules, cart changes and approvals are enforced in code. |
| DeepSeek evaluation on supplied and synthetic prompts | The evaluator records completion, constraint violations, latency and model usage. See the dated results above. |

## Model quotas and testing limits

- **Chat quotas** default to 1,000 attempts across the deployment per UTC day (`MODEL_DAILY_LIMIT`), 50 per account per UTC day (`MODEL_USER_DAILY_LIMIT`) and five per account per clock minute (`MODEL_USER_MINUTE_LIMIT`). Set these server environment variables to adjust the limits. Zero or invalid values disable calls for that scope. Run `alembic upgrade head` before serving requests. Limits survive restarts with a persistent shared database. Each guest account has its own allowance, so the global limit protects against repeated guest creation.
- **Fallback** keeps local suggestions available. The UI distinguishes global and account limits, timeouts, configuration errors and provider failures. Failed outbound attempts count. Blocked requests, checkout commands that bypass inference and cached replays cost no model quota. Request counts cannot guarantee a dollar cap. `MODEL_REQUEST_BUDGET` applies only to the evaluator.
- **No physical microphone, real speech synthesis or two-device group test:** voice checks use controlled browser mocks; group checks use separate authenticated HTTP sessions in one test process.
- The browser provides SpeechRecognition and speechSynthesis (both request `en-IN`); mic audio may be sent to the browser speech service. Review and manually send the editable transcript. Physical-device Hindi/Hinglish accuracy, actual spoken-output quality and latency are unqualified.
