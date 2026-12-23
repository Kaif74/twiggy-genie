# Twiggy Genie

Round 2 AI Engineer (Build) submission for a food-ordering service where a React chat client, REST routes and an authenticated MCP endpoint share one commerce policy. FastAPI serves the API and UI; the official MCP Python SDK serves Streamable HTTP at `/mcp`; LangGraph drives Genie conversations against the same MCP tools.

[Live app](https://twiggy-genie-a4yq.onrender.com/) · [Agent UAT guide](docs/UAT.md) · [Health](https://twiggy-genie-a4yq.onrender.com/api/health)

The public Streamable HTTP endpoint is `https://twiggy-genie-a4yq.onrender.com/mcp`. It requires a bearer token. Desktop, mobile and MCP suites passed against Render on 2026-12-23. See [verification](docs/VERIFICATION.md).

[GitHub Actions](https://github.com/Kaif74/twiggy-genie/actions/runs/51119288207/job/157860284181) built the Docker image, started the app and PostgreSQL with Compose, and exercised all eight MCP tools over HTTP. The historical baseline below used local rules.

## Direct DeepSeek verification

On 2026-12-23, the Render guest chat reported `live: true` and `served_model: deepseek-flash`. It quoted INR 272 and 19 minutes, waited for confirmation, placed one simulated order and persisted cancellation. The separate [live evaluation](docs/VERIFICATION.md#direct-deepseek-and-render-verification) used 51 model calls across 52 cases. It recorded 46 passes, six catalogue gaps, zero failures and zero safety violations.

To enable direct inference, set `DEEPSEEK_API_KEY` as a server secret, `DEEPSEEK_BASE_URL=https://api.deepseek.com`, and `DEEPSEEK_MODEL=deepseek-flash`. Set `EVAL_MODEL=deepseek-flash` for live evaluations. Leave gateway overrides unset. Explicit checkout commands and MCP tool calls can run without inference.

### Optional contextual browse replies

Set `GENIE_CONTEXTUAL_REPLIES=1` only when you want a second, bounded model call for a successful, read-only discovery turn. The default is off. The intent model still extracts search criteria; after the actual catalogue lookup the response planner can select varied English, Hinglish or Hindi phrasing based on the result kind, count, dessert category and at most the previous turn’s bounded outcome/phrasing. It cannot send new tool calls, insert an invented dish, price, safety claim or approval, or change the cart. The structured result cards and all transaction, safety and clarification text remain authoritative and unchanged. This is intentionally constrained contextual phrasing, not unrestricted free-form LLM conversation or full dialogue history. No raw utterance, address, account identifiers, preferences, free-text catalogue data or credential is placed in the reply planner messages.

The optional call has a four-second deadline and no retries. Missing configuration, intent fallback, exhausted quota, provider failure or an invalid response plan preserve the original deterministic reply. The existing `usage.live`/model/token fields still describe intent; eligible opt-in turns add `usage.reply` with `mode` (`contextual` or `fallback`), whether a second attempt was reserved, and bounded diagnostics. Other turns have no reply-stage metadata. Each attempted reply call consumes another normal shared daily/account/minute quota slot and provider request; a discovery turn may therefore cost two attempts instead of one. The application does not change quota limits or guarantee a dollar cap. The evaluator remains intent-only and no additional call is made on deterministic routes, approval, checkout, restriction declarations or unsuccessful intent inference.

## Measured status at implementation commit `9f2bff6`

| Check | Result |
| --- | --- |
| `python -m pytest -q` | **97 passed**, 0 warnings, ~38s |
| `python -m ruff check genie evaluate.py tests scripts` | All checks passed |
| `npm run build` (`tsc --noEmit && vite build`) | Passed |
| `scripts/browser_check.py` against local Uvicorn | Passed 1440×900 and 390×844 guest order/cancel/overflow checks, plus controlled-mock voice transcript correction with spoken reply and denied-microphone text fallback |
| Evaluator, in-process SQLite, local rules | Original 40 started: **34 passed, 6 catalogue-unreachable, 0 failed, 0 violations**; extras A01–A12: **12 passed, 0 violations** |
| Evaluator, real HTTP + local PostgreSQL, local rules | Original 40 started: **34 passed, 6 catalogue-unreachable, 0 failed, 0 violations**; extras A01–A12: **12 passed, 0 violations** |
| `scripts/pg_check.py` on local PostgreSQL | **1 order from 8 simultaneous placements** with one confirmation |
| Provider usage | Each run used local rules for **52 conversations** (40 supplied and 12 companion cases). Both runs combined used **0 live model calls** and **0 model requests** at **$0 measured cost**. The remaining request allowance stayed at **57**. |
| Hosted deployment / physical microphone / two-device group | Not verified |

### Local-rule evaluation detail

Report `commit`/seed: `9f2bff69671ea691cf6144af6aec333bab139f29`, seed SHA-256 `131f8a9ed4d8ef5b06341a4c344c492ce10bd17e51ae5dafc562c8ae717930cd`. Mode was `local rules` (`live_inference: false`), so every tool call came from deterministic local parsing, not a model.

- HTTP + PostgreSQL run (`backend: remote`, target `http://127.0.0.1:8032`): originals mean 3.6 tools/case, median 294.5 ms, p95 800 ms; extras mean 5.0 tools/case, median 711 ms, p95 994 ms. In-process SQLite run: originals median 284 ms/p95 799 ms; extras median 647 ms/p95 890 ms. Latency excludes scripted-customer waits.
- Six original prompts are **unreachable** in the supplied catalogue and are reported as such, not as passes and not with unrelated fallback dishes: #5 (Pune high-value paneer request has no eligible dish), #6 (no `Spice House 7` exists), #15 (no Delhi chicken biryani under ₹500), #20 (no eligible Mumbai request match), #29 (no eligible Pune match), #34 (no eligible Hyderabad match).
- Sample #15 regression: the earlier runner accepted a Chicken Kathi Roll because the restaurant name contained “biryani”. `genie/catalog.py` now requires query terms to match within one field and `evaluate.py` audits the actual dish and quantity; the regression test is in `tests/test_evaluate.py` and #15 is now unreachable.
- All 40 supplied prompts and 12 companion conversations use fresh identities and remain separate suites. Tool calls include direct and Genie MCP traffic as counted by the runner; provider cost is $0 because no provider was called. No hidden tests were available or run.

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

Open `http://127.0.0.1:8031`. Raw dataset JSON, local databases, `.env`, `.local/`, `test-results/` and the handoff ZIP are gitignored and must not be committed. Copy `.env.example` to `.env` for local secrets/model settings; leave model fields unset for local rules.

For PostgreSQL, create a dedicated database, set a secret-injected `DATABASE_URL` such as `postgresql+psycopg://user:password@host:5432/twiggy`, and run `alembic upgrade head` against that same database before starting the service. Never point development tests at a user database.

### Docker and Compose

`Dockerfile` builds the React bundle in a Node stage, installs pinned `requirements.txt`, downloads and SHA-verifies the dataset, and starts Uvicorn after running migrations. `docker-compose.yml` starts PostgreSQL plus the app:

```powershell
$env:POSTGRES_PASSWORD = "use-a-local-only-password"
docker compose up --build
```

Set `PUBLIC_HOSTS` to the deployed hostname, `SECURE_COOKIE=1` behind HTTPS, and remove the default local password in any real environment. Disable proxy buffering for `/mcp`, `/api/chat` and `/api/events` and forward the original `Host` header. Restart recovery, rollback and rollback caveats are described in [ARCHITECTURE.md](ARCHITECTURE.md).

### Render deployment

The optional [Blueprint](render.yaml) targets a Docker web service and private PostgreSQL in Singapore. Select `feature/twiggy-genie` as the Blueprint source while the PR is open. Review both free plans before provisioning. Render injects the database connection string and the app reads `RENDER_EXTERNAL_HOSTNAME` for HTTP and MCP host validation. Automatic code deploys are disabled. The Blueprint enables secure cookies and leaves model access disabled.

After deployment, run `python scripts/verify_mcp.py https://<service-hostname>` from a separate machine. Repeat after 20 idle minutes and record cold-start time. [Render Free](https://render.com/docs/free) spins down idle web services after 15 minutes and expires free databases after 30 days. Check availability through the judging window.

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

See [docs/VERIFICATION.md](docs/VERIFICATION.md) for the Appendix B scenario-to-test matrix and exact verification classification.

## Bonus and extended flows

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

## Limitations and outstanding access

- **Chat quotas** default to 1,000 attempts across the deployment per UTC day (`MODEL_DAILY_LIMIT`), 50 per account per UTC day (`MODEL_USER_DAILY_LIMIT`) and five per account per clock minute (`MODEL_USER_MINUTE_LIMIT`). Set these server environment variables to adjust the limits. Zero or invalid values disable calls for that scope. Run `alembic upgrade head` before serving requests. Limits survive restarts with a persistent shared database. Each guest account has its own allowance, so the global limit protects against repeated guest creation.
- **Fallback** keeps local suggestions available. The UI distinguishes global and account limits, timeouts, configuration errors and provider failures. Failed outbound attempts count. Blocked requests, checkout commands that bypass inference and cached replays cost no model quota. Request counts cannot guarantee a dollar cap. `MODEL_REQUEST_BUDGET` applies only to the evaluator.
- **No physical microphone, real speech synthesis or two-device group test:** voice checks use controlled browser mocks; group checks use separate authenticated HTTP sessions in one test process.
- **Hidden tests are unavailable:** no claim is made about them. Six original prompts remain catalogue-unreachable and are reported explicitly.
- The local results above were measured on commit `9f2bff6`. The Docker and HTTP verification used `b6efebb`.
