# Twiggy Genie

Twiggy Genie is a food ordering simulator. Browse menus, edit your cart and track orders in the web app or through an AI assistant that supports the Model Context Protocol (MCP).

**No real payments or deliveries are involved.**

[Open the app](https://twiggy-genie-a4yq.onrender.com/) · [Connect an assistant](#connect-an-assistant) · [Run locally](#run-locally) · [Architecture](ARCHITECTURE.md)

## Try it in chat

Open the app and send these messages one at a time.

> Show me desserts for two under ₹500.

> 30 min se kam mein aa jayega?

The second message asks for delivery in under 30 minutes. Genie keeps the original budget and quantity while narrowing the results. Choose a dish to see the total, then confirm or edit the order.

If the app has been idle, the first visit may take about 30 seconds. The [health endpoint](https://twiggy-genie-a4yq.onrender.com/api/health) returns `"ready": true` when the catalogue and database are available.

## What you can do

- **Search in English, Hindi or Hinglish.** Filter by cuisine, price and delivery time.
- **Set dietary preferences and allergies.** Genie checks menu information against your profile and cart restrictions.
- **Order together.** Invite others to a shared cart. Each person keeps their own diet preferences, and only the host can check out.
- **Review before ordering.** Changes to the cart invalidate the previous approval. Orders above ₹2,000 require a second confirmation.
- **Track or cancel an order.** Follow its status in the app or through your assistant.

## Connect an assistant

Use an MCP client that supports Streamable HTTP and custom headers.

1. Create a temporary profile by running this command in a terminal with Bash and curl.

   ```bash
   curl -sS https://twiggy-genie-a4yq.onrender.com/api/eval/token \
     -H 'Content-Type: application/json' \
     -d '{"city":"Bengaluru","diet":"veg","allergens":["peanut"],"budget":500}'
   ```

2. Copy the returned `token` into your client's authorization header. Keep it private. Each new token comes with its own profile and empty cart and expires after 24 hours.

   | Setting | Value |
   | --- | --- |
   | Server URL | `https://twiggy-genie-a4yq.onrender.com/mcp` |
   | Transport | Streamable HTTP |
   | Authorization header | `Authorization: Bearer <token>` |

3. Ask your assistant to find a vegetarian meal in Bengaluru under ₹500. Have it show the order preview and wait for your approval before placing the order.

<details>
<summary>Available MCP tools and checkout flow</summary>

| Task | Tools |
| --- | --- |
| Browse restaurants and dishes | `search_restaurants`, `get_menu` |
| Manage the cart | `add_to_cart`, `view_cart` |
| Review and confirm | `preview_order`, `place_order` |
| Manage an order | `track_order`, `cancel_order` |

Pass the `confirmation_id` from `preview_order` to `place_order` after approval. If the server returns `SECOND_CONFIRMATION_REQUIRED`, ask again and send both `confirmation_id` and `second_confirmation_id`. The server checks ownership, expiry and reuse. The client is responsible for displaying the preview and collecting approval.

</details>

## Run locally

With Docker and Docker Compose installed, run the following from the repository root.

```sh
docker compose up --build
```

Open [localhost:8000](http://localhost:8000). Compose starts PostgreSQL and the app, runs migrations and loads the menu. The default setup uses local rules and requires no AI API key.

<details>
<summary>Run without Docker using Python and Node.js</summary>

Install Python 3.11 and Node.js 24. Create a virtual environment from the repository root.

**macOS or Linux**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
export DATABASE_URL=sqlite:///twiggy.db
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:DATABASE_URL = "sqlite:///twiggy.db"
```

Then run these commands in the same terminal. On Windows, use `npm.cmd` if PowerShell blocks `npm`.

```sh
python -m pip install -r requirements-dev.txt
npm ci
python scripts/dataset.py
npm run build
python -m alembic upgrade head
python -m uvicorn genie.app:app --host 127.0.0.1 --port 8031
```

Open [localhost:8031](http://localhost:8031). This setup uses SQLite.

</details>

<details>
<summary>Enable DeepSeek for chat</summary>

For a local Python setup, add these settings to a private `.env` file in the repository root. See [.env.example](.env.example) for other options.

```dotenv
DEEPSEEK_API_KEY=your_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
```

Restart the server after making changes. For Docker, pass these variables to the `app` service explicitly. Keep the API key on the server and out of version control.

DeepSeek helps interpret requests. The application checks prices, restrictions and approvals. If the provider is unavailable, chat falls back to local rules. Optional `GENIE_CONTEXTUAL_REPLIES=1` can add a second paid request to phrase search results. It is off by default.

</details>

## Tests

From an activated Python environment with the development dependencies installed, run the test suite or check a running MCP server.

```sh
python -m pytest -q
python scripts/verify_mcp.py http://127.0.0.1:8000
```

Use port `8031` for the Python setup. The MCP check creates two temporary profiles, places a simulated order and cancels it. It makes no model calls.

## Evaluation results

Both local rules and DeepSeek passed 94 of 100 scenarios. Six requests had no matching dish in the catalogue and are counted separately. Neither run recorded a safety violation.

| Mode | Passed | No match | Failed | Median time per scenario |
| --- | ---: | ---: | ---: | ---: |
| Local rules | 94 | 6 | 0 | 0.79 s |
| DeepSeek | 94 | 6 | 0 | 1.52 s |

The [recorded runs](docs/evaluation-2026-12-26.json) used SQLite. The DeepSeek run made 66 model requests with no fallbacks. Checkout and direct MCP operations run without model calls.

<details>
<summary>Reproduce the evaluation</summary>

Use a dedicated test database. In the activated Python environment, set `DATABASE_URL` to `sqlite:///eval.db` using the command for your shell above, then run the following.

```sh
python -m alembic upgrade head
python evaluate.py --output .local/evaluation.json
```

For a paid run, configure DeepSeek and set `EVAL_MODEL=deepseek-flash`. The default allowance of 57 requests is smaller than the 66 used in the recorded run. To allow 100 requests across runs, set `MODEL_REQUEST_BUDGET=100` before the first live run. An existing request ledger keeps its remaining balance.

```sh
python evaluate.py --live --max-requests 90 --output .local/live-evaluation.json
```

</details>

## How it works

React provides the chat interface. FastAPI serves the web app and REST API, LangGraph coordinates the conversation, and the MCP Python SDK exposes eight tools. All three interfaces use the same cart and order logic.

[Architecture](ARCHITECTURE.md) · [API and browser checks](docs/UAT.md) · [CI runs](https://github.com/Kaif74/twiggy-genie/actions)
