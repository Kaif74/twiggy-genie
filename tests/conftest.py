"""Isolated test environment: temporary SQLite database, no provider or weather calls."""

import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="twiggy-genie-tests-"))
_DB = _TMP / "test.db"
_PG = os.getenv("TWIGGY_REPLAY_TEST_POSTGRES")
if _PG:
    target = urlsplit(_PG)
    if (target.scheme not in ("postgresql", "postgresql+psycopg")
        or target.hostname not in ("localhost", "127.0.0.1", "::1")
        or target.path != "/twiggy_replay_test" or target.query or target.fragment):
        raise RuntimeError("Replay tests require a dedicated loopback PostgreSQL database named twiggy_replay_test")
os.environ["DATABASE_URL"] = _PG or ("sqlite:///" + _DB.as_posix())
os.environ["MODEL_LEDGER"] = str(_TMP / "model-ledger.json")
for _key in (
    "GENIE_BASE_URL",
    "GENIE_MODEL",
    "GENIE_CONTEXTUAL_REPLIES",
    "GENIE_API_KEY",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MODEL",
    "DEEPSEEK_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_MODEL",
    "OPENAI_API_KEY",
    "EVAL_MODEL",
    "MODEL_REQUEST_BUDGET",
):
    os.environ.pop(_key, None)
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["WEATHER"] = "off"
os.environ["SIM_SPEED"] = "1"

from genie import agent as agent_mod
from genie import app as app_mod
from genie import db as d
from genie.catalog import Profile

TEST_HOST = "testserver"
BASE_URL = f"http://{TEST_HOST}"


@pytest.fixture(scope="session", autouse=True)
def schema():
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    if _PG:
        from sqlalchemy import inspect

        with d.transaction(False) as db:
            if (inspect(db.connection()).has_table("users")
                and db.scalar(d.select(d.func.count()).select_from(d.User))):
                raise RuntimeError("Refuse to run destructive test cleanup on a nonempty PostgreSQL database")
    command.upgrade(cfg, "head")
    d.seed()
    yield
    d.engine.dispose()
    shutil.rmtree(_TMP, ignore_errors=True)
    ledger = _TMP / "model-ledger.json"
    if ledger.exists():
        ledger.unlink()


@pytest.fixture(autouse=True)
def clean_state(schema):
    app_mod.rates.clear()
    agent_mod.weather_cache.clear()
    yield
    app_mod.rates.clear()
    agent_mod.weather_cache.clear()
    with d.transaction() as db:
        for model in (
            d.ModelQuota,
            d.Order,
            d.Preview,
            d.Line,
            d.Member,
            d.ChatActionReceipt,
            d.ChatRequest,
            d.Cart,
            d.Token,
            d.Chat,
            d.User,
        ):
            for row in db.scalars(d.select(model)).all():
                db.delete(row)
            db.flush()
    Path(os.environ["MODEL_LEDGER"]).unlink(missing_ok=True)


@pytest.fixture
async def client():
    import httpx

    # HTTP-only tests do not need the MCP session manager. Tests that call /mcp
    # enter the app lifespan inside the test coroutine so anyio's task group is
    # closed by the same task that opened it.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_mod.app),
        base_url=BASE_URL,
        timeout=30,
    ) as c:
        yield c


def bearer(token: str) -> dict:
    return {"Authorization": "Bearer " + token}


async def make_token(client, **overrides) -> str:
    profile = Profile(**overrides).model_dump()
    response = await client.post("/api/eval/token", json=profile)
    assert response.status_code == 200, response.text
    return response.json()["token"]


def email() -> str:
    return f"user-{uuid.uuid4().hex[:10]}@example.test"


async def signup_client(**overrides):
    """Return an independent cookie-holding web client for a signed-up user."""
    import httpx

    web = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_mod.app),
        base_url=BASE_URL,
        timeout=30,
    )
    profile = Profile(
        diet=overrides.pop("diet", "veg"),
        city=overrides.pop("city", "Bengaluru"),
        budget=overrides.pop("budget", 1500),
        address=overrides.pop("address", "12 Original Lane, Bengaluru 560001"),
        allergens=overrides.pop("allergens", []),
        **overrides,
    ).model_dump()
    response = await web.post(
        "/api/auth/signup",
        json={
            "name": "Test User",
            "email": email(),
            "password": "correct horse battery",
            "profile": profile,
        },
    )
    assert response.status_code == 200, response.text
    return web


def redactable_headers(token):
    return bearer(token)
