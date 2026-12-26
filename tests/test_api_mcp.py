"""HTTP and MCP transport contracts: auth, isolation, filters, streaming, schemas."""

import json
import time
from contextlib import asynccontextmanager

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from genie import app as app_mod
from genie import commerce as co
from genie import db as d
from genie import tools as t
from genie.catalog import Profile, travel
from tests.conftest import BASE_URL, bearer, email, make_token


def web_user(**overrides):
    raw = {
        "diet": "nonveg",
        "allergens": [],
        "city": "Bengaluru",
        "budget": 5000,
        "address": "14 Church Street, Bengaluru 560001",
    }
    raw.update(overrides)
    mailbox = email()
    with d.transaction() as db:
        _, token = d.make_user(
            db,
            Profile(**raw).model_dump(),
            "user",
            "Web User",
            mailbox,
            "correct horse battery",
        )
        return token, mailbox


def tool(cls, raw, fn, **args):
    holder = t.bearer.set(raw)
    try:
        return t.call(cls, fn, **args)
    finally:
        t.bearer.reset(holder)


def playable_order(raw):
    added = tool(t.Basket, raw, co.change, dish_id="D0001", quantity=1)
    assert added.ok
    q = tool(t.Quote, raw, co.preview)
    assert q.ok
    placed = tool(t.Receipt, raw, co.place, confirmation_id=q.confirmation_id)
    assert placed.ok
    return added, placed


@asynccontextmanager
async def mcp_session(raw):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_mod.app),
        base_url=BASE_URL,
        headers=bearer(raw),
        timeout=30,
    ) as http, streamable_http_client(BASE_URL + "/mcp", http_client=http) as (
        read,
        write,
        _,
    ), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def mcp_call(session, name, args=None):
    result = await session.call_tool(name, args or {})
    assert not result.isError, result
    return result.structuredContent


@pytest.mark.asyncio
async def test_signup_login_logout_and_scope_separation(client):
    mailbox = email()
    profile = Profile(
        diet="veg", city="Pune", budget=700, address="5 Test Road, Pune 411001"
    ).model_dump()
    body = {
        "name": "Asha",
        "email": mailbox,
        "password": "correct horse battery",
        "profile": profile,
    }
    created = await client.post("/api/auth/signup", json=body)
    assert created.status_code == 200, created.text
    assert created.json()["name"] == "Asha"
    assert "password" not in created.text
    assert "twiggy" in client.cookies
    assert (await client.get("/api/me")).status_code == 200
    duplicate = await client.post("/api/auth/signup", json=body)
    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "UNAVAILABLE"

    logged_out = await client.post("/api/auth/logout")
    assert logged_out.status_code == 200
    assert (await client.get("/api/me")).status_code == 401

    bad_origin = await client.post(
        "/api/auth/login",
        headers={"Origin": "https://evil.example"},
        json={"email": mailbox, "password": "correct horse battery"},
    )
    assert bad_origin.status_code == 403
    wrong = await client.post(
        "/api/auth/login",
        json={"email": mailbox, "password": "wrong password"},
    )
    assert wrong.status_code == 401
    good = await client.post(
        "/api/auth/login",
        json={"email": mailbox, "password": "correct horse battery"},
    )
    assert good.status_code == 200
    assert (await client.get("/api/me")).json()["profile"]["budget"] == 700

    eval_one = await make_token(client, city="Pune", budget=750)
    eval_two = await make_token(client, city="Pune", budget=750)
    assert eval_one != eval_two
    assert (await client.get("/api/me", headers=bearer(eval_one))).status_code == 401
    assert (await client.get("/api/cart", headers=bearer(eval_one))).status_code == 200
    cart_one = (await client.get("/api/cart", headers=bearer(eval_one))).json()
    cart_two = (await client.get("/api/cart", headers=bearer(eval_two))).json()
    assert cart_one["cart_id"] != cart_two["cart_id"]
    foreign = await client.get(
        "/api/cart", params={"cart_id": cart_one["cart_id"]}, headers=bearer(eval_two)
    )
    assert foreign.status_code == 404
    client.cookies.clear()
    missing = await client.get("/api/cart")
    assert missing.status_code == 401
    assert missing.headers.get("www-authenticate") == "Bearer"


@pytest.mark.asyncio
async def test_origin_headers_trusted_host_and_cookie_write(client):
    health = await client.get("/api/health")
    assert health.status_code == 200
    assert health.headers["x-content-type-options"] == "nosniff"
    assert health.headers["referrer-policy"] == "no-referrer"
    assert health.headers["x-frame-options"] == "DENY"
    assert health.headers["cache-control"] == "no-store"
    assert (await client.get("/api/health", headers={"Host": "evil.example"})).status_code == 400

    raw, _ = web_user()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_mod.app),
        base_url=BASE_URL,
        cookies={"twiggy": raw},
        timeout=30,
    ) as browser:
        blocked = await browser.post(
            "/api/cart/items",
            headers={"Origin": "https://evil.example"},
            json={"dish_id": "D0001", "quantity": 1},
        )
        assert blocked.status_code == 403
        same = await browser.post(
            "/api/cart/items",
            headers={"Origin": BASE_URL},
            json={"dish_id": "D0001", "quantity": 1},
        )
        assert same.status_code == 200 and same.json()["ok"] is True
        # An explicit bearer is not a browser cookie and is allowed cross-origin.
        bearer_write = await client.post(
            "/api/cart/items",
            headers={**bearer(raw), "Origin": "https://external.example"},
            json={"dish_id": "D0005", "quantity": 1},
        )
        assert bearer_write.status_code == 200


@pytest.mark.asyncio
async def test_expired_and_invalid_tokens_rejected(client):
    raw, _ = web_user()
    with d.transaction() as db:
        record = db.get(d.Token, d.digest(raw))
        record.expires = time.time() - 1
    assert (await client.get("/api/me", headers=bearer(raw))).status_code == 401
    assert (await client.post("/mcp", headers=bearer(raw))).status_code == 401
    assert (await client.get("/api/cart", headers=bearer("not-a-token"))).status_code == 401


@pytest.mark.asyncio
async def test_cross_account_cart_preview_and_order_isolation(client):
    owner = await make_token(client, city="Bengaluru", budget=1000)
    intruder = await make_token(client, city="Bengaluru", budget=1000)
    added = await client.post(
        "/api/cart/items",
        headers=bearer(owner),
        json={"dish_id": "D0001", "quantity": 1},
    )
    assert added.status_code == 200 and added.json()["ok"] is True
    cart = added.json()
    line_id = cart["items"][0]["line_id"]

    foreign_cart = await client.get(
        "/api/cart",
        headers=bearer(intruder),
        params={"cart_id": cart["cart_id"]},
    )
    assert foreign_cart.status_code == 404
    foreign_edit = await client.patch(
        f"/api/cart/items/{line_id}",
        headers=bearer(intruder),
        json={"quantity": 2},
    )
    assert foreign_edit.status_code == 404
    foreign_preview = await client.post(
        "/api/orders/preview",
        headers=bearer(intruder),
        json={"cart_id": cart["cart_id"]},
    )
    assert foreign_preview.status_code == 404
    missing = await client.post(
        "/api/orders",
        headers=bearer(owner),
        json={"confirmation_id": "missing"},
    )
    assert missing.status_code == 409
    assert missing.json()["code"] == "INVALID_PREVIEW"

    preview = await client.post(
        "/api/orders/preview", headers=bearer(owner), json={}
    )
    assert preview.status_code == 200 and preview.json()["ok"] is True
    confirmation = preview.json()["confirmation_id"]
    foreign_place = await client.post(
        "/api/orders",
        headers=bearer(intruder),
        json={"confirmation_id": confirmation, "request_id": "foreign-request"},
    )
    assert foreign_place.status_code == 409
    assert foreign_place.json()["code"] == "INVALID_PREVIEW"
    placed = await client.post(
        "/api/orders",
        headers=bearer(owner),
        json={"confirmation_id": confirmation, "request_id": "owner-request"},
    )
    assert placed.status_code == 200 and placed.json()["ok"] is True
    order_id = placed.json()["order_id"]
    foreign_order = await client.get(
        f"/api/orders/{order_id}", headers=bearer(intruder)
    )
    assert foreign_order.status_code == 404
    foreign_cancel = await client.post(
        f"/api/orders/{order_id}/cancel", headers=bearer(intruder)
    )
    assert foreign_cancel.status_code == 404
    history = await client.get("/api/orders", headers=bearer(owner))
    assert [row["order_id"] for row in history.json() if row["status"] == "PLACED"] == [
        order_id
    ]


@pytest.mark.asyncio
async def test_duplicate_dish_names_target_distinct_lines(client):
    raw, _ = web_user()
    first = await client.post(
        "/api/cart/items", headers=bearer(raw), json={"dish_id": "D0004", "quantity": 1}
    )
    second = await client.post(
        "/api/cart/items", headers=bearer(raw), json={"dish_id": "D0003", "quantity": 1}
    )
    assert first.status_code == second.status_code == 200
    cart = second.json()
    assert d.DISH["D0003"]["name"] == d.DISH["D0004"]["name"]
    lines = {row["dish_id"]: row for row in cart["items"]}
    assert set(lines) == {"D0003", "D0004"}
    assert lines["D0003"]["line_id"] != lines["D0004"]["line_id"]
    changed = await client.patch(
        f"/api/cart/items/{lines['D0003']['line_id']}",
        headers=bearer(raw),
        json={"quantity": 2, "expected_revision": cart["revision"]},
    )
    assert changed.status_code == 200 and changed.json()["ok"] is True
    after = {row["dish_id"]: row for row in changed.json()["items"]}
    assert after["D0003"]["quantity"] == 2
    assert after["D0004"]["quantity"] == 1
    stale = await client.patch(
        f"/api/cart/items/{lines['D0004']['line_id']}",
        headers=bearer(raw),
        json={"quantity": 3, "expected_revision": cart["revision"]},
    )
    assert stale.status_code == 409 and stale.json()["code"] == "STALE"


@pytest.mark.asyncio
async def test_combined_filters_eta_boundary_closed_and_menu(client):
    raw = await make_token(client, city="Bengaluru", budget=1000, diet="veg")
    with d.transaction(False) as db:
        user = d.identify(db, raw)
        eta = travel(user.profile, d.REST["R001"]) + d.DISH["D0025"]["prep_minutes"]
    menu = await client.get(
        "/api/restaurants/R001/menu",
        headers=bearer(raw),
        params=[
            ("query", "Mysore Masala Dosa (Large)"),
            ("diet", "veg"),
            ("max_price", "343"),
            ("min_spice", "4"),
            ("max_spice", "4"),
            ("max_eta", str(eta)),
            ("allergens", "dairy"),
        ],
    )
    assert menu.status_code == 200
    dishes = menu.json()["dishes"]
    assert [x["dish_id"] for x in dishes] == ["D0025"]
    tight = await client.get(
        "/api/restaurants/R001/menu",
        headers=bearer(raw),
        params={"query": "Mysore Masala Dosa (Large)", "max_eta": eta - 1},
    )
    assert tight.status_code == 200 and tight.json()["count"] == 0

    found = await client.get(
        "/api/restaurants",
        headers=bearer(raw),
        params={"query": "dosa", "diet": "veg", "limit": 2, "offset": 0},
    )
    assert found.status_code == 200
    payload = found.json()
    assert payload["ok"] is True and len(payload["restaurants"]) <= 2
    assert all(
        all("dosa" in field.lower() for field in [row["name"]])
        or any(
            "dosa" in dish_name.lower()
            for dish_name in [
                d.DISH[dish_id]["name"] for dish_id in row["matching_dish_ids"]
            ]
        )
        for row in payload["restaurants"]
    )

    closed_id = next(rid for rid, row in d.REST.items() if not row["is_open"])
    closed_dish = next(
        did for did, dish in d.DISH.items() if dish["restaurant_id"] == closed_id
    )
    closed_city = d.REST[closed_id]["city"]
    closed_raw = await make_token(
        client, city=closed_city, budget=5000, diet="nonveg", allergens=[]
    )
    closed_search = await client.get(
        "/api/restaurants",
        headers=bearer(closed_raw),
        params={"city": closed_city, "query": d.DISH[closed_dish]["name"]},
    )
    assert closed_id not in {
        row["restaurant_id"] for row in closed_search.json()["restaurants"]
    }
    closed_add = await client.post(
        "/api/cart/items",
        headers=bearer(closed_raw),
        json={"dish_id": closed_dish, "quantity": 1},
    )
    assert closed_add.status_code == 409
    assert closed_add.json()["ok"] is False and closed_add.json()["code"] == "CLOSED"


@pytest.mark.asyncio
async def test_group_invite_expiry_foreign_access_and_listing(client):
    host, _ = web_user()
    guest, _ = web_user()
    outsider, _ = web_user()
    created = await client.post("/api/groups", headers=bearer(host), json={})
    assert created.status_code == 200
    group_id, invite = created.json()["cart_id"], created.json()["invite"]
    first_join = await client.post(
        "/api/groups/join", headers=bearer(guest), json={"invite": invite}
    )
    assert first_join.status_code == 200
    again_join = await client.post(
        "/api/groups/join", headers=bearer(guest), json={"invite": invite}
    )
    assert again_join.status_code == 200
    foreign = await client.get(
        "/api/cart", headers=bearer(outsider), params={"cart_id": group_id}
    )
    assert foreign.status_code == 404
    own = await client.get(
        "/api/cart", headers=bearer(host), params={"cart_id": group_id}
    )
    assert own.status_code == 200
    listed = await client.get("/api/groups", headers=bearer(host))
    assert listed.status_code == 200
    assert any(row["cart_id"] == group_id for row in listed.json())
    not_listed = await client.get("/api/groups", headers=bearer(outsider))
    assert all(row["cart_id"] != group_id for row in not_listed.json())
    with d.transaction() as db:
        db.get(d.Cart, group_id).expiry = time.time() - 1
    late = await client.post(
        "/api/groups/join", headers=bearer(outsider), json={"invite": invite}
    )
    assert late.status_code == 404 and late.json()["code"] == "INVITE"


@pytest.mark.asyncio
async def test_sse_terminal_order_event_and_auth(client):
    raw, _ = web_user()
    _, placed = playable_order(raw)
    cancelled = await client.post(
        f"/api/orders/{placed.order_id}/cancel", headers=bearer(raw)
    )
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "CANCELLED"
    async with client.stream(
        "GET",
        "/api/events",
        params={"order_id": placed.order_id},
        headers=bearer(raw),
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        lines = [
            line
            async for line in response.aiter_lines()
            if line.startswith("data:")
        ]
    assert lines and '"status": "CANCELLED"' in lines[0]
    assert '"can_cancel": false' in lines[0]
    # A reconnecting client receives the durable current order state again.
    async with client.stream(
        "GET",
        "/api/events",
        params={"order_id": placed.order_id},
        headers=bearer(raw),
    ) as reconnected:
        assert reconnected.status_code == 200
        replay = [
            line
            async for line in reconnected.aiter_lines()
            if line.startswith("data:")
        ]
    assert replay == lines
    assert (await client.get("/api/events")).status_code == 401


@pytest.mark.asyncio
async def test_chat_ndjson_stream_tool_trace_replay_and_reset(client):
    raw, _ = web_user()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        body = {"text": "view cart", "request_id": "chat-request-0001"}
        async with client.stream(
            "POST", "/api/chat", headers=bearer(raw), json=body
        ) as response:
            assert response.status_code == 200, await response.aread()
            assert response.headers["content-type"].startswith("application/x-ndjson")
            lines = [
                json.loads(line)
                async for line in response.aiter_lines()
                if line.strip()
            ]
        tool_events = [row["tool"] for row in lines if "tool" in row]
        assert any(row["name"] == "view_cart" for row in tool_events)
        text = "".join(row["delta"] for row in lines if "delta" in row)
        assert "Your cart totals" in text
        done = next(row["done"] for row in lines if "done" in row)
        assert done["kind"] == "cart"

        # Replaying the same request ID returns the stored reply, not a new run.
        async with client.stream(
            "POST", "/api/chat", headers=bearer(raw), json=body
        ) as replay:
            replay_lines = [
                json.loads(line)
                async for line in replay.aiter_lines()
                if line.strip()
            ]
        assert next(row["done"] for row in replay_lines if "done" in row) == done

        reset = await client.post("/api/chat/reset", headers=bearer(raw), json={})
        assert reset.status_code == 200 and reset.json()["ok"] is True
        with d.transaction(False) as db:
            user = d.identify(db, raw, True)
            chat = db.get(d.Chat, d.digest(user.id + "|None"))
            assert chat.state == {} and chat.active_request is None
            assert chat.generation == 2
        short = await client.post(
            "/api/chat",
            headers=bearer(raw),
            json={"text": "view cart", "request_id": "short"},
        )
        assert short.status_code == 422 and short.json()["code"] == "INVALID"


@pytest.mark.asyncio
async def test_mcp_direct_bearer_initialize_without_redirect(client):
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1"},
        },
    }
    headers = {"Accept": "application/json, text/event-stream"}
    missing = await client.post("/mcp", headers=headers, json=body)
    assert missing.status_code == 401
    assert missing.headers.get("www-authenticate") == "Bearer"
    assert (await client.get("/mcp")).status_code == 401
    raw, _ = web_user()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        direct = await client.post(
            "/mcp", headers={**headers, **bearer(raw)}, json=body
        )
        assert direct.status_code == 200, direct.text
        assert "location" not in direct.headers
        payload = direct.json()
        assert payload["jsonrpc"] == "2.0" and payload["id"] == 1
        assert "serverInfo" in payload["result"]


@pytest.mark.asyncio
async def test_mcp_sdk_all_schemas_tools_and_isolation():
    raw, _ = web_user(diet="veg")
    other, _ = web_user(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        async with mcp_session(raw) as session:
            listing = await session.list_tools()
            names = [tool.name for tool in listing.tools]
            assert names == [
                "search_restaurants",
                "get_menu",
                "add_to_cart",
                "view_cart",
                "preview_order",
                "place_order",
                "track_order",
                "cancel_order",
            ]
            expected = {
                "search_restaurants": {
                    "city", "query", "cuisine", "veg_only", "diet", "allergens",
                    "max_price", "min_rating", "max_eta", "min_spice", "max_spice",
                    "limit", "offset", "include_closed",
                },
                "get_menu": {
                    "restaurant_id", "query", "veg_only", "diet", "allergens",
                    "max_price", "max_eta", "min_spice", "max_spice",
                },
                "add_to_cart": {
                    "dish_id", "quantity", "operation", "line_id", "cart_id",
                    "expected_revision", "shared", "constraints", "budget_approval",
                    "new_limit",
                },
                "view_cart": {"cart_id"},
                "preview_order": {"cart_id"},
                "place_order": {
                    "confirmation_id", "second_confirmation_id", "request_id",
                },
                "track_order": {"order_id"},
                "cancel_order": {"order_id"},
            }
            for tool in listing.tools:
                assert tool.description
                assert tool.inputSchema["type"] == "object"
                assert expected[tool.name] <= set(tool.inputSchema["properties"])
                assert tool.outputSchema and tool.outputSchema["properties"]

            search = await mcp_call(
                session,
                "search_restaurants",
                {"city": "Bengaluru", "query": "dosa", "diet": "veg"},
            )
            assert search["ok"] is True and search["restaurants"]
            menu = await mcp_call(
                session,
                "get_menu",
                {"restaurant_id": "R001", "query": "dosa", "diet": "veg"},
            )
            assert menu["ok"] is True and menu["dishes"]
            blocked = await mcp_call(session, "add_to_cart", {"dish_id": "D0002"})
            assert blocked["ok"] is False and blocked["code"] == "DIET"
            added = await mcp_call(session, "add_to_cart", {"dish_id": "D0001"})
            assert added["ok"] is True and added["total"] == 343
            line_id = added["items"][0]["line_id"]
            edited = await mcp_call(
                session,
                "add_to_cart",
                {
                    "operation": "set",
                    "line_id": line_id,
                    "quantity": 2,
                    "expected_revision": added["revision"],
                },
            )
            assert edited["ok"] and edited["total"] == 686
            cart = await mcp_call(session, "view_cart")
            assert cart["ok"] and cart["total"] == 686
            preview = await mcp_call(session, "preview_order")
            assert preview["ok"] and preview["confirmation_id"]
            placed = await mcp_call(
                session,
                "place_order",
                {
                    "confirmation_id": preview["confirmation_id"],
                    "request_id": "mcp-flow-request-0001",
                },
            )
            assert placed["ok"] and placed["status"] == "PLACED"
            tracked = await mcp_call(
                session, "track_order", {"order_id": placed["order_id"]}
            )
            assert tracked["ok"] and tracked["status"] == "PLACED"
            cancelled = await mcp_call(
                session, "cancel_order", {"order_id": placed["order_id"]}
            )
            assert cancelled["ok"] and cancelled["status"] == "CANCELLED"
            order_id = placed["order_id"]
        async with mcp_session(other) as intruder:
            foreign = await mcp_call(
                intruder, "track_order", {"order_id": order_id}
            )
            assert foreign["ok"] is False and foreign["code"] == "NOT_FOUND"


@pytest.mark.asyncio
async def test_order_restriction_survives_chat_reset_and_failed_edit(client):
    raw, _ = web_user()
    headers = bearer(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for index, text in enumerate(["add D0001", "keep this order under 200"]):
            reply = await client.post("/api/chat", headers=headers, json={
                "text": text, "request_id": f"reset-rule-{index}"
            })
            assert reply.status_code == 200
        reset = await client.post("/api/chat/reset", headers=headers, json={})
        assert reset.status_code == 200
        failed = await client.post("/api/cart/items", headers=headers, json={"dish_id": "D0005"})
        assert failed.json()["code"] == "BUDGET"
        quote = await client.post("/api/orders/preview", headers=headers, json={})
        assert quote.json()["code"] == "BUDGET"
        assert (await client.get("/api/orders", headers=headers)).json() == []
