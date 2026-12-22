"""Group-limit chat requests preserve role and cart scope."""

import json
import uuid

import httpx
import pytest

from genie import app as app_mod
from genie import db as d
from genie.catalog import Profile
from tests.conftest import BASE_URL


async def profile(client, name, budget):
    response = await client.post("/api/auth/demo")
    assert response.status_code == 200
    response = await client.patch(
        "/api/me",
        json={
            "name": name,
            "profile": Profile(diet="veg", budget=budget).model_dump(),
        },
    )
    assert response.status_code == 200
    return response.json()


async def turn(client, text, cart_id=None):
    response = await client.post(
        "/api/chat",
        json={"text": text, "request_id": uuid.uuid4().hex, "cart_id": cart_id},
    )
    assert response.status_code == 200
    events = [json.loads(row) for row in response.text.splitlines() if row]
    return next(event["done"] for event in events if "done" in event)


async def cart(client, cart_id=None):
    response = await client.get(
        "/api/cart", params={"cart_id": cart_id} if cart_id else {}
    )
    assert response.status_code == 200
    return response.json()


async def assert_no_orders(*clients):
    for client in clients:
        assert (await client.get("/api/orders")).json() == []


@pytest.mark.asyncio
async def test_explicit_group_budget_is_host_only_and_preserves_preview():
    async with app_mod.app.router.lifespan_context(app_mod.app):
        transport = httpx.ASGITransport(app=app_mod.app)
        async with (
            httpx.AsyncClient(transport=transport, base_url=BASE_URL) as host,
            httpx.AsyncClient(transport=transport, base_url=BASE_URL) as guest,
        ):
            await profile(host, "Synthetic Host", 1500)
            guest_user = await profile(guest, "Synthetic Guest", 500)
            created = await host.post("/api/groups", json={})
            assert created.status_code == 200
            group = created.json()
            group_id = group["cart_id"]
            joined = await guest.post("/api/groups/join", json={"invite": group["invite"]})
            assert joined.status_code == 200
            assert (await turn(host, "add D0005", group_id))["kind"] == "preview"
            assert (await turn(guest, "add D0001", group_id))["kind"] == "cart"
            assert (await turn(host, "review cart", group_id))["kind"] == "preview"
            before_host = await cart(host, group_id)
            before_guest = await cart(guest, group_id)
            assert before_host["total"] == 629
            assert before_host["budget"] == 1500

            with d.transaction(False) as db:
                original_preview = db.scalar(
                    d.select(d.Preview).where(
                        d.Preview.cart == group_id, d.Preview.stage == "first"
                    )
                )
                assert original_preview is not None
                preview_id = original_preview.id

            denied = await turn(guest, "raise the group budget to 2000", group_id)
            assert denied["kind"] == "blocked"
            assert denied["text"] == "Only the host can change a limit."
            assert denied["trace"][-1]["code"] == "LIMIT"
            assert "options" not in denied
            assert await cart(host, group_id) == before_host
            assert await cart(guest, group_id) == before_guest
            assert (await turn(guest, "yes", group_id))["kind"] == "clarify"
            await assert_no_orders(host, guest)

            with d.transaction(False) as db:
                assert db.get(d.Preview, preview_id).stage == "first"

            # Explicit group commands must not silently change a personal cart.
            personal = await cart(guest)
            for target in (None, guest_user["id"]):
                denied = await turn(guest, "set group budget 400", target)
                assert denied["kind"] == "clarify"
                assert await cart(guest) == personal
            assert await cart(host, group_id) == before_host

            changed = await turn(host, "set group limit 1200", group_id)
            assert changed["kind"] == "cart"
            assert changed["cart"]["total"] == 629
            assert changed["cart"]["budget"] == 1200
            assert changed["cart"]["revision"] == before_host["revision"] + 1
            assert (await cart(guest, group_id))["budget"] == 1200
            with d.transaction(False) as db:
                assert db.get(d.Preview, preview_id).stage == "stale"

            raised = await turn(host, "raise the group budget to 1400", group_id)
            assert raised["kind"] == "cart"
            assert raised["cart"]["budget"] == 1400
            assert raised["cart"]["items"] == before_host["items"]
            assert (await cart(guest, group_id))["budget"] == 1400
            assert (await host.get("/api/me")).json()["profile"]["budget"] == 1500
            assert (await guest.get("/api/me")).json()["profile"]["budget"] == 500
            await assert_no_orders(host, guest)
