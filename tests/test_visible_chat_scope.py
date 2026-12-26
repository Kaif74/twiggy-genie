"""Visible chat scopes, immutable selection tokens and authorized cart binding."""

import json
from uuid import uuid4

import pytest

from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import web_user


def actor():
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=500)
    with d.transaction(False) as db:
        return raw, d.identify(db, raw)


async def say(client, raw, text, view=None, *, rid=None, cid=None, select=None):
    body = {"text": text, "request_id": rid or uuid4().hex}
    if view is not None:
        body["view_id"] = view
    if cid is not None:
        body["cart_id"] = cid
    if select is not None:
        body["selection"] = select
    res = await client.post("/api/chat", headers=bearer(raw), json=body)
    if res.status_code != 200:
        return res.status_code, res.json()
    events = [json.loads(line) for line in res.text.splitlines() if line]
    event = next(e for e in events if "done" in e or "error" in e)
    assert "done" in event, event
    assert event["request_id"] == body["request_id"]
    return 200, event["done"]


def choice(result, did=None):
    return {"dish_id": did or result["options"][0]["id"], "result_set_id": result["result_set"]["id"], "shared": False}


def snapshot(uid, view=None, cid=None):
    cid = cid or uid
    with d.transaction(False) as db:
        cart = db.get(d.Cart, cid)
        chat = db.get(d.Chat, replay.scope_key(uid, cid, view))
        assert not db.scalar(d.select(d.func.count()).select_from(d.Order))
        return {
            "items": sorted((line.dish, line.quantity) for line in db.scalars(d.select(d.Line).where(d.Line.cart == cid))),
            "cart_revision": cart.revision, "rules": cart.rules,
            "chat": chat.state if chat else {},
        }


@pytest.mark.asyncio
async def test_same_account_two_views_and_fresh_reload_never_share_hidden_options(client):
    raw, u = actor()
    view_a, view_b, fresh = uuid4().hex, uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        _, desserts = await say(client, raw, "Show desserts under 250", view_a)
        _, dosa = await say(client, raw, "Show dosa under 500", view_b)
        assert desserts["options"][0]["id"] != dosa["options"][0]["id"]
        assert desserts["result_set"]["id"] != dosa["result_set"]["id"]
        # Fresh mount/reload never resumes a transcript that isn't visible.
        blank = await say(client, raw, "add it", fresh)
        assert blank[1]["kind"] == "clarify" and snapshot(u.id)["items"] == []
        selected = await say(client, raw, "add it", view_a)
        assert selected[1]["kind"] == "preview"
        assert snapshot(u.id)["items"] == [(desserts["options"][0]["id"], 1)]
        other = choice(dosa)
        stale = await say(client, raw, "add " + other["dish_id"], view_b, select=other)
        assert stale[0] == 409 and stale[1]["code"] == "STALE_SELECTION"
        assert snapshot(u.id)["items"] == [(desserts["options"][0]["id"], 1)]


@pytest.mark.asyncio
async def test_versioned_card_rejects_old_or_other_view_and_unrelated_cap(client):
    raw, u = actor()
    view, other_view = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        _, old = await say(client, raw, "Show desserts under 160", view)
        other = await say(client, raw, "view cart", other_view)
        assert other[1]["kind"] == "cart"
        selected = choice(old)
        forged = await say(client, raw, "add " + selected["dish_id"], other_view, select=selected)
        assert forged[0] == 409 and forged[1]["code"] == "STALE_SELECTION"
        _, latest = await say(client, raw, "Show dosa under 500", view)
        assert old["result_set"]["id"] != latest["result_set"]["id"]
        before = snapshot(u.id, view)
        stale = await say(client, raw, "add " + selected["dish_id"], view, select=selected)
        assert stale[0] == 409 and stale[1]["code"] == "STALE_SELECTION"
        assert snapshot(u.id, view) == before
        invalid = choice(latest, selected["dish_id"])
        rejected_id = uuid4().hex
        rejected = await say(client, raw, "add " + invalid["dish_id"], view, rid=rejected_id, select=invalid)
        assert rejected[0] == 409 and rejected[1]["code"] == "STALE_SELECTION"
        assert await say(client, raw, "add " + invalid["dish_id"], view, rid=rejected_id, select=invalid) == rejected
        valid = choice(latest)
        collision = await say(client, raw, "add " + valid["dish_id"], view, rid=rejected_id, select=valid)
        assert collision[0] == 409 and collision[1]["code"] == "REQUEST_ID_CONFLICT"
        # A deliberate exact typed item outside the current result set is
        # legal, but does not inherit the dosa search's price constraint.
        explicit = await say(client, raw, "add " + selected["dish_id"], view)
        assert explicit[1]["kind"] == "preview"
        assert snapshot(u.id)["items"] == [(selected["dish_id"], 1)]
        assert snapshot(u.id)["rules"].get("max_total") is None


@pytest.mark.asyncio
async def test_exact_choice_origin_cap_and_idempotency_payload_binding(client):
    raw, u = actor()
    view, rid = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        _, browse = await say(client, raw, "Show desserts under 160", view)
        selected = choice(browse, browse["options"][1]["id"])
        malformed = await say(client, raw, "no", view, select=selected)
        assert malformed[0] == 422 and malformed[1]["code"] == "INVALID_SELECTION"
        original = await say(client, raw, "add " + selected["dish_id"], view, rid=rid, select=selected)
        assert original[1]["kind"] == "preview"
        assert snapshot(u.id)["items"] == [(selected["dish_id"], 1)]
        assert snapshot(u.id)["rules"]["max_total"] == 159
        assert await say(client, raw, "add " + selected["dish_id"], view, rid=rid, cid=u.id, select=selected) == original
        mismatch = await say(client, raw, "add " + selected["dish_id"], uuid4().hex, rid=rid, select=selected)
        assert mismatch[0] == 409 and mismatch[1]["code"] == "REQUEST_ID_CONFLICT"
        assert snapshot(u.id)["items"] == [(selected["dish_id"], 1)]


@pytest.mark.asyncio
async def test_reset_and_alias_isolation_and_expiry(client):
    raw, u = actor()
    other_raw, _ = actor()
    view_a, view_b = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        _, first = await say(client, raw, "Show desserts under 250", view_a)
        _, second = await say(client, raw, "What about under 160?", view_a, cid=u.id)
        assert second["kind"] == "options" and second["result_set"]["id"] != first["result_set"]["id"]
        _, other = await say(client, raw, "Show dosa under 500", view_b)
        assert (await say(client, other_raw, "view cart", view_a, cid=u.id))[0] == 404
        assert (await say(client, raw, "view cart", view_a, cid=""))[0] == 422
        reset = await client.post("/api/chat/reset", headers=bearer(raw), json={"cart_id": u.id, "view_id": view_a})
        assert reset.status_code == 200
        assert snapshot(u.id, view_a)["chat"] == {}
        assert snapshot(u.id, view_b)["chat"]["result_set"]["id"] == other["result_set"]["id"]
        assert (await say(client, raw, "add it", view_a))[1]["kind"] == "clarify"
        selected = choice(other)
        with d.transaction() as db:
            chat = db.get(d.Chat, replay.scope_key(u.id, u.id, view_b))
            chat.state = {**chat.state, "result_set": {**chat.state["result_set"], "expires": d.now() - 1}}
        stale = await say(client, raw, "add " + selected["dish_id"], view_b, select=selected)
        assert stale[0] == 409 and stale[1]["code"] == "STALE_SELECTION"
        assert snapshot(u.id)["items"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["profile", "cart", "group_join"])
async def test_result_set_invalidated_by_independent_policy_and_cart_revision(client, change):
    raw, u = actor()
    other_raw, _ = actor()
    view, cid, invite = uuid4().hex, None, None
    async with a.app.router.lifespan_context(a.app):
        if change == "group_join":
            group = (await client.post("/api/groups", headers=bearer(raw), json={})).json()
            cid, invite = group["cart_id"], group["invite"]
        _, browse = await say(client, raw, "Show desserts under 250", view, cid=cid)
        selected = choice(browse)
        if change == "profile":
            res = await client.patch("/api/me", headers=bearer(raw), json={"profile": {**u.profile, "city": "Delhi"}})
        elif change == "cart":
            res = await client.post("/api/cart/items", headers=bearer(raw), json={"dish_id": selected["dish_id"]})
        else:
            res = await client.post("/api/groups/join", headers=bearer(other_raw), json={"invite": invite})
        assert res.status_code == 200
        before = snapshot(u.id, view, cid)
        stale = await say(client, raw, "add " + selected["dish_id"], view, cid=cid, select=selected)
        assert stale[0] == 409 and stale[1]["code"] == "STALE_SELECTION"
        assert snapshot(u.id, view, cid) == before


@pytest.mark.asyncio
async def test_other_view_read_does_not_expire_current_cached_result(client):
    raw, _ = actor()
    view_a, view_b, rid = uuid4().hex, uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        first = await say(client, raw, "Show desserts under 250", view_a, rid=rid)
        await say(client, raw, "Show dosa under 500", view_b)
        assert await say(client, raw, "Show desserts under 250", view_a, rid=rid) == first


@pytest.mark.asyncio
async def test_explicit_menu_choice_does_not_inherit_even_matching_browse_cap(client):
    raw, u = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        _, options = await say(client, raw, "Show desserts under 160", view)
        did = options["options"][0]["id"]
        exact = {"dish_id": did, "result_set_id": None, "shared": False}
        selected = await say(client, raw, "add " + did, view, select=exact)
        assert selected[1]["kind"] == "preview"
        assert snapshot(u.id)["items"] == [(did, 1)]
        assert "max_total" not in snapshot(u.id)["rules"]


@pytest.mark.asyncio
async def test_result_token_cannot_cross_account_group_or_decline(client):
    raw, u = actor()
    foreign, other = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        _, options = await say(client, raw, "Show desserts under 250", view)
        selected = choice(options)
        assert (await say(client, foreign, "add " + selected["dish_id"], view, select=selected))[0] == 409
        assert snapshot(other.id)["items"] == []
        group = (await client.post("/api/groups", headers=bearer(raw), json={})).json()["cart_id"]
        assert (await say(client, raw, "add " + selected["dish_id"], view, cid=group, select=selected))[0] == 409
        assert snapshot(u.id, view, group)["items"] == []
        assert (await say(client, raw, "no", view))[1]["kind"] == "declined"
        assert (await say(client, raw, "add " + selected["dish_id"], view, select=selected))[0] == 409
        assert snapshot(u.id)["items"] == []


@pytest.mark.asyncio
async def test_cached_browser_without_view_id_fails_closed_legacy_api_retained(client):
    raw, u = actor()
    async with a.app.router.lifespan_context(a.app):
        _, old = await say(client, raw, "Show desserts under 250")
        assert old["kind"] == "options"
        headers = {**bearer(raw), "Sec-Fetch-Mode": "cors", "Sec-Fetch-Site": "same-origin"}
        blocked = await client.post("/api/chat", headers=headers, json={"text": "add it", "request_id": uuid4().hex})
        assert blocked.status_code == 409 and blocked.json()["code"] == "CHAT_VIEW_REQUIRED"
        reset = await client.post("/api/chat/reset", headers=headers, json={})
        assert reset.status_code == 409 and reset.json()["code"] == "CHAT_VIEW_REQUIRED"
        assert snapshot(u.id)["items"] == []
        # Programmatic single-conversation compatibility, not a second mounted browser.
        followup = await say(client, raw, "What about under 160?")
        assert followup[1]["kind"] == "options"


@pytest.mark.asyncio
async def test_internal_policy_search_cannot_take_another_cart_scope(client):
    from tests.test_chat_replay import internal_mcp, invoke

    raw, u = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        group = (await client.post("/api/groups", headers=bearer(raw), json={})).json()["cart_id"]
        admission = replay.reserve(raw, u, "Show dosa", uuid4().hex, None, view)
        async with internal_mcp(raw, admission.lease) as mcp:
            denied = await invoke(mcp, "search_restaurants", {"query": "dosa", "cart_id": group})
            assert not denied["ok"] and denied["code"] == "CHAT_STALE"
            unscoped = await invoke(mcp, "search_restaurants", {"query": "dosa"})
            assert not unscoped["ok"] and unscoped["code"] == "CHAT_STALE"
            admitted = await invoke(mcp, "search_restaurants", {"query": "dosa", "cart_id": u.id})
            assert admitted["ok"]
        assert replay.complete(admission, {}, None, raw)
        async with internal_mcp(raw) as mcp:
            public = await invoke(mcp, "search_restaurants", {"query": "dosa"})
            assert public["ok"]
        assert snapshot(u.id)["items"] == [] and snapshot(u.id, cid=group)["items"] == []
