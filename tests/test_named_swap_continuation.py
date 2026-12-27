"""Actual scoped graph/commerce replacement, never a visible Add offer."""
from uuid import uuid4

import pytest

from genie import app as a
from tests.conftest import bearer
from tests.test_cart_reference_rollout import chat, raw_actor, read_only
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_visible_chat_scope import say, snapshot


def mode(monkeypatch, flag):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", flag)
    if flag == "off":
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


def unchanged(before, after):
    assert (after["items"], after["cart_revision"], after["rules"]) == (
        before["items"], before["cart_revision"], before["rules"],
    )


def no_add_cards(reply):
    assert reply["kind"] != "options" and not reply.get("options") and not reply.get("result_set")


async def seed(client, raw, view, did="D2721", qty=2, cap=249):
    limit = await chat(client, raw, f"set limit {cap}", view)
    assert limit["kind"] == "cart", limit
    made = await chat(client, raw, f"add {qty} {did}", view)
    assert made["kind"] == "preview", made


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_user_pani_puri_exact_conversation(client, monkeypatch, fake_provider, flag):  # noqa: F811
    mode(monkeypatch, flag)
    calls, _, _ = fake_provider
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view)
        before = snapshot(uid, view)
        start = len(calls)
        first = await chat(client, raw, "actually swap it for regular pani puri", view)
        assert first["kind"] == "preview", first
        no_add_cards(first)
        changed = snapshot(uid, view)
        assert changed["items"] == [("D2707", 2)] and changed["rules"] == before["rules"]
        assert first["cart"]["total"] == 184
        n = len(calls)
        second = await chat(client, raw, "pani puri regular", view)
        read_only(second)
        no_add_cards(second)
        assert second["kind"] in {"cart", "clarify"}, second
        unchanged(changed, snapshot(uid, view))
        third = await chat(client, raw, "yeah swap these with the pani puri special in the cart", view)
        assert third["kind"] == "preview", third
        no_add_cards(third)
        final = snapshot(uid, view)
        assert final["items"] == [("D2721", 2)] and final["rules"] == before["rules"]
        assert third["cart"]["total"] == 184
        assert len(calls) == n == start


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_ambiguous_replacement_durable_and_no_add(client, monkeypatch, fake_provider, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view)
        before = snapshot(uid, view)
        ask = await chat(client, raw, "swap it for vada pav combo", view)
        assert ask["kind"] == "clarify", ask
        no_add_cards(ask)
        read_only(ask)
        pending = snapshot(uid, view)["chat"]["pending"]
        assert pending["kind"] == "swap_replacement" and pending["stage"] == "dish"
        assert set(pending["candidates"]) == {"D2713", "D2717"}
        for answer in ("yes", "vada pav combo", "replace with D2721"):
            response = await chat(client, raw, answer, view)
            no_add_cards(response)
            read_only(response)
            unchanged(before, snapshot(uid, view))
        # Exact candidate from this scoped replacement question; replay never adds.
        rid = uuid4().hex
        code, replacement = await say(client, raw, "replace with D2717", view, rid=rid)
        assert code == 200 and replacement["kind"] == "preview", replacement
        final = snapshot(uid, view)
        assert final["items"] == [("D2717", 2)] and final["rules"] == before["rules"]
        code, replayed = await say(client, raw, "replace with D2717", view, rid=rid)
        assert code == 200 and replayed == replacement
        unchanged(final, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_replacement_scope_reset_and_stale_cart(client, monkeypatch, fake_provider, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=800)
        await chat(client, raw, "swap it for vada pav combo", view)
        before = snapshot(uid, view)
        unrelated = await chat(client, raw, "replace with D2717", other)
        no_add_cards(unrelated)
        read_only(unrelated)
        unchanged(before, snapshot(uid, view))
        # A cart mutation in a different context invalidates the question.
        changed = await chat(client, raw, "add 1 D2721", other)
        assert changed["kind"] == "preview", changed
        current = snapshot(uid, view)
        assert current["items"] == [("D2721", 3)]
        stale = await chat(client, raw, "replace with D2717", view)
        no_add_cards(stale)
        read_only(stale)
        unchanged(current, snapshot(uid, view))
        # A new replacement, then reset: code tombstones are denial-only.
        await chat(client, raw, "swap it for vada pav combo", view)
        reset = await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})
        assert reset.status_code == 200, reset.text
        for answer in ("replace with D2717", "D2717"):
            response = await chat(client, raw, answer, view)
            no_add_cards(response)
            read_only(response)
            unchanged(current, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_exact_line_ambiguity_then_scoped_swap(client, monkeypatch, fake_provider, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, did="D2707", cap=800)
        await chat(client, raw, "add D2712", view)
        before = snapshot(uid, view)
        ask = await chat(client, raw, "swap it for pani puri special", view)
        assert ask["kind"] == "clarify", ask
        no_add_cards(ask)
        read_only(ask)
        unchanged(before, snapshot(uid, view))
        assert snapshot(uid, view)["chat"]["pending"]["stage"] == "line"
        response = await chat(client, raw, "D2707", view)
        assert response["kind"] == "preview", response
        assert snapshot(uid, view)["items"] == [("D2712", 1), ("D2721", 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [
    "don't swap it for regular pani puri",
    "if I ask swap it for regular pani puri",
    "swap it for regular pani puri and add D2712",
    "swap it for 3 regular pani puri",
    "swap it for regular pani puri from nonexistent restaurant",
    "swap it for D0001",
    "swap D0001 for regular pani puri",
    "swap it for Pani Puri Combo",  # 2 × ₹138 > hard cap ₹249
])
async def test_no_unintended_mutation_or_add_cards(client, monkeypatch, fake_provider, prompt):  # noqa: F811
    mode(monkeypatch, "full")
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view)
        before = snapshot(uid, view)
        answer = await chat(client, raw, prompt, view)
        read_only(answer)
        no_add_cards(answer)
        unchanged(before, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_exact_venue_and_variant_can_be_specified_for_both_sides(client, monkeypatch, fake_provider, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view)
        reply = await chat(client, raw, "swap Pani Puri Special from Urban Junction 109 for regular pani puri at Urban Junction 109", view)
        assert reply["kind"] == "preview", reply
        assert snapshot(uid, view)["items"] == [("D2707", 2)]


@pytest.mark.asyncio
async def test_group_replacement_preserves_owner_and_shared_allergy_scope(client, monkeypatch, fake_provider):  # noqa: F811
    from tests.test_api_mcp import web_user
    mode(monkeypatch, "full")
    host, uid = raw_actor()
    guest, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=1500)
    async with a.app.router.lifespan_context(a.app):
        group = (await client.post("/api/groups", headers=bearer(host), json={})).raise_for_status().json()
        cid = group["cart_id"]
        (await client.post("/api/groups/join", headers=bearer(guest), json={"invite": group["invite"]})).raise_for_status()
        added = await client.post("/api/cart/items", headers=bearer(host), json={"cart_id": cid, "dish_id": "D2721", "quantity": 2, "shared": True})
        assert added.status_code == 200 and added.json()["ok"], added.text
        hv, gv = uuid4().hex, uuid4().hex
        before = snapshot(uid, hv, cid)
        # Guest cannot swap host-owned shared line; host cannot substitute a
        # peanut dish into a shared line consumed by the guest.
        for raw, view, prompt in [(guest, gv, "swap D2721 for D2707"), (host, hv, "swap D2721 for D2717")]:
            status, reply = await say(client, raw, prompt, view, cid=cid)
            assert status == 200, reply
            read_only(reply)
            no_add_cards(reply)
            unchanged(before, snapshot(uid, hv, cid))
        status, reply = await say(client, host, "swap D2721 for regular pani puri", hv, cid=cid)
        assert status == 200 and reply["kind"] == "preview", reply
        assert snapshot(uid, hv, cid)["items"] == [("D2707", 2)]
        basket = (await client.get("/api/cart", headers=bearer(host), params={"cart_id": cid})).json()
        assert basket["items"][0]["shared"] is True and basket["items"][0]["mine"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("answer", ["I want D2717", "get me D2717", "order D2717", "yeah D2717", "the D2717"])
async def test_contextual_replacement_answers_never_become_add(client, monkeypatch, fake_provider, flag, answer):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=900)
        first = await chat(client, raw, "swap it for vada pav combo", view)
        assert first["kind"] == "clarify", first
        before = snapshot(uid, view)
        ambiguous = await chat(client, raw, "I want Vada Pav Combo", view)
        assert ambiguous["kind"] == "clarify", ambiguous
        read_only(ambiguous)
        no_add_cards(ambiguous)
        unchanged(before, snapshot(uid, view))
        chosen = await chat(client, raw, answer, view)
        assert chosen["kind"] == "preview", chosen
        assert snapshot(uid, view)["items"] == [("D2717", 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("prompt", ["remove it", "make it 3", "double it", "decrease the quantity by one"])
async def test_targetless_cart_change_during_replacement_stays_read_only(client, monkeypatch, fake_provider, flag, prompt):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=900)
        first = await chat(client, raw, "swap it for vada pav combo", view)
        assert first["kind"] == "clarify", first
        before = snapshot(uid, view)
        reply = await chat(client, raw, prompt, view)
        read_only(reply)
        no_add_cards(reply)
        unchanged(before, snapshot(uid, view))
        assert snapshot(uid, view)["chat"]["pending"]["kind"] == "swap_replacement"


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("retire", ["expiry", "reset", "revision"])
async def test_stale_contextual_replacement_cannot_become_add(client, monkeypatch, fake_provider, flag, retire):  # noqa: F811
    from genie import chat_replay as replay
    from genie import db as d
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=900)
        first = await chat(client, raw, "swap it for vada pav combo", view)
        assert first["kind"] == "clarify", first
        if retire == "expiry":
            with d.transaction() as db:
                row = db.get(d.Chat, replay.scope_key(uid, uid, view))
                pending = {**row.state["pending"], "expires_at": d.now() - 1}
                row.state = {**row.state, "pending": pending}
        elif retire == "reset":
            reset = await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})
            assert reset.status_code == 200, reset.text
        else:
            assert (await chat(client, raw, "add 1 D2721", other))["kind"] == "preview"
            refused = await chat(client, raw, "replace with D2717", view)
            read_only(refused)
            no_add_cards(refused)
        before = snapshot(uid, view)
        for answer in ("get me D2717", "order D2717", "I want Vada Pav Combo", "D2717"):
            reply = await chat(client, raw, answer, view)
            assert reply["kind"] == "clarify", reply
            read_only(reply)
            no_add_cards(reply)
            unchanged(before, snapshot(uid, view))
        # The denial is not an ownership grant and does not prohibit an
        # explicitly requested new Add using the existing commerce route.
        new = await chat(client, raw, "add 1 D2717", view)
        assert new["kind"] == "preview", new
        assert snapshot(uid, view)["items"] == [("D2717", 1), ("D2721", 3 if retire == "revision" else 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("stale", [False, True])
async def test_retired_swap_code_only_exempt_for_fresh_current_card(client, monkeypatch, fake_provider, flag, stale):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=900)
        pending = await chat(client, raw, "swap it for vada pav combo", view)
        assert pending["kind"] == "clarify", pending
        await chat(client, raw, "no", view)
        shown = await chat(client, raw, "show Vada Pav Combo from Urban Junction 109", view)
        assert shown["kind"] == "options", shown
        did = next(row["id"] for row in shown["options"] if row["id"] in {"D2713", "D2717"})
        if stale:
            assert (await chat(client, raw, "add 1 D2721", other))["kind"] == "preview"
        before = snapshot(uid, view)
        response = await chat(client, raw, did, view)
        if stale:
            assert response["kind"] == "clarify", response
            read_only(response)
            no_add_cards(response)
            unchanged(before, snapshot(uid, view))
        else:
            assert response["kind"] == "preview", response
            assert snapshot(uid, view)["items"] == [(did, 1), ("D2721", 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_replacement_candidate_context_is_denied_across_same_cart_views_not_accounts(client, monkeypatch, fake_provider, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    outsider, outsider_uid = raw_actor()
    view, other, outsider_view = uuid4().hex, uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=900)
        pending = await chat(client, raw, "swap it for vada pav combo", view)
        assert pending["kind"] == "clarify", pending
        before = snapshot(uid, view)
        for answer in ("D2717", "get me D2717", "order D2717", "I want Vada Pav Combo", "replace with D2717"):
            reply = await chat(client, raw, answer, other)
            assert reply["kind"] == "clarify", reply
            no_add_cards(reply)
            read_only(reply)
            unchanged(before, snapshot(uid, view))
        assert snapshot(uid, view)["chat"]["pending"]["kind"] == "swap_replacement"
        # Denial never supplies another account's history or removes its
        # existing deliberate bare-code route.
        fresh = await chat(client, outsider, "D2717", outsider_view)
        assert fresh["kind"] == "preview", fresh
        assert snapshot(outsider_uid, outsider_view)["items"] == [("D2717", 1)]
        # An explicitly requested Add in this account is not a contextual
        # answer and must not inherit a replacement quantity.
        explicit = await chat(client, raw, "add 1 D2717", other)
        assert explicit["kind"] == "preview", explicit
        assert snapshot(uid, view)["items"] == [("D2717", 1), ("D2721", 2)]
