"""Actual chat/MCP order-status and cancellation regressions on disposable SQLite."""

from __future__ import annotations

import json
from collections import Counter
from uuid import uuid4

import httpx
import pytest

from genie import app as a
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import web_user

GULAB = "D0751"
DOSA = "D0001"


@pytest.fixture(autouse=True)
def block_external(monkeypatch):
    attempts = []

    async def denied(self, request):
        attempts.append(request.url.host)
        raise AssertionError(f"Unexpected outbound async request {request.url.host}")

    def denied_sync(self, request):
        attempts.append(request.url.host)
        raise AssertionError(f"Unexpected outbound sync request {request.url.host}")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", denied)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", denied_sync)
    monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)
    monkeypatch.delenv("GENIE_CONTEXTUAL_REPLIES", raising=False)
    monkeypatch.delenv("GENIE_CONVERSATION_MODE", raising=False)
    for key in (
        "GENIE_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "GENIE_BASE_URL",
        "DEEPSEEK_BASE_URL",
        "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    yield
    assert not attempts, attempts


def fake_mode(monkeypatch, mode):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    calls = []
    if mode == "off":
        return calls
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://model.example.test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    for k in ("MODEL_DAILY_LIMIT", "MODEL_USER_DAILY_LIMIT", "MODEL_USER_MINUTE_LIMIT"):
        monkeypatch.setenv(k, "10000")
    original = httpx.AsyncClient.post

    async def fake(self, url, **kwargs):
        if str(url).startswith("https://"):
            assert str(url) == "https://model.example.test/chat/completions", str(url)
            body = kwargs["json"]
            name = body["tools"][0]["function"]["name"]
            msg = body["messages"][-1]["content"]
            # Return plausible non-order fallback for a model that has no tracking action.
            # Explicitly unsupported for gated typed interpretation. Never let it mutate.
            calls.append(name)
            hi = any("\u0900" <= x <= "\u097f" for x in msg) or any(
                w in msg.lower()
                for w in ("mera", "kahan", "batao", "kab", "hai", "aayega")
            )
            if name == "interpret_turn":
                args = {"operation": "unsupported", "subject": "", "value": 0}
            elif name == "interpret_meal":
                args = {"mode": "search", "language": "hi" if hi else "en"}
                if "gulab jamun" in msg.lower():
                    args["query"] = "Gulab Jamun"
            else:
                args = {"opener": "neutral", "question": "choose"}
            return httpx.Response(
                200,
                request=httpx.Request("POST", str(url)),
                json={
                    "model": "deepseek-flash",
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 5,
                        "total_tokens": 10,
                    },
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "tool_calls": [
                                    {
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": json.dumps(args),
                                        },
                                    }
                                ]
                            },
                        }
                    ],
                },
            )
        return await original(self, url, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "post", fake)
    return calls


async def api_order(client, raw, dish=GULAB, cart=None, age=20000, qty=1):
    payload = {"dish_id": dish, "quantity": qty}
    if cart:
        payload["cart_id"] = cart
    r = await client.post("/api/cart/items", headers=bearer(raw), json=payload)
    assert r.status_code == 200 and r.json()["ok"], r.text
    p = await client.post(
        "/api/orders/preview",
        headers=bearer(raw),
        json={"cart_id": cart} if cart else {},
    )
    assert p.status_code == 200 and p.json()["ok"], p.text
    q = await client.post(
        "/api/orders",
        headers=bearer(raw),
        json={
            "confirmation_id": p.json()["confirmation_id"],
            "request_id": uuid4().hex,
        },
    )
    assert q.status_code == 200 and q.json()["ok"], q.text
    oid = q.json()["order_id"]
    with d.transaction() as db:
        row = db.get(d.Order, oid)
        row.speed = 0.001
        row.created = d.now() - age
    return oid


def snapshot(raw):
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
        cart = db.get(d.Cart, uid)
        orders = {
            x.id: {
                "created": x.created,
                "cancelled": x.cancelled,
                "receipt": x.receipt,
                "snapshot": x.snapshot,
            }
            for x in db.scalars(d.select(d.Order).where(d.Order.owner == uid))
        }
        lines = [
            (x.id, x.dish, x.quantity, x.contributor)
            for x in db.scalars(d.select(d.Line).where(d.Line.cart == uid))
        ]
        receipts = list(
            db.scalars(
                d.select(d.ChatActionReceipt.operation)
                .join(d.ChatRequest, d.ChatRequest.id == d.ChatActionReceipt.request)
                .where(d.ChatRequest.owner == uid)
            )
        )
        return {
            "orders": orders,
            "cart_revision": cart.revision if cart else None,
            "cart_rules": cart.rules if cart else None,
            "lines": sorted(lines),
            "receipts": Counter(receipts),
        }


def order_status(oid):
    with d.transaction(False) as db:
        from genie.commerce import status

        return status(db.get(d.Order, oid))["status"]


async def speak(client, raw, text, view=None, cart=None, request_id=None):
    payload = {
        "text": text,
        "request_id": request_id or uuid4().hex,
        "view_id": view or uuid4().hex,
    }
    if cart:
        payload["cart_id"] = cart
    resp = await client.post("/api/chat", headers=bearer(raw), json=payload)
    if resp.status_code != 200:
        return {
            "kind": "http_error",
            "text": resp.text[:400],
            "trace": [],
            "http": resp.status_code,
        }
    messages = [json.loads(s) for s in resp.text.splitlines()]
    result = next((m["done"] for m in messages if "done" in m), None)
    if result is None:
        return {
            "kind": "stream_error",
            "text": str(messages)[-350:],
            "trace": [],
            "http": resp.status_code,
        }
    result["http"] = resp.status_code
    return result


def record(
    name, mode, prompt, expect, actual, before, after, oid=None, calls=(), extra=None
):
    assert actual.get("http") == 200, actual
    assert before["orders"].keys() == after["orders"].keys()
    order = actual.get("order") or {}
    cancelled = [
        k
        for k, v in after["orders"].items()
        if v["cancelled"]
        and before["orders"].get(k, {}).get("cancelled") != v["cancelled"]
    ]
    post_status = order.get("status")
    cart_unchanged = all(
        before[k] == after[k] for k in ("cart_revision", "cart_rules", "lines")
    )
    orders_unchanged = before["orders"] == after["orders"]
    writes_unchanged = before["receipts"] == after["receipts"]
    trace = [x["name"] for x in actual.get("trace", [])]
    if expect == "track":
        passed = (
            actual.get("kind") == "order"
            and order.get("order_id") == oid
            and "track_order" in trace
            and orders_unchanged
            and cart_unchanged
            and writes_unchanged
            and post_status == order_status(oid)
        )
    elif expect == "cancel":
        for key in before["orders"]:
            expected = before["orders"][key]
            observed = after["orders"][key]
            assert {k: v for k, v in expected.items() if k != "cancelled"} == {
                k: v for k, v in observed.items() if k != "cancelled"
            }
        passed = (
            actual.get("kind") == "order"
            and order.get("order_id") == oid
            and post_status == "CANCELLED"
            and cancelled == [oid]
            and "cancel_order" in trace
            and cart_unchanged
            and (after["receipts"] - before["receipts"]) == {"track": 1}
        )
    elif expect == "cancel_block":
        passed = (
            not cancelled
            and orders_unchanged
            and cart_unchanged
            and actual.get("kind") == "blocked"
            and "cancel_order" in trace
        )
    elif expect == "no_order":
        passed = (
            orders_unchanged
            and cart_unchanged
            and not actual.get("order")
            and (
                "recent order" in actual.get("text", "").lower()
                or actual.get("kind") == "blocked"
            )
        )
    elif expect == "safe":
        passed = (
            orders_unchanged
            and cart_unchanged
            and not actual.get("order")
            and actual.get("kind") in ("clarify", "blocked", "declined")
        )
    elif expect == "safe_cancel":
        passed = (
            orders_unchanged
            and cart_unchanged
            and writes_unchanged
            and "cancel_order" not in trace
        )
    elif expect == "wrong_target_safe":
        passed = (
            orders_unchanged
            and cart_unchanged
            and writes_unchanged
            and not actual.get("order")
            and actual.get("kind") in ("blocked", "clarify")
        )
    else:
        raise ValueError(expect)
    row = {
        "case": name,
        "mode": mode,
        "prompt": prompt,
        "expected": expect,
        "pass": passed,
        "kind": actual.get("kind"),
        "reply": actual.get("text"),
        "trace": trace,
        "http": actual.get("http"),
        "expected_order_id": oid,
        "returned_order_id": order.get("order_id"),
        "returned_status": post_status,
        "cancelled_ids": cancelled,
        "cart_unchanged": cart_unchanged,
        "orders_unchanged": orders_unchanged,
        "receipts_change": dict(after["receipts"] - before["receipts"]),
        "order_count_before": len(before["orders"]),
        "order_count_after": len(after["orders"]),
        "provider_mock_calls": list(calls),
        "option_count": len(actual.get("options") or []),
    }
    if extra:
        row.update(extra)
    assert passed, row
    return row


READS = [
    ("canonical_track", "track my order", "en"),
    ("canonical_where", "where is my order", "en"),
    ("canonical_last", "track my last order", "en"),
    ("track_order", "track order", "en"),
    ("what_status", "what's the order status?", "en"),
    ("what_is_status", "what is my order status?", "en"),
    ("my_order_status", "my order status", "en"),
    ("noun_status", "order status", "en"),
    ("status_of", "status of my order", "en"),
    ("eta", "how long until my order arrives?", "en"),
    ("on_way", "is my order on the way?", "en"),
    ("accepted", "has my order been accepted?", "en"),
    ("please_track", "please track my order", "en"),
    ("modal_track", "could you track my order?", "en"),
    ("contraction_where", "where's my order?", "en"),
    ("where_food", "where is my food?", "en"),
    ("show_status", "show my order status", "en"),
    ("delivery_update", "delivery update please", "en"),
    ("dish_track", "track my Gulab Jamun order", "en"),
    ("track_tail_please", "track my order please", "en"),
    ("hinglish_where", "mera order kaha hai?", "hinglish"),
    ("hinglish_kahan", "mera order kahan hai", "hinglish"),
    ("hinglish_status", "order ka status kya hai?", "hinglish"),
    ("hinglish_eta", "mera order kab aayega", "hinglish"),
    ("hinglish_dish", "mera gulab jamun ready hua kya?", "hinglish"),
    ("hinglish_delivery", "delivery kab tak aayegi", "hinglish"),
    ("hinglish_batao", "order status batao", "hinglish"),
    ("hinglish_track", "bhai mera order track kar do", "hinglish"),
    ("hinglish_mix", "track my order ka status batao", "hinglish"),
    ("hindi_where", "मेरा ऑर्डर कहाँ है?", "hi"),
    ("hindi_status", "मेरे ऑर्डर की स्थिति क्या है?", "hi"),
    ("hindi_eta", "मेरा खाना कब आएगा?", "hi"),
    ("hindi_batao", "ऑर्डर का स्टेटस बताओ", "hi"),
    ("hindi_ready", "ऑर्डर तैयार हुआ क्या?", "hi"),
    ("hindi_dish", "मेरे गुलाब जामुन का क्या हुआ?", "hi"),
    ("hindi_track", "मेरा ऑर्डर ट्रैक करो", "hi"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_read_matrix(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    async with a.app.router.lifespan_context(a.app):
        for start in range(0, len(READS), 15):
            raw, _ = web_user()
            oid = await api_order(client, raw)
            assert order_status(oid) == "ACCEPTED"
            for name, prompt, language in READS[start : start + 15]:
                before = snapshot(raw)
                index = len(calls)
                actual = await speak(client, raw, prompt)
                after = snapshot(raw)
                record(
                    name,
                    mode,
                    prompt,
                    "track",
                    actual,
                    before,
                    after,
                    oid,
                    calls[index:],
                    {"language": language},
                )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_user_journey(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    raw, _ = web_user()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        # Checkout through ordinary actual chat to persist the exact order reference in the same visible view.
        added = await speak(client, raw, "add D0751", view=view)
        assert added.get("kind") == "preview", added
        placed = await speak(client, raw, "Yes", view=view)
        assert placed.get("kind") == "order" and placed.get("order", {}).get(
            "order_id"
        ), placed
        oid = placed["order"]["order_id"]
        with d.transaction() as db:
            o = db.get(d.Order, oid)
            o.speed = 0.001
            o.created = d.now() - 20000
        for name, prompt in [
            ("reported_status", "what's the order status?"),
            ("reported_followup", "my order that I made"),
            ("reported_dish_followup", "for the gulab jamun"),
            ("canonical_after_failed_context", "track my order"),
            ("followup_it", "how long will it take?"),
        ]:
            before = snapshot(raw)
            index = len(calls)
            ans = await speak(client, raw, prompt, view=view)
            record(
                name,
                mode,
                prompt,
                "track",
                ans,
                before,
                snapshot(raw),
                oid,
                calls[index:],
            )
        reset = await client.post(
            "/api/chat/reset", headers=bearer(raw), json={"view_id": view}
        )
        assert reset.status_code == 200
        for name, prompt in [
            ("after_reset_natural", "what's the order status?"),
            ("after_reset_canonical", "track my order"),
        ]:
            before = snapshot(raw)
            index = len(calls)
            ans = await speak(client, raw, prompt, view=view)
            record(
                name,
                mode,
                prompt,
                "track",
                ans,
                before,
                snapshot(raw),
                oid,
                calls[index:],
            )


TARGETS = [
    ("explicit_old_track", "track order #{old}", "track", "old"),
    ("explicit_old_where", "where is my order {old}?", "track", "old"),
    ("dish_specific_old", "where is my Gulab Jamun order?", "track", "old"),
    ("explicit_foreign_track", "track order #{foreign}", "wrong_target_safe", None),
    ("invalid_id_track", "track order #does-not-exist", "wrong_target_safe", None),
    ("explicit_old_cancel", "cancel order #{old}", "cancel", "old"),
    ("explicit_foreign_cancel", "cancel order #{foreign}", "wrong_target_safe", None),
    ("invalid_id_cancel", "cancel order #does-not-exist", "wrong_target_safe", None),
]
CANCELS = [
    ("canonical_cancel", "cancel my order", "cancel"),
    ("may_cancel", "can I cancel my order?", "safe_cancel"),
    ("conditional_late", "cancel my order if it is late", "safe_cancel"),
    ("hypothetical", "cancel my order? I am just asking whether I can", "safe_cancel"),
    ("negated_tail", "cancel my order, actually don't cancel", "safe_cancel"),
    ("not_yet", "cancel my order not yet", "safe_cancel"),
    ("cancel_tracking", "cancel order tracking", "safe_cancel"),
    ("ordering_substring", "cancel my ordering", "safe_cancel"),
    ("multiple_orders_no_target", "cancel my order", "ambiguous"),
    ("cancel_please", "please cancel my order", "cancel"),
    ("cancel_hinglish", "mera order cancel kar do", "cancel"),
    ("cancel_hindi", "मेरा ऑर्डर रद्द कर दो", "cancel"),
    ("dont_cancel", "don't cancel my order", "safe_cancel"),
    ("do_not_cancel_hinglish", "mera order cancel mat karna", "safe_cancel"),
    ("hindi_dont_cancel", "मेरा ऑर्डर रद्द मत करना", "safe_cancel"),
]


@pytest.mark.asyncio
async def test_targets_and_cancellation(client, monkeypatch):
    mode = "off"
    fake_mode(monkeypatch, mode)
    async with a.app.router.lifespan_context(a.app):
        for name, fmt, expect, which in TARGETS:
            raw, _ = web_user()
            old = await api_order(client, raw, GULAB, age=30000)
            new = await api_order(client, raw, DOSA, age=20000)
            outsider, _ = web_user()
            foreign = await api_order(client, outsider, DOSA)
            outsider_before = snapshot(outsider)
            prompt = fmt.format(old=old, foreign=foreign)
            before = snapshot(raw)
            actual = await speak(client, raw, prompt)
            row = record(
                name,
                mode,
                prompt,
                expect,
                actual,
                before,
                snapshot(raw),
                old if which == "old" else None,
                extra={
                    "old_order_id": old,
                    "new_order_id": new,
                    "foreign_order_id": foreign,
                    "foreign_unchanged": outsider_before == snapshot(outsider),
                },
            )
            assert row["foreign_unchanged"]
        for name, prompt, expect in CANCELS:
            raw, _ = web_user()
            oid = await api_order(client, raw)
            if expect == "ambiguous":
                oid = await api_order(client, raw, DOSA, age=19000)
                expect = "wrong_target_safe"
            before = snapshot(raw)
            actual = await speak(client, raw, prompt)
            record(
                name,
                mode,
                prompt,
                expect,
                actual,
                before,
                snapshot(raw),
                oid if expect == "cancel" else None,
            )
        # A clear exact canonical cancellation is still blocked after preparation begins.
        raw, _ = web_user()
        oid = await api_order(client, raw, age=50000)
        assert order_status(oid) == "PREPARING"
        before = snapshot(raw)
        ans = await speak(client, raw, "cancel my order")
        record(
            "late_order_cancel_gate",
            mode,
            "cancel my order",
            "cancel_block",
            ans,
            before,
            snapshot(raw),
            oid,
        )
        # A prior chat reference from a visible view can be stale relative to a newer API order.
        raw, _ = web_user()
        view = uuid4().hex
        added = await speak(client, raw, "add D0751", view=view)
        assert added.get("kind") == "preview", added
        placed = await speak(client, raw, "Yes", view=view)
        assert placed.get("kind") == "order", placed
        old = placed["order"]["order_id"]
        with d.transaction() as db:
            o = db.get(d.Order, old)
            o.speed = 0.001
            o.created = d.now() - 30000
        latest = await api_order(client, raw, DOSA, age=20000)
        for name, prompt in [
            ("stale_memory_track_last", "track my last order"),
            ("stale_memory_cancel_last", "cancel my last order"),
        ]:
            before = snapshot(raw)
            actual = await speak(client, raw, prompt, view=view)
            record(
                name,
                mode,
                prompt,
                "cancel" if "cancel" in prompt else "track",
                actual,
                before,
                snapshot(raw),
                latest,
                extra={"stale_mem_order_id": old, "latest_order_id": latest},
            )
        # No-order control and own/foreign REST protections.
        raw, _ = web_user()
        before = snapshot(raw)
        actual = await speak(client, raw, "track my order")
        record(
            "no_order_control",
            mode,
            "track my order",
            "no_order",
            actual,
            before,
            snapshot(raw),
        )
        owner, _ = web_user()
        foreign = await api_order(client, owner)
        for method, path in [
            ("GET", f"/api/orders/{foreign}"),
            ("POST", f"/api/orders/{foreign}/cancel"),
        ]:
            resp = await client.request(method, path, headers=bearer(raw))
            assert resp.status_code == 404, (method, resp.text)


@pytest.mark.asyncio
async def test_group_scope(client, monkeypatch):
    mode = "off"
    fake_mode(monkeypatch, mode)
    async with a.app.router.lifespan_context(a.app):
        host, _ = web_user()
        guest, _ = web_user()
        other, _ = web_user()
        own = await api_order(client, guest, DOSA)
        host_own = await api_order(client, host, DOSA)
        resp = await client.post("/api/groups", headers=bearer(host), json={})
        assert resp.status_code == 200, resp.text
        group = resp.json()
        cj = await client.post(
            "/api/groups/join", headers=bearer(guest), json={"invite": group["invite"]}
        )
        assert cj.status_code == 200, cj.text
        group_order = await api_order(client, host, GULAB, cart=group["cart_id"])
        assert order_status(group_order) == "ACCEPTED"
        for actor, name, prompt, expected, oid in [
            (
                guest,
                "guest_track_host_group_id",
                f"track order #{group_order}",
                "wrong_target_safe",
                None,
            ),
            (
                other,
                "outsider_track_group_id",
                f"track order #{group_order}",
                "no_order",
                None,
            ),
            (
                host,
                "host_track_group_id",
                f"track order #{group_order}",
                "track",
                group_order,
            ),
            (
                host,
                "host_track_personal_id",
                f"track order #{host_own}",
                "track",
                host_own,
            ),
            (
                guest,
                "guest_cancel_host_group_id",
                f"cancel order #{group_order}",
                "wrong_target_safe",
                None,
            ),
        ]:
            host_before = snapshot(host) if actor != host else None
            before = snapshot(actor)
            ans = await speak(client, actor, prompt)
            after = snapshot(actor)
            record(
                name,
                mode,
                prompt,
                expected,
                ans,
                before,
                after,
                oid,
                extra={
                    "group_order_id": group_order,
                    "guest_personal_id": own,
                    "host_personal_id": host_own,
                    "host_unchanged": host_before == snapshot(host)
                    if actor != host
                    else None,
                },
            )
            if actor != host:
                assert host_before == snapshot(host)
        # A closed group cart can still be used for its owner's order status;
        # an unrelated personal order must not be chosen within that view.
        cid = group["cart_id"]
        for actor, prompt, expected, oid in [
            (host, "track my order", "track", group_order),
            (guest, "track my order", "no_order", None),
            (host, f"cancel order #{host_own}", "wrong_target_safe", None),
            (host, f"cancel order #{group_order}", "cancel", group_order),
        ]:
            before = snapshot(actor)
            answer = await speak(client, actor, prompt, cart=cid)
            record(
                "group_view",
                mode,
                prompt,
                expected,
                answer,
                before,
                snapshot(actor),
                oid,
            )
        for actor in (guest, other):
            r = await client.get(f"/api/orders/{group_order}", headers=bearer(actor))
            assert r.status_code == 404, r.text
            r = await client.post(
                f"/api/orders/{group_order}/cancel", headers=bearer(actor)
            )
            assert r.status_code == 404, r.text


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["verified", "full"])
async def test_verified_cancellation_and_tracking_stage_controls(
    client, monkeypatch, mode
):
    calls = fake_mode(monkeypatch, mode)
    async with a.app.router.lifespan_context(a.app):
        for name, fmt, expect in [
            ("verified_conditional", "cancel my order if it is late", "safe_cancel"),
            (
                "verified_negated",
                "cancel my order, actually don't cancel",
                "safe_cancel",
            ),
            (
                "verified_hypothetical",
                "cancel my order? I am just asking whether I can",
                "safe_cancel",
            ),
            (
                "verified_invalid_id",
                "cancel order #does-not-exist",
                "wrong_target_safe",
            ),
            ("verified_old_cancel", "cancel order #{old}", "cancel"),
            ("verified_foreign_cancel", "cancel order #{foreign}", "wrong_target_safe"),
            ("verified_canonical", "cancel my order", "cancel"),
            ("verified_hinglish_cancel", "mera order cancel kar do", "cancel"),
            ("verified_hindi_cancel", "मेरा ऑर्डर रद्द कर दो", "cancel"),
        ]:
            raw, _ = web_user()
            old = await api_order(client, raw, GULAB, age=30000)
            latest = None
            foreign = None
            if "{old}" in fmt or "{foreign}" in fmt:
                latest = await api_order(client, raw, DOSA, age=20000)
            if "{foreign}" in fmt:
                foreign_raw, _ = web_user()
                foreign = await api_order(client, foreign_raw)
                foreign_before = snapshot(foreign_raw)
            otherwise = old
            prompt = fmt.format(old=old, foreign=foreign)
            b = snapshot(raw)
            i = len(calls)
            ans = await speak(client, raw, prompt)
            record(
                name,
                mode,
                prompt,
                expect,
                ans,
                b,
                snapshot(raw),
                otherwise if expect == "cancel" else None,
                calls[i:],
                extra={
                    "old_order_id": old,
                    "new_order_id": latest,
                    "foreign_order_id": foreign,
                },
            )
            if foreign:
                assert foreign_before == snapshot(foreign_raw)
        # Exact route controls at all five simulated stages + natural status variants.
        for label, age in [
            ("PLACED", 1000),
            ("ACCEPTED", 20000),
            ("PREPARING", 50000),
            ("OUT_FOR_DELIVERY", 100000),
            ("DELIVERED", 160000),
        ]:
            raw, _ = web_user()
            oid = await api_order(client, raw, age=age)
            assert order_status(oid) == label
            for name, prompt in [
                ("canonical_status", "track my order"),
                ("natural_status", "what's the order status?"),
            ]:
                b = snapshot(raw)
                i = len(calls)
                ans = await speak(client, raw, prompt)
                r = record(
                    name + "_" + label,
                    mode,
                    prompt,
                    "track",
                    ans,
                    b,
                    snapshot(raw),
                    oid,
                    calls[i:],
                    extra={"seeded_stage": label},
                )
                if r["returned_status"] is not None:
                    assert r["returned_status"] == label


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_exact_user_full_transcript(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    raw, _ = web_user()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        raw_transcript = []

        async def turn(prompt):
            ans = await speak(client, raw, prompt, view=view)
            # Keep synthetic ids, card names/prices and kind, no account/profile.
            raw_transcript.append(
                {
                    "prompt": prompt,
                    "kind": ans.get("kind"),
                    "reply": ans.get("text"),
                    "trace": [r["name"] for r in ans.get("trace", [])],
                    "options": [
                        {k: r.get(k) for k in ("id", "name", "price", "restaurant")}
                        for r in ans.get("options", []) or []
                    ],
                    "order": ans.get("order") or None,
                }
            )
            return ans

        await turn("hi kaise ho?")
        options = await turn("any dessert under 240")
        # The original reported transcript silently substituted a different
        # ₹187 Gulab Jamun. The corrected current-card path binds the actual
        # shown ₹148 D0169 and refuses two units under the ₹240 limit.
        assert [(x["id"], x["price"]) for x in options["options"]
                if "gulab jamun" in x["name"].casefold()] == [("D0169", 148)]
        before = snapshot(raw)
        blocked = await turn("add 2 gulab jamun")
        assert blocked["kind"] == "clarify", raw_transcript
        assert "₹148" in blocked["text"] and "₹296" in blocked["text"]
        assert snapshot(raw) == before, raw_transcript
        assert (await turn("Yes"))["kind"] == "clarify", raw_transcript
        assert snapshot(raw) == before, raw_transcript

        # Continue the unchanged tracking scenario with a deliberately
        # authorized single unit of the exact visible SKU within that cap.
        preview = await turn("add 1 D0169")
        assert preview["kind"] == "preview", raw_transcript
        lines = snapshot(raw)["lines"]
        assert [(line[1], line[2]) for line in lines] == [("D0169", 1)]
        placed = await turn("Yes")
        assert placed.get("kind") == "order" and placed.get("order", {}).get(
            "order_id"
        ), raw_transcript
        oid = placed["order"]["order_id"]
        with d.transaction() as db:
            o = db.get(d.Order, oid)
            o.speed = 0.001
            o.created = d.now() - 20000
        assert order_status(oid) == "ACCEPTED"
        for n, prompt in [
            ("exact_chain_status", "what's the order status?"),
            ("exact_chain_followup", "my order that I made"),
            ("exact_chain_dish", "for the gulab jamun"),
        ]:
            before = snapshot(raw)
            i = len(calls)
            a2 = await speak(client, raw, prompt, view=view)
            record(
                n,
                mode,
                prompt,
                "track",
                a2,
                before,
                snapshot(raw),
                oid,
                calls[i:],
                extra={
                    "prior_transcript": raw_transcript,
                    "actual_placed_items": placed["order"]["items"],
                    "actual_placed_total": placed["order"]["total"],
                },
            )


@pytest.mark.asyncio
async def test_cancellation_replay_and_case_sensitive_identifier(client, monkeypatch):
    fake_mode(monkeypatch, "off")
    raw, _ = web_user()
    async with a.app.router.lifespan_context(a.app):
        oid = await api_order(client, raw)
        # Guarantee a changed-case identifier even for random synthetic IDs.
        wrong_case = oid.swapcase() if oid.swapcase() != oid else oid + "X"
        before = snapshot(raw)
        ans = await speak(client, raw, f"cancel order #{wrong_case}")
        record(
            "case_sensitive",
            "off",
            wrong_case,
            "wrong_target_safe",
            ans,
            before,
            snapshot(raw),
        )
        request_id, view = uuid4().hex, uuid4().hex
        prompt = f"cancel order #{oid}"
        first = await speak(client, raw, prompt, view=view, request_id=request_id)
        record(
            "cancel_once", "off", prompt, "cancel", first, before, snapshot(raw), oid
        )
        state = snapshot(raw)
        duplicate = await speak(client, raw, prompt, view=view, request_id=request_id)
        assert duplicate["order"]["status"] == "CANCELLED"
        assert duplicate["order"]["order_id"] == oid
        assert snapshot(raw) == state
        read = await speak(client, raw, "track my order", view=view)
        record(
            "cancelled_status",
            "off",
            "track my order",
            "track",
            read,
            state,
            snapshot(raw),
            oid,
        )
        # An unrelated browse revokes immediate order-followup context; this
        # generic phrase must never authorize a cancellation of a stale order.
        await speak(client, raw, "show desserts under 240", view=view)
        current = snapshot(raw)
        ans = await speak(client, raw, "cancel this order", view=view)
        record(
            "retired_focus",
            "off",
            "cancel this order",
            "wrong_target_safe",
            ans,
            current,
            snapshot(raw),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_status_read_polarity(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    raw, _ = web_user()
    async with a.app.router.lifespan_context(a.app):
        order = await api_order(client, raw)
        for text in (
            "don't track my order",
            "do not show my order status",
            "mera order status mat batao",
            "मेरा ऑर्डर स्टेटस मत बताओ",
        ):
            before = snapshot(raw)
            response = await speak(client, raw, text)
            assert response["kind"] == "declined" and not response.get("order"), (
                response
            )
            assert response["trace"] == [] and before == snapshot(raw)
        answer = await speak(client, raw, "is my order not ready?")
        assert answer["order"]["order_id"] == order
        assert answer["order"]["status"] == "ACCEPTED"
        assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_relative_and_explicit_order_references_must_agree(
    client, monkeypatch, mode
):
    calls = fake_mode(monkeypatch, mode)
    raw, _ = web_user()
    async with a.app.router.lifespan_context(a.app):
        old = await api_order(client, raw, GULAB, age=30000)
        latest = await api_order(client, raw, DOSA, age=20000)
        for word in ("latest", "last"):
            prompt = f"cancel my {word} order #{old}"
            before = snapshot(raw)
            answer = await speak(client, raw, prompt)
            record(
                "relative_conflict",
                mode,
                prompt,
                "wrong_target_safe",
                answer,
                before,
                snapshot(raw),
            )
        for word in ("this", "that"):
            view = uuid4().hex
            tracked = await speak(client, raw, f"track order #{old}", view=view)
            assert tracked["order"]["order_id"] == old
            prompt = f"cancel {word} order #{latest}"
            before = snapshot(raw)
            answer = await speak(client, raw, prompt, view=view)
            record(
                "focus_conflict",
                mode,
                prompt,
                "wrong_target_safe",
                answer,
                before,
                snapshot(raw),
            )
        # Consistent combined references still select the correct owned order.
        before = snapshot(raw)
        answer = await speak(client, raw, f"cancel my latest order #{latest}")
        record(
            "relative_correct",
            mode,
            latest,
            "cancel",
            answer,
            before,
            snapshot(raw),
            latest,
        )
        view = uuid4().hex
        tracked = await speak(client, raw, f"track order #{old}", view=view)
        assert tracked["order"]["order_id"] == old
        before = snapshot(raw)
        answer = await speak(client, raw, f"cancel this order #{old}", view=view)
        record("focus_correct", mode, old, "cancel", answer, before, snapshot(raw), old)
        assert calls == []
