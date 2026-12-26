"""P5 default-OFF pure shadow observer integration and identity tests."""

from __future__ import annotations

import ast
import asyncio
import copy
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import pytest

from genie import app as a
from genie import db as d
from genie import turn_integration as integ
from genie.turn_context import build_turn_context
from genie.turn_interpreter import MockAdapter
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_visible_chat_scope import snapshot
from tests.turn_p2_fixtures import greeting
from tests.turn_p2_fixtures import proposal as p2_proposal
from tests.turn_p2_fixtures import snapshot as ctx_snapshot
from tests.turn_p3_fixtures import dish, facts

ROOT = Path(__file__).resolve().parents[1]


def valid_wire():
    return {
        "id": "chatcmpl-fixture",
        "model": "fixture",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "propose_turn",
                        "arguments": json.dumps(p2_proposal(greeting("hi")).model_dump(mode="json")),
                    },
                }],
            },
        }],
    }


def test_default_off_observer_does_no_work_and_never_calls_adapter_or_snapshot():
    calls = []

    class CountingAdapter:
        calls = 0

        def propose(self, request):
            self.calls += 1
            calls.append(request)
            return valid_wire()

    adapter = CountingAdapter()
    assert integ.observer_enabled({}) is False
    assert integ.observer_enabled({"GENIE_TURN_OBSERVER": "legacy"}) is False
    assert integ.observer_enabled({"GENIE_TURN_OBSERVER": "shadow"}) is True
    result = integ.run_shadow_safely(
        ctx_snapshot(),
        "hi",
        adapter=adapter,
        mode="legacy",
        facts=facts(),
    )
    assert result.ran is False
    assert adapter.calls == 0
    assert calls == []

    async def run():
        out = await integ.observe_shadow_nonblocking(
            ctx_snapshot(),
            "hi",
            adapter=adapter,
            mode="legacy",
            facts=facts(),
        )
        return out

    assert asyncio.run(run()) is None
    assert adapter.calls == 0


def test_shadow_observer_resolves_and_compiles_inert_plan_without_mutation_or_network(
    monkeypatch,
):
    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr("socket.socket", blocked)
    monkeypatch.setattr("socket.create_connection", blocked)
    raw_snapshot = ctx_snapshot(
        state={
            "browse_context": {
                "query": "dosa",
                "topic_status": "resolved",
                "cuisine": "",
                "restaurant": "",
                "spend": None,
                "money": None,
                "add_on": False,
                "quantity": 1,
                "spice": "any",
                "language": "en",
                "lowest_total": None,
                "minutes": None,
                "min_spice": None,
                "max_spice": None,
                "min_dish_rating": None,
                "min_restaurant_rating": None,
                "rating_pending": None,
                "exclude_cheapest": False,
                "excluded_cheapest_price": None,
                "diet": None,
                "city": None,
                "restaurant_id": None,
                "excluded_restaurant": None,
                "excluded_dish": None,
                "history_mode": None,
                "exclude_last": False,
                "venues": [],
                "provenance": {"query": "explicit"},
            }
        }
    )
    before = copy.deepcopy(raw_snapshot)
    adapter = MockAdapter(valid_wire())
    outcome = integ.run_shadow_safely(
        raw_snapshot,
        "hi",
        adapter=adapter,
        mode="shadow",
        facts=facts(original_text="hi", menu=[dish()]),
    )
    assert outcome.ran is True
    assert outcome.status == "completed"
    assert outcome.decision_kind in {"read_plan", "noop", "clarify", "reject", "would_mutate"}
    assert adapter.calls == 1
    assert raw_snapshot == before
    assert "hi" not in outcome.telemetry.model_dump_json()
    assert "chatcmpl-fixture" not in outcome.telemetry.model_dump_json()
    assert outcome.shadow_mutated is False


def test_shadow_observer_failures_timeouts_and_bad_input_never_raise_or_leak(monkeypatch):
    canary = "CANARY_RAW_SECRET_123"

    class Boom:
        calls = 0

        def propose(self, request):
            self.calls += 1
            raise RuntimeError(f"provider body {canary}")

    adapter = Boom()
    outcome = integ.run_shadow_safely(
        ctx_snapshot(),
        "hi",
        adapter=adapter,
        mode="shadow",
        facts=facts(),
    )
    assert isinstance(outcome, integ.ShadowRunResult)
    assert outcome.ran is True
    assert outcome.status == "failure"
    assert outcome.failure_code == "adapter_error"
    assert canary not in outcome.model_dump_json()

    failure = integ.run_shadow_safely(
        {"not": "a snapshot"},
        "hi",
        adapter=MockAdapter(valid_wire()),
        mode="shadow",
        facts=facts(),
    )
    assert failure.ran is True
    assert failure.status in {"failure", "error"}
    assert canary not in failure.model_dump_json()

    class Slow:
        def propose(self, request):
            time.sleep(0.25)
            return valid_wire()

    async def timed():
        return await integ.observe_shadow_nonblocking(
            ctx_snapshot(),
            "hi",
            adapter=Slow(),
            mode="shadow",
            facts=facts(),
            timeout=0.03,
        )

    start = time.monotonic()
    assert asyncio.run(timed()) is None
    assert time.monotonic() - start < 0.2

    async def broken_runner(*args, **kwargs):
        raise RuntimeError(f"runner {canary}")

    async def run_broken():
        return await integ.observe_shadow_nonblocking(
            ctx_snapshot(),
            "hi",
            adapter=MockAdapter(valid_wire()),
            mode="shadow",
            facts=facts(),
            runner=broken_runner,
        )

    assert asyncio.run(run_broken()) is None


def test_build_admitted_snapshot_is_bounded_copy_and_never_mutates_memory():
    memory = {
        "browse_context": {"query": "dosa"},
        "options": ["D0505"],
        "private_canary": "secret",
        "pending": {"version": 2, "budget_approval": "tok-secret"},
    }
    before = copy.deepcopy(memory)
    snapshot = integ.build_admitted_snapshot(
        actor="u1",
        cart="u1",
        scope_key="scope-a",
        generation=1,
        chat_revision=2,
        cart_revision=3,
        now=1000.0,
        memory=memory,
        request_key="req-1",
        payload_fingerprint="payload-1",
        memory_enabled=False,
    )
    assert memory == before
    assert snapshot["actor"] == "u1"
    assert snapshot["state"] == {"browse_context": {"query": "dosa"}}
    assert "private_canary" not in str(snapshot)
    assert "tok-secret" not in str(snapshot)
    assert snapshot["request_key"] == "req-1"
    assert snapshot["payload_fingerprint"] == "payload-1"
    assert snapshot["cart_revision"] == 3
    ctx = build_turn_context(snapshot)
    assert ctx.browse_context.query == "dosa"


@pytest.mark.asyncio
async def test_agent_integration_off_has_no_observer_work_and_shadow_preserves_response(
    client, monkeypatch,
):
    raw, _ = web_user(city="Delhi", diet="veg", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    async with a.app.router.lifespan_context(a.app):
        monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)
        calls = []

        async def spy(*args, **kwargs):
            calls.append((args, kwargs))

        monkeypatch.setattr(integ, "observe_shadow_nonblocking", spy)
        view_off = uuid4().hex
        res = await client.post(
            "/api/chat",
            headers=bearer(raw),
            json={"text": "view cart", "request_id": uuid4().hex, "view_id": view_off},
        )
        assert res.status_code == 200
        events = [json.loads(line) for line in res.text.splitlines() if line]
        done = next(event["done"] for event in events if "done" in event)
        assert done["kind"] == "cart"
        assert calls == []
        state_off = snapshot(uid, view_off)
        assert state_off["items"] == []

        # Shadow mode with an offline synthetic adapter: observer runs with pre-turn snapshot,
        # primary response/cart/orders/state-shape remain authoritative and unchanged.
        monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
        adapter = MockAdapter(valid_wire())
        monkeypatch.setattr(integ, "default_shadow_adapter", lambda: adapter)
        observed = []

        async def capture(*args, **kwargs):
            observed.append((copy.deepcopy(args), copy.deepcopy(kwargs)))

        monkeypatch.setattr(integ, "observe_shadow_nonblocking", capture)
        view_on = uuid4().hex
        res2 = await client.post(
            "/api/chat",
            headers=bearer(raw),
            json={"text": "view cart", "request_id": uuid4().hex, "view_id": view_on},
        )
        assert res2.status_code == 200
        events2 = [json.loads(line) for line in res2.text.splitlines() if line]
        done2 = next(event["done"] for event in events2 if "done" in event)
        assert done2["kind"] == "cart"
        assert observed and observed[0][0][0]["actor"] == uid
        state_on = snapshot(uid, view_on)
        assert state_on["items"] == []
        assert state_on["cart_revision"] == state_off["cart_revision"]
        assert state_on["rules"] == state_off["rules"]

        # Observer error must not alter the authoritative response or completion.
        async def boom(*args, **kwargs):
            raise RuntimeError("observer exploded")

        monkeypatch.setattr(integ, "observe_shadow_nonblocking", boom)
        view_err = uuid4().hex
        res3 = await client.post(
            "/api/chat",
            headers=bearer(raw),
            json={"text": "view cart", "request_id": uuid4().hex, "view_id": view_err},
        )
        assert res3.status_code == 200
        events3 = [json.loads(line) for line in res3.text.splitlines() if line]
        done3 = next(event["done"] for event in events3 if "done" in event)
        assert done3["kind"] == "cart"
        assert snapshot(uid, view_err)["items"] == []


def test_integration_purity_and_default_off_flag_absent_from_client_contract():
    allowed = {
        "__future__", "asyncio", "collections", "copy", "hashlib", "os",
        "queue", "threading", "time", "typing", "pydantic",
        "genie.turn_types", "genie.turn_interpreter", "genie.turn_context",
        "genie.state_resolver", "genie.turn_compiler", "genie.turn_shadow",
    }
    tree = ast.parse((ROOT / "genie" / "turn_integration.py").read_text("utf8"))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if getattr(node, "level", 0):
                module = "genie." + module
            imports.append(module)
    assert set(imports) <= allowed
    assert not ({
        "socket", "httpx", "requests", "urllib", "sqlalchemy", "langgraph",
        "subprocess", "genie.db", "genie.commerce", "genie.agent", "genie.tools",
        "genie.app", "genie.intent", "genie.browse",
    } & set(imports))
    assert os.environ.get("GENIE_TURN_OBSERVER", "legacy") != "shadow"
    for name in ("execute", "write", "persist", "mutate", "place_order"):
        assert not hasattr(integ, name)
