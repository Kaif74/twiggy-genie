import asyncio
import copy
import threading
import time
from uuid import uuid4

import pytest

from genie import app as a
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_visible_chat_scope import say, snapshot


def waited(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.fixture(autouse=True)
def reset_pool():
    from genie import turn_integration as integ

    integ.clear_outcome_join()
    integ.shutdown_observer_pool(wait=True, timeout=1.0)
    integ.clear_observer_observations()
    yield
    integ.clear_outcome_join()
    integ.shutdown_observer_pool(wait=True, timeout=1.0)
    integ.clear_observer_observations()


def _count(model):
    with d.transaction(False) as db:
        return db.scalar(d.select(d.func.count()).select_from(model))


def test_shadow_timeout_is_bounded_and_worker_is_not_leaked():
    from genie import turn_integration as integ

    gate = threading.Event()
    started = threading.Event()

    def worker(*args, **kw):
        started.set()
        gate.wait(1)

    integ.start_observer_pool(workers=1, queue_size=1, max_age=10)
    pool = integ._POOL

    async def go():
        timings = []
        for _ in range(3):
            start = time.monotonic()
            assert (
                await integ.observe_shadow_nonblocking(
                    {}, "hi", mode="shadow", runner=worker
                )
                is None
            )
            timings.append(time.monotonic() - start)
        return timings

    try:
        assert integ.enqueue_shadow({}, "first", mode="shadow", runner=worker)
        assert started.wait(1)
        timings = asyncio.run(go())
        queued = pool.snapshot_stats()
        assert queued["queue_depth"] == 1
        assert queued["dropped_full"] >= 2
        print(
            "SHADOW_ENQUEUE_MS",
            [round(t * 1000, 2) for t in timings],
            "CAPACITY",
            queued["capacity"],
            "DROPPED",
            queued["dropped_full"],
        )
        assert max(timings) < 0.02
        integ.shutdown_observer_pool(wait=False)
        gate.set()
        assert waited(lambda: pool.queue.unfinished_tasks == 0)
        alive = sum(t.is_alive() for t in pool.threads)
        print("POOL_WORKERS_AFTER_SHUTDOWN", alive)
        assert waited(lambda: all(not t.is_alive() for t in pool.threads)), (
            "full queue shutdown fails to enqueue stop sentinel and worker loops forever"
        )
    finally:
        gate.set()
        integ.shutdown_observer_pool(wait=True, timeout=1.0)


@pytest.mark.asyncio
async def test_real_graph_hook_carries_admitted_context(client, monkeypatch):
    from genie import turn_integration as integ
    from genie.turn_context import build_turn_context

    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    view = uuid4().hex
    observed = []
    original = integ.observe_shadow_nonblocking

    async def wrap(raw_context, text, **kw):
        outcome = await original(raw_context, text, **kw)
        projected = build_turn_context(raw_context)
        observed.append((copy.deepcopy(raw_context), projected, outcome))
        return outcome

    monkeypatch.setattr(integ, "observe_shadow_nonblocking", wrap)
    monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
    async with a.app.router.lifespan_context(a.app):
        status, first = await say(client, raw, "Show desserts under 250", view)
        assert status == 200 and first["kind"] == "options" and first["options"]
        before = snapshot(uid, view)
        status, second = await say(client, raw, "view cart", view)
        assert status == 200 and second["kind"] == "cart"
        assert snapshot(uid, view)["items"] == before["items"] == []
        assert _count(d.Order) == 0
    assert len(observed) == 2
    raw_context, ctx, _outcome = observed[1]
    print(
        "ACTUAL_OPTIONS",
        len(first["options"]),
        "RAW_CARDS",
        len(raw_context["visible_cards"]),
        "PROJECTED_OPTIONS",
        len(ctx.visible_options),
        "RESULT_SET",
        ctx.result_set is not None,
    )
    print("SHADOW_DETACHED_RETURN", [entry[2] for entry in observed])
    assert ctx.result_set is not None
    assert len(ctx.visible_options) == len(first["options"]), (
        "hook drops actual visible cards from admitted snapshot"
    )
    from genie.chat_replay import _shadow_variant

    for card in ctx.visible_options:
        assert card.variant == _shadow_variant(d.DISH[card.dish_id]["name"])


@pytest.mark.asyncio
async def test_real_hook_off_and_shadow_once_with_replay(client, monkeypatch):
    from genie import turn_integration as integ

    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    view = uuid4().hex
    observed = []
    calls = []
    original = integ.observe_shadow_nonblocking
    original_snapshot = integ.build_admitted_snapshot

    def build(*args, **kwargs):
        calls.append(1)
        return original_snapshot(*args, **kwargs)

    async def wrap(raw_context, text, **kw):
        result = await original(raw_context, text, **kw)
        observed.append(result)
        return result

    monkeypatch.setattr(integ, "build_admitted_snapshot", build)
    monkeypatch.setattr(integ, "observe_shadow_nonblocking", wrap)
    monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)
    async with a.app.router.lifespan_context(a.app):
        _, base = await say(client, raw, "Show desserts under 250", view)
        assert base["kind"] == "options"
        assert not calls and not observed
        did = base["options"][0]["id"]
        before = snapshot(uid, view)
        monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
        rid = uuid4().hex
        result = await say(client, raw, "add " + did, view, rid=rid)
        assert result[1]["kind"] == "preview"
        count_after = _count(d.ChatActionReceipt)
        actual = snapshot(uid, view)
        replay = await say(client, raw, "add " + did, view, rid=rid)
        assert replay == result
        assert snapshot(uid, view) == actual
        assert _count(d.ChatActionReceipt) == count_after
        assert len(calls) == len(observed) == 1
        assert actual["cart_revision"] == before["cart_revision"] + 1
        assert actual["items"] == [(did, 1)]
        assert _count(d.Order) == 0
    print(
        "OFF_ZERO_SNAPSHOT_WORK",
        True,
        "SHADOW_REPLAY_ONCE",
        len(observed),
        "SHADOW_DETACHED_RETURN",
        observed[0],
    )


@pytest.mark.asyncio
async def test_shadow_runner_cancellation_cannot_cancel_primary_checkout_preview(
    client, monkeypatch
):
    from genie import agent, chat_replay
    from genie import turn_integration as integ

    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        user = d.identify(db, raw)
    view = uuid4().hex
    rid = uuid4().hex
    monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)

    class BadAdapter:
        def propose(self, request):
            raise asyncio.CancelledError("synthetic observer only")

    failure = None
    reply = None
    async with a.app.router.lifespan_context(a.app):
        _, found = await say(client, raw, "Show desserts under 250", view)
        did = found["options"][0]["id"]
        monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
        monkeypatch.setattr(integ, "default_shadow_adapter", lambda: BadAdapter())
        try:
            reply = await agent.conversation(
                raw, user, "add " + did, rid, app=a.app, view_id=view
            )
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - capture primary interruption
            failure = type(exc).__name__
        actual = snapshot(user.id, view)
        with d.transaction(False) as db:
            rec = db.get(d.ChatRequest, chat_replay.request_key(user.id, user.id, rid))
            status = rec.status
        assert _count(d.Order) == 0
    print(
        "OBSERVER_ONLY_CANCEL",
        failure,
        "PRIMARY_REPLY_KIND",
        reply["kind"] if reply else None,
        "REQUEST_STATUS",
        status,
        "CART_ITEMS",
        actual["items"],
        "RECEIPTS",
        _count(d.ChatActionReceipt),
    )
    assert failure is None and reply and reply["kind"] == "preview", (
        "observer cancellation escapes into primary after commerce effect"
    )
    assert waited(lambda: integ.observer_stats()["cancelled"] >= 1), (
        "observer work was not exercised"
    )
    print("CANCELLED_WORKER_COUNT", integ.observer_stats()["cancelled"])


@pytest.mark.asyncio
async def test_real_hook_carries_current_personalization_epoch(client, monkeypatch):
    from genie import turn_integration as integ
    from genie.turn_context import build_turn_context

    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    view = uuid4().hex
    observed = []
    original = integ.observe_shadow_nonblocking

    async def wrap(snap, text, **kw):
        observed.append((copy.deepcopy(snap), build_turn_context(snap)))
        return await original(snap, text, **kw)

    monkeypatch.setattr(integ, "observe_shadow_nonblocking", wrap)
    monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
    async with a.app.router.lifespan_context(a.app):
        update = await client.patch(
            "/api/me",
            headers=bearer(raw),
            json={
                "preferences": {
                    "enabled": True,
                    "cuisine": "South Indian",
                    "spice": "mild",
                }
            },
        )
        assert update.status_code == 200
        with d.transaction(False) as db:
            current_epoch = db.get(d.User, uid).preferences["_history_epoch"]
        _, found = await say(client, raw, "Show desserts under 250", view)
        assert found["kind"] == "options"
        persisted = snapshot(uid, view)["chat"]
        assert persisted["browse_personalization_epoch"] == current_epoch
        assert persisted["result_set"]["personalization_epoch"] == current_epoch
        _, cart = await say(client, raw, "view cart", view)
        assert cart["kind"] == "cart"
        assert _count(d.Order) == 0
    snap, ctx = observed[-1]
    print(
        "REAL_CURRENT_EPOCH",
        current_epoch,
        "SNAPSHOT_DEFAULT",
        snap["memory_epoch"],
        "BROWSE_ISSUE",
        ctx.browse_issue,
        "RESULT_ISSUE",
        ctx.result_issue,
    )
    assert (
        snap["memory_epoch"] == current_epoch
        and ctx.browse_issue is None
        and ctx.result_issue is None
    )


@pytest.mark.asyncio
async def test_real_hook_carries_current_owned_cart_lines(client, monkeypatch):
    from genie import turn_integration as integ
    from genie.turn_context import build_turn_context

    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    observed = []
    orig = integ.observe_shadow_nonblocking

    async def wrap(snap, text, **kw):
        observed.append((copy.deepcopy(snap), build_turn_context(snap)))
        return await orig(snap, text, **kw)

    monkeypatch.setattr(integ, "observe_shadow_nonblocking", wrap)
    monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        _, found = await say(client, raw, "Show desserts under 250", view)
        did = found["options"][0]["id"]
        _, added = await say(client, raw, "add " + did, view)
        assert added["kind"] == "preview"
        _, cart = await say(client, raw, "view cart", view)
        assert cart["kind"] == "cart"
        assert snapshot(uid, view)["items"] == [(did, 1)]
        assert _count(d.Order) == 0
    snap, ctx = observed[-1]
    print(
        "ACTUAL_LINES",
        1,
        "SNAPSHOT_OWN_LINES",
        len(snap["own_lines"]),
        "PROJECTED_OWN_LINES",
        len(ctx.visible_own_lines),
    )
    assert len(ctx.visible_own_lines) == 1 and ctx.visible_own_lines[0].dish_id == did


@pytest.mark.asyncio
async def test_injected_adapter_does_not_receive_checkout_token(client, monkeypatch):
    from genie import turn_integration as integ
    from genie import turn_types as tt

    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    view = uuid4().hex
    received = []
    observed = []
    results = []
    real_run = integ.run_shadow_safely

    def capture_run(*args, **kwargs):
        result = real_run(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(integ, "run_shadow_safely", capture_run)
    original = integ.observe_shadow_nonblocking

    async def wrap(snap, text, **kw):
        result = await original(snap, text, **kw)
        observed.append(result)
        return result

    class Adapter:
        def propose(self, request):
            received.append(request.minimal_context.model_dump(mode="json"))
            return tt.ProposedTurnV1.model_validate(
                {
                    "schema_version": 1,
                    "language": "en",
                    "acts": [
                        {
                            "kind": "greeting",
                            "evidence": {"role": "action", "quote": "view cart"},
                        }
                    ],
                }
            )

    monkeypatch.setattr(integ, "observe_shadow_nonblocking", wrap)
    monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)
    async with a.app.router.lifespan_context(a.app):
        _, found = await say(client, raw, "Show desserts under 250", view)
        did = found["options"][0]["id"]
        _, added = await say(client, raw, "add " + did, view)
        assert added["kind"] == "preview"
        mem = snapshot(uid, view)["chat"]
        confirmation = mem["pending"]["confirmation_id"]
        monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
        monkeypatch.setattr(integ, "default_shadow_adapter", lambda: Adapter())
        _, cart = await say(client, raw, "view cart", view)
        assert cart["kind"] == "cart"
        assert _count(d.Order) == 0
    assert len(observed) == 1
    assert not received and not results, (
        "financial pending must not reach detached interpreter"
    )
    events = integ.observer_observations()
    assert events and events[-1].category == "C4"
    dumped = str([event.model_dump(mode="json") for event in events])
    assert confirmation not in dumped and uid not in dumped
    print(
        "CHECKOUT_TOKEN_LEAK",
        False,
        "ADAPTER_INVOCATIONS",
        len(received),
        "SHADOW_RESULT",
        events[-1].category,
    )


@pytest.mark.asyncio
async def test_actual_legacy_outcome_tracks_real_cart_mutation_and_shadow_comparison(
    client, monkeypatch
):
    from genie import turn_integration as integ
    from genie import turn_types as tt

    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    view = uuid4().hex
    outcomes = []
    results = []
    original = integ.record_legacy_outcome
    actual_run = integ.run_shadow_safely

    def spy(key, outcome):
        outcomes.append(outcome)
        return original(key, outcome)

    def capture(*args, **kw):
        result = actual_run(*args, **kw)
        results.append(result)
        return result

    class Adapter:
        def propose(self, request):
            return tt.ProposedTurnV1.model_validate(
                {
                    "schema_version": 1,
                    "language": "en",
                    "acts": [
                        {
                            "kind": "greeting",
                            "evidence": {"role": "action", "quote": "add"},
                        }
                    ],
                }
            )

    monkeypatch.setattr(integ, "record_legacy_outcome", spy)
    monkeypatch.setattr(integ, "run_shadow_safely", capture)
    monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)
    async with a.app.router.lifespan_context(a.app):
        _, found = await say(client, raw, "Show desserts under 250", view)
        before = snapshot(uid, view)
        did = found["options"][0]["id"]
        monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
        monkeypatch.setattr(integ, "default_shadow_adapter", lambda: Adapter())
        _, added = await say(client, raw, "add " + did, view)
        assert added["kind"] == "preview"
        after = snapshot(uid, view)
        assert after["cart_revision"] == before["cart_revision"] + 1
        assert after["items"] == [(did, 1)]
        assert _count(d.Order) == 0
    assert len(outcomes) == 1 and waited(lambda: len(results) == 1)
    o = outcomes[0]
    print(
        "ACTUAL_REV",
        before["cart_revision"],
        after["cart_revision"],
        "OBSERVED_REV",
        o.cart_revision_before,
        o.cart_revision_after,
        "MUTATED",
        o.mutated,
        "EVIDENCE",
        o.evidence_complete,
        "RESULT",
        results[0].status,
        results[0].failure_code,
        "COMPARISON",
        results[0].observation,
    )
    assert (
        o.mutated is True
        and o.cart_revision_after == after["cart_revision"]
        and results[0].observation is not None
    )


@pytest.mark.asyncio
async def test_group_scope_projects_only_own_lines_and_no_cross_view_authority(
    client, monkeypatch
):
    from genie import turn_integration as integ
    from genie.turn_context import build_turn_context

    host, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    guest, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    outsider, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        guest_id = d.identify(db, guest).id
        host_id = d.identify(db, host).id
    observed = []
    original = integ.observe_shadow_nonblocking

    async def wrap(snap, text, **kwargs):
        observed.append(
            (copy.deepcopy(snap), build_turn_context(snap), kwargs["facts"])
        )
        return await original(snap, text, **kwargs)

    monkeypatch.setattr(integ, "observe_shadow_nonblocking", wrap)
    monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)
    async with a.app.router.lifespan_context(a.app):
        group = (await client.post("/api/groups", headers=bearer(host), json={})).json()
        cid = group["cart_id"]
        joined = await client.post(
            "/api/groups/join", headers=bearer(guest), json={"invite": group["invite"]}
        )
        assert joined.status_code == 200
        host_view, guest_view = uuid4().hex, uuid4().hex
        _, host_cards = await say(
            client, host, "Show desserts under 700", host_view, cid=cid
        )
        did = host_cards["options"][0]["id"]
        _, host_add = await say(client, host, "add " + did, host_view, cid=cid)
        assert host_add["kind"] == "preview"
        _, guest_add = await say(client, guest, "add " + did, guest_view, cid=cid)
        assert guest_add["kind"] == "cart", guest_add["text"]
        monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
        _, viewed = await say(client, guest, "view cart", guest_view, cid=cid)
        assert viewed["kind"] == "cart"
        forbidden, _ = await say(client, outsider, "view cart", uuid4().hex, cid=cid)
        assert forbidden == 404
        assert _count(d.Order) == 0
    assert len(observed) == 1
    raw_context, context, facts = observed[0]
    assert context.actor == guest_id and context.cart == cid
    assert len(raw_context["own_lines"]) == len(context.visible_own_lines) == 1
    from genie.chat_replay import _shadow_variant

    assert all(
        line["variant"] == _shadow_variant(d.DISH[line["dish_id"]]["name"])
        for line in facts["lines"]
    )
    assert all(
        dish["variant"] == _shadow_variant(d.DISH[dish["dish_id"]]["name"])
        for dish in facts["menu"]
    )
    assert (
        len(facts["lines"]) == 2
        and facts["is_host"] is False
        and facts["is_member"] is True
    )
    visible = context.minimal_context().model_dump_json()
    assert guest_id not in visible and host_id not in visible and cid not in visible
    assert all(
        host_id not in event.model_dump_json()
        for event in integ.observer_observations()
    )


def test_retiring_pool_cannot_start_replacement_until_blocked_job_exits():
    from genie import turn_integration as integ

    release, started = threading.Event(), threading.Event()

    def blocked(*args, **kwargs):
        started.set()
        release.wait(1.0)

    integ.start_observer_pool(workers=1, queue_size=1, max_age=5)
    pool = integ._POOL
    try:
        assert integ.enqueue_shadow({}, "one", runner=blocked, mode="shadow")
        assert started.wait(1)
        integ.shutdown_observer_pool(wait=False)
        integ.start_observer_pool(workers=1, queue_size=1)
        assert integ._POOL is pool and pool._stopped
        assert not integ.enqueue_shadow({}, "two", runner=blocked, mode="shadow")
    finally:
        release.set()
        integ.shutdown_observer_pool(wait=True, timeout=1.0)
    assert all(not t.is_alive() for t in pool.threads)
    integ.start_observer_pool(workers=1, queue_size=1)
    assert integ._POOL is not pool


@pytest.mark.asyncio
async def test_actual_mock_exact_add_produces_comparison_without_extra_effect(
    client, monkeypatch
):
    from genie import turn_integration as integ
    from tests import turn_p2_fixtures as p

    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    view = uuid4().hex
    results = []
    actual_run = integ.run_shadow_safely

    def capture(*args, **kwargs):
        outcome = actual_run(*args, **kwargs)
        results.append(outcome)
        return outcome

    class Adapter:
        def propose(self, request):
            did = request.current_text.split()[-1]
            return p.proposal(
                p.add_act(p.target_explicit(did, quote=did), quote=request.current_text)
            )

    monkeypatch.setattr(integ, "run_shadow_safely", capture)
    monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)
    async with a.app.router.lifespan_context(a.app):
        _, found = await say(client, raw, "Show desserts under 250", view)
        did = found["options"][0]["id"]
        before = snapshot(uid, view)
        monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
        monkeypatch.setattr(integ, "default_shadow_adapter", lambda: Adapter())
        _, added = await say(client, raw, "add " + did, view)
        assert added["kind"] == "preview"
        after = snapshot(uid, view)
        assert after["cart_revision"] == before["cart_revision"] + 1
        assert after["items"] == [(did, 1)]
        assert _count(d.Order) == 0
    assert waited(lambda: len(results) == 1)
    assert results[0].status == "completed" and results[0].observation is not None
    assert results[0].compiled.kind == "would_mutate", results[0].compiled.reason
    assert results[0].compiled.target_dish_id == did
    print("MATCHING_ACTUAL_COMPARISON", results[0].observation.category)
    assert results[0].observation.category == "equivalent"
    assert waited(lambda: len(integ.observer_observations()) == 1)
    assert integ.observer_observations()[0].category == "equivalent"
    assert uid not in integ.observer_observations()[0].model_dump_json()


@pytest.mark.asyncio
async def test_stale_other_view_result_does_not_gain_admitted_lineage(
    client, monkeypatch
):
    from genie import turn_integration as integ
    from genie.turn_context import build_turn_context

    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    view_a, view_b = uuid4().hex, uuid4().hex
    observed = []
    original = integ.observe_shadow_nonblocking

    async def capture(snap, text, **kwargs):
        observed.append(build_turn_context(snap))
        return await original(snap, text, **kwargs)

    monkeypatch.setattr(integ, "observe_shadow_nonblocking", capture)
    monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)
    async with a.app.router.lifespan_context(a.app):
        _, first = await say(client, raw, "Show desserts under 700", view_a)
        did = first["options"][0]["id"]
        _, added = await say(client, raw, "add " + did, view_b)
        assert added["kind"] == "preview"
        monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
        _, viewed = await say(client, raw, "view cart", view_a)
        assert viewed["kind"] == "cart"
        assert _count(d.Order) == 0
    assert len(observed) == 1 and not observed[0].visible_options
    assert observed[0].result_set is None
    assert len(observed[0].visible_own_lines) == 1


@pytest.mark.asyncio
async def test_default_off_never_calls_observation_sql_capture(client, monkeypatch):
    from genie import chat_replay

    def unexpected(*args, **kwargs):
        pytest.fail("Default OFF attempted new observation DB work.")

    monkeypatch.setattr(chat_replay, "_shadow_admission", unexpected)
    monkeypatch.setattr(chat_replay, "_shadow_completion", unexpected)
    monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    async with a.app.router.lifespan_context(a.app):
        _, viewed = await say(client, raw, "view cart")
        assert viewed["kind"] == "cart"
        assert _count(d.Order) == 0


@pytest.mark.asyncio
async def test_actual_nonfinancial_read_offer_reports_read_facts_without_mutation(
    client, monkeypatch
):
    from genie import turn_integration as integ
    from genie.turn_shadow import LegacyOutcome

    if "read_browse" not in LegacyOutcome.model_fields:
        pytest.skip("Requires corrected stacked P4 LegacyOutcome read contract.")
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    outcomes = []
    original = integ.record_legacy_outcome

    def capture(key, outcome):
        outcomes.append(outcome)
        return original(key, outcome)

    monkeypatch.setattr(integ, "record_legacy_outcome", capture)
    monkeypatch.delenv("GENIE_TURN_OBSERVER", raising=False)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        _, first = await say(client, raw, "Show desserts under 250", view)
        did = first["options"][0]["id"]
        _, added = await say(client, raw, "add " + did, view)
        assert added["kind"] == "preview"
        _, blocked = await say(client, raw, "add " + did, view)
        assert blocked["kind"] == "blocked"
        before = snapshot(uid, view)
        offer = before["chat"]["pending"]
        assert offer["kind"] == "read_offer" and offer["purpose"] == "additional"
        monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
        _, answer = await say(client, raw, "yes do it", view)
        assert answer["kind"] in {"options", "no_match"}
        after = snapshot(uid, view)
        assert before["items"] == after["items"]
        assert before["cart_revision"] == after["cart_revision"]
        assert _count(d.Order) == 0
    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert outcome.mutated is False
    assert outcome.read_purpose == "additional"
    assert outcome.read_available == offer["available"]
    assert outcome.read_quantity == offer["quantity"]
    assert outcome.read_allow_other_dish is offer["allow_other_dish"]
    assert outcome.read_browse is not None
    assert outcome.evidence_complete is True
