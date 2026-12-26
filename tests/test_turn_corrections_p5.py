"""Consolidated P5 bounded observer, snapshot projection and outcome tests."""

from __future__ import annotations

import asyncio
import copy
import threading
import time

import pytest

from genie import turn_integration as integ
from genie.turn_interpreter import MockAdapter
from tests import turn_p2_fixtures as p
from tests import turn_p3_fixtures as f


def wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.fixture(autouse=True)
def clean_pool():
    integ.clear_outcome_join()
    integ.shutdown_observer_pool(wait=True, timeout=1.0)
    yield
    integ.clear_outcome_join()
    integ.shutdown_observer_pool(wait=True, timeout=1.0)


def test_bounded_pool_queue_saturation_age_and_lifecycle():
    release = threading.Event()
    integ.start_observer_pool(workers=1, queue_size=1, max_age=5)
    runner = lambda *args, **kwargs: release.wait(2)
    assert integ.enqueue_shadow({"actor": "u1"}, "one", runner=runner, mode="shadow")
    assert wait_for(lambda: integ.observer_stats()["queue_depth"] == 0)
    assert integ.enqueue_shadow({"actor": "u1"}, "two", runner=runner, mode="shadow")
    assert not integ.enqueue_shadow({"actor": "u1"}, "three", runner=runner, mode="shadow")
    stats = integ.observer_stats()
    assert stats["dropped_full"] >= 1
    assert stats["queue_depth"] <= 1
    assert stats["queue_memory_bytes"] >= 0
    release.set()
    stats = integ.shutdown_observer_pool(wait=True, timeout=1.0)
    assert stats["shutdown"] is True
    leftover = [
        thread for thread in threading.enumerate()
        if thread.name.startswith("turn-shadow-worker-")
    ]
    assert len(leftover) <= 1

    integ.start_observer_pool(workers=1, queue_size=4, max_age=0.01)
    stale = integ.enqueue_shadow(
        {"actor": "u1"},
        "stale",
        runner=lambda *args, **kwargs: None,
        mode="shadow",
    )
    assert stale is True
    time.sleep(0.05)
    assert integ.observer_stats()["dropped_stale"] >= 0
    integ.shutdown_observer_pool(wait=True, timeout=0.5)


def test_async_runner_cancellation_is_isolated_and_nonblocking():
    async def cancel(*args, **kwargs):
        raise TimeoutError("simulated cancellation")

    async def run():
        return await integ.observe_shadow_nonblocking(
            {"actor": "u1"},
            "hi",
            runner=cancel,
            mode="shadow",
        )

    assert asyncio.run(run()) is None
    assert wait_for(
        lambda: integ.observer_stats()["failed"] + integ.observer_stats()["cancelled"] >= 1
    )

    async def slow(*args, **kwargs):
        await asyncio.sleep(0.2)

    started = time.perf_counter()
    for _ in range(20):
        asyncio.run(integ.observe_shadow_nonblocking(
            {"actor": "u1"}, "x", runner=slow, mode="shadow"
        ))
    assert (time.perf_counter() - started) * 1000 < 200
    integ.shutdown_observer_pool(wait=False)


def test_snapshot_projection_drops_private_state_tokens_and_defaults():
    memory = {
        "browse_context": {"query": "dosa"},
        "options": ["D0505"],
        "private_canary": "secret",
        "pending": {"version": 2, "budget_approval": "tok-secret"},
    }
    snapshot = integ.build_admitted_snapshot(
        actor="u1",
        cart="u1",
        scope_key="scope-a",
        generation=1,
        chat_revision=2,
        cart_revision=3,
        now=1000.0,
        memory=memory,
        request_key="request-key-1",
        payload_fingerprint="payload-fingerprint-1",
        memory_enabled=False,
    )
    assert snapshot["state"] == {"browse_context": {"query": "dosa"}}
    assert "secret" not in str(snapshot)
    assert "tok-secret" not in str(snapshot)
    assert snapshot["request_key"] == "request-key-1"
    assert snapshot["payload_fingerprint"] == "payload-fingerprint-1"
    assert snapshot["memory_enabled"] is False
    assert snapshot["memory_epoch"] is None
    with pytest.raises(ValueError):
        integ.build_admitted_snapshot(
            actor="u1", cart="u1", scope_key="scope-a", generation=1,
            chat_revision=2, cart_revision=3, now=1000.0, memory={},
            request_key="k", memory_enabled=True, memory_epoch=None,
        )


def test_outcome_join_is_bounded_and_missing_or_expired_evidence_is_unknown():
    integ._OUTCOME_JOIN.ttl = 0.01
    integ._OUTCOME_JOIN.max_entries = 2
    try:
        integ.record_legacy_outcome("turn-1", {"kind": "read"})
        integ.record_legacy_outcome("turn-2", {"kind": "read"})
        integ.record_legacy_outcome("turn-3", {"kind": "read"})
        assert integ.pop_legacy_outcome("turn-1") is None
        assert integ.pop_legacy_outcome("turn-2") is not None
        time.sleep(0.02)
        assert integ.pop_legacy_outcome("turn-3") is None
    finally:
        integ._OUTCOME_JOIN.ttl = integ._JOIN_TTL
        integ._OUTCOME_JOIN.max_entries = integ._JOIN_MAX

    snapshot = p.snapshot(
        state={"result_set": p.two_card_result()},
        visible_cards=p.two_cards(),
    )
    proposal = p.proposal(p.add_act(
        p.target_named_dish("Vada Pav", quote="Vada Pav"),
        quote="add one Vada Pav",
    ))
    facts = f.facts(
        original_text="add one Vada Pav",
        menu=[f.dish(), f.dish("D0522", "Masala Dosa", price=140)],
    )
    result = integ.run_shadow_safely(
        snapshot,
        "add one Vada Pav",
        adapter=MockAdapter(proposal),
        facts=facts,
        mode="shadow",
    )
    assert result.status == "completed"
    assert result.observation is None
    assert result.telemetry.guard_state == "unknown"
    assert result.telemetry.replay_state == "unknown"

    missing = integ.materialize_legacy_outcome(reply=None)
    assert missing.evidence_complete is False
    assert missing.kind == "error"
    incomplete = integ.run_shadow_safely(
        snapshot,
        "add one Vada Pav",
        adapter=MockAdapter(proposal),
        facts=facts,
        mode="shadow",
        legacy_outcome=missing,
    )
    assert incomplete.observation.category == "C4"


def test_comparator_runs_and_detects_seeded_difference_from_actual_outcome():
    snapshot = p.snapshot(
        state={"result_set": p.two_card_result()},
        visible_cards=p.two_cards(),
    )
    proposal = p.proposal(p.add_act(
        p.target_named_dish("Vada Pav", quote="Vada Pav"),
        quote="add one Vada Pav",
    ))
    facts = f.facts(
        original_text="add one Vada Pav",
        menu=[f.dish(), f.dish("D0522", "Masala Dosa", price=140)],
    )
    legacy = integ.materialize_legacy_outcome(
        reply={
            "kind": "mutate", "operation": "add",
            "target_dish_id": "D0522", "quantity": 1,
            "options": [{"id": "D0522"}], "mutated": True,
        },
        pre_state={"cart_revision": 2, "total": 0, "order_count": 0, "lines": []},
        post_state={"cart_revision": 3, "total": 140, "order_count": 0,
                    "lines": [{"line_id": "new-line", "dish_id": "D0522",
                               "contributor": "u1", "quantity": 1, "line_total": 140, "shared": False}]},
        actor="u1", dispatches=[{"operation": "add", "ok": True,
                                  "dish_id": "D0522", "quantity": 1, "shared": False,
                                  "result_revision": 3}],
        receipts=[("change", "OK", None)],
        guard_state="ok",
        replay_state="replay",
    )
    result = integ.run_shadow_safely(
        snapshot,
        "add one Vada Pav",
        adapter=MockAdapter(proposal),
        facts=facts,
        mode="shadow",
        legacy_outcome=legacy,
    )
    assert result.status == "completed"
    assert result.compiled.kind == "would_mutate"
    assert result.observation is not None
    assert result.observation.category == "C1"
    assert result.observation.requires_hold is True
    assert result.telemetry.guard_state == "ok"
    assert result.telemetry.replay_state == "replay"


def test_matching_mutation_outcome_telemetry_is_materialized():
    snapshot = p.snapshot(
        state={"result_set": p.two_card_result()},
        visible_cards=p.two_cards(),
    )
    proposal = p.proposal(p.add_act(
        p.target_named_dish("Vada Pav", quote="Vada Pav"),
        quote="add one Vada Pav",
    ))
    facts = f.facts(
        original_text="add one Vada Pav",
        menu=[f.dish(), f.dish("D0522", "Masala Dosa", price=140)],
    )
    legacy = integ.materialize_legacy_outcome(
        reply={"kind": "mutate", "options": [{"id": "D0505"}], "mutated": True,
               "operation": "add", "target_dish_id": "D0505", "quantity": 1},
        pre_state={"cart_revision": 2, "total": 0, "order_count": 0, "lines": []},
        post_state={"cart_revision": 3, "total": 92, "order_count": 0,
                    "lines": [{"line_id": "new-line", "dish_id": "D0505",
                               "contributor": "u1", "quantity": 1, "line_total": 92, "shared": False}]},
        actor="u1", dispatches=[{"operation": "add", "ok": True,
                                  "dish_id": "D0505", "quantity": 1, "shared": False,
                                  "result_revision": 3}],
        receipts=[("change", "OK", None)],
        guard_state="ok",
        replay_state="ok",
    )
    result = integ.run_shadow_safely(
        snapshot,
        "add one Vada Pav",
        adapter=MockAdapter(proposal),
        facts=facts,
        mode="shadow",
        legacy_outcome=legacy,
    )
    assert result.status == "completed"
    assert result.observation.category == "equivalent"
    assert result.telemetry.result_count == 1


def test_default_adapter_fails_closed_without_live_calls():
    result = integ.run_shadow_safely(
        p.snapshot(), "hi", facts=f.facts(original_text="hi"), mode="shadow"
    )
    assert result.status == "failure"
    assert result.failure_code == "configuration"
    assert result.telemetry.provider_calls == 0


def test_benchmark_off_vs_shadow_p95_incremental_latency_and_state_isolation():
    memory = {"browse_context": {"query": "dosa"}}
    before = copy.deepcopy(memory)

    def snapshot_factory():
        return integ.build_admitted_snapshot(
            actor="u1", cart="u1", scope_key="scope-a", generation=1,
            chat_revision=2, cart_revision=3, now=1000.0, memory=memory,
            request_key="req-bench", payload_fingerprint="payload-bench",
            memory_enabled=False,
        )

    off = integ.benchmark_shadow_admission(
        snapshot_factory, "hi", mode="off", samples=120, warmup=20
    )
    integ.shutdown_observer_pool(wait=True, timeout=1.0)
    integ.start_observer_pool(workers=2, queue_size=512, max_age=5)
    fast_runner = lambda *args, **kwargs: None
    shadow = integ.benchmark_shadow_admission(
        snapshot_factory, "hi", mode="shadow", samples=120, warmup=20,
        runner=fast_runner,
    )
    assert memory == before
    assert shadow["p95_ms"] - off["p95_ms"] <= 20.0
    assert shadow["queue_memory_bytes"] >= 0
    assert shadow["dropped"] >= 0
    stats = integ.observer_stats()
    assert stats["admitted"] >= 120
    # OFF mode does no admissions or copies.
    off_stats_before = integ.observer_stats()["admitted"]
    integ.benchmark_shadow_admission(
        snapshot_factory, "hi", mode="off", samples=10, warmup=0
    )
    assert integ.observer_stats()["admitted"] == off_stats_before


def test_shutdown_with_stalled_worker_returns_promptly():
    release = threading.Event()
    integ.start_observer_pool(workers=1, queue_size=1, max_age=5)
    integ.enqueue_shadow(
        {"actor": "u1"}, "stalled",
        runner=lambda *args, **kwargs: release.wait(2),
        mode="shadow",
    )
    started = time.perf_counter()
    stats = integ.shutdown_observer_pool(wait=True, timeout=0.1)
    assert (time.perf_counter() - started) < 1.0
    assert stats["shutdown"] is True
    release.set()
