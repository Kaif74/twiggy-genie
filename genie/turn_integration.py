"""P5 default-OFF detached pure shadow observer integration helpers.

No DB, MCP, HTTP/provider, commerce, route or persistence import. When mode is
not explicitly shadow, observe_shadow_nonblocking returns immediately with zero
observer work. Shadow jobs use a fixed bounded worker pool and finite queue;
failures, timeouts, saturation and runner cancellation never alter the
authoritative legacy turn.
"""

from __future__ import annotations

import asyncio
import copy
import os
import queue
import threading
import time
from collections import OrderedDict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

import genie.turn_types as tt
from genie.state_resolver import resolve_state
from genie.turn_compiler import AuthoritativeFacts, CompileDecision, compile_plan
from genie.turn_context import (
    AdmittedSnapshot,
    bounded_plain,
    build_turn_context,
)
from genie.turn_interpreter import NoProviderAdapter, interpret_turn
from genie.turn_shadow import (
    LegacyOutcome,
    RedactedTelemetry,
    ShadowObservation,
    compare_shadow,
    redact_telemetry,
)

ENV_MODE = "GENIE_TURN_OBSERVER"
_DEFAULT_WORKERS = 2
_DEFAULT_QUEUE = 8
_DEFAULT_MAX_AGE = 1.0
_JOIN_TTL = 5.0
_JOIN_MAX = 128
_STATE_KEYS = {
    "browse_context",
    "browse_personalization_epoch",
    "result_set",
    "pending",
    "pending_personalization_epoch",
    "focus",
    "retired_dish_ids",
    "reply_personalization_epoch",
    "require_explicit_dish",
}
_CARD_KEYS = {
    "dish_id", "label", "restaurant", "unit_price", "eta_minutes",
    "quantity", "variant", "currency",
}
_LINE_KEYS = {
    "line_id", "dish_id", "label", "quantity", "line_total", "variant",
    "restaurant", "currency",
}
_SECRET_KEYS = {
    "approval_token", "budget_approval", "confirmation_id",
    "second_confirmation_id", "token", "lease", "raw_lease", "password",
    "api_key", "secret", "address", "email", "phone", "member_id",
    "contributor_id", "owner_id",
}


class ShadowRunResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )

    ran: bool
    status: Literal["skipped", "completed", "failure", "error"]
    decision_kind: str | None = Field(default=None, max_length=40)
    failure_code: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$"
    )
    compiled: CompileDecision | None = None
    observation: ShadowObservation | None = None
    shadow_mutated: Literal[False] = False
    telemetry: RedactedTelemetry


def observer_enabled(environ=None) -> bool:
    env = os.environ if environ is None else environ
    value = env.get(ENV_MODE, "legacy")
    return isinstance(value, str) and value.strip().lower() == "shadow"


def default_shadow_adapter():
    # Default-off provider-free adapter: a configured shadow without an injected
    # offline/mock/replay adapter fails closed and never performs network work.
    return NoProviderAdapter()


def _strip_secret_fields(value):
    if isinstance(value, dict):
        return {
            key: _strip_secret_fields(item)
            for key, item in value.items()
            if key not in _SECRET_KEYS
        }
    if isinstance(value, list):
        return [_strip_secret_fields(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_strip_secret_fields(item) for item in value)
    return value


def _project_records(records, keys):
    projected = []
    for item in records or ():
        if isinstance(item, (BaseModel, dict)):
            data = bounded_plain(item)
        else:
            raise TypeError("A snapshot record must be an object.")
        projected.append({key: data[key] for key in keys if key in data})
    return projected


def _project_state(memory):
    if not isinstance(memory, dict):
        return {}
    selected = {}
    for key in _STATE_KEYS:
        if key not in memory:
            continue
        value = memory[key]
        # Financial v2 pending carries capabilities; the shadow observer
        # only needs nonfinancial v3 questions.
        if key == "pending" and (
            not isinstance(value, dict) or value.get("version") != 3
        ):
            continue
        selected[key] = value
    bounded = bounded_plain(selected, strict_unicode=False)
    return _strip_secret_fields(bounded)


def build_admitted_snapshot(
    *,
    actor,
    cart,
    scope_key,
    generation,
    chat_revision,
    cart_revision,
    now,
    memory,
    request_key=None,
    request_digest=None,
    payload_fingerprint="",
    memory_enabled=False,
    memory_epoch=None,
    policy_version=None,
    profile_version=None,
    membership_version=None,
    visible_cards=(),
    own_lines=(),
):
    """Project a bounded pre-turn snapshot without copying arbitrary memory."""
    key = request_key if request_key is not None else request_digest
    if not key:
        raise ValueError("A request key is required.")
    candidate = {
        "actor": actor,
        "cart": cart,
        "scope_key": scope_key,
        "generation": generation,
        "chat_revision": chat_revision,
        "cart_revision": cart_revision,
        "now": now,
        "memory_enabled": memory_enabled,
        "memory_epoch": memory_epoch,
        "request_digest": request_digest if request_digest is not None else key,
        "request_key": key,
        "payload_fingerprint": payload_fingerprint,
        "policy_version": policy_version,
        "profile_version": profile_version,
        "membership_version": membership_version,
        "state": _project_state(memory),
        "visible_cards": _project_records(visible_cards, _CARD_KEYS),
        "own_lines": _project_records(own_lines, _LINE_KEYS),
    }
    validated = AdmittedSnapshot.model_validate(bounded_plain(candidate))
    return validated.model_dump(mode="python")


def _telemetry(event):
    try:
        return redact_telemetry(event)
    except Exception:  # noqa: BLE001 - observer telemetry can never raise
        return redact_telemetry({})


def _parse_outcome(value):
    if value is None:
        return None
    if isinstance(value, LegacyOutcome):
        return LegacyOutcome.model_validate(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return LegacyOutcome.model_validate(value)
    raise TypeError("A legacy outcome is required.")


def materialize_legacy_outcome(
    *,
    reply=None,
    pre_state=None,
    post_state=None,
    guard_state="unknown",
    replay_state="unknown",
    evidence_complete=True,
    oracle=None,
):
    """Build a sanitized bounded legacy outcome from authoritative completion."""
    if not isinstance(reply, dict) or not evidence_complete:
        return LegacyOutcome(
            kind="error",
            evidence_complete=False,
            guard_state="unknown",
            replay_state="unknown",
        )
    kind = reply.get("kind")
    before = pre_state if isinstance(pre_state, dict) else {}
    after = post_state if isinstance(post_state, dict) else {}
    mutated = bool(reply.get("mutated")) or bool(after and after != before)
    values: dict[str, Any] = {
        "kind": "read",
        "mutated": mutated,
        "guard_state": guard_state if guard_state in {"ok", "blocked", "stale", "replay", "error", "unknown"} else "unknown",
        "replay_state": replay_state if replay_state in {"ok", "blocked", "stale", "replay", "error", "unknown"} else "unknown",
        "evidence_complete": True,
        "provider_calls": 0,
    }
    if "cart_revision" in before:
        values["cart_revision_before"] = before["cart_revision"]
    if "cart_revision" in after:
        values["cart_revision_after"] = after["cart_revision"]
    if "total" in before:
        values["cart_total_before"] = before["total"]
    if "total" in after:
        values["cart_total_after"] = after["total"]
    if kind in ("clarify", "blocked"):
        values["kind"] = "clarify"
    elif kind in ("reject", "declined"):
        values["kind"] = "reject"
    elif kind == "mutate" or (mutated and isinstance(reply.get("operation"), str)):
        values["kind"] = "mutate"
    elif kind in ("order", "preview", "second", "budget"):
        values["kind"] = "mutate" if kind == "order" else "clarify"
        if kind == "order":
            values["mutated"] = True
        else:
            values["mutated"] = False
    elif kind in ("options", "cart", "memory", "food", "menu", "read"):
        values["kind"] = "read"
    if isinstance(reply.get("options"), list):
        values["result_count"] = len(reply["options"])
    if isinstance(reply.get("operation"), str):
        values["operation"] = reply["operation"]
    if isinstance(reply.get("target_dish_id"), str):
        values["target_dish_id"] = reply["target_dish_id"]
    if isinstance(reply.get("target_line_id"), str):
        values["target_line_id"] = reply["target_line_id"]
    if type(reply.get("quantity")) is int:
        values["quantity"] = reply["quantity"]
    if isinstance(oracle, dict):
        values.update({key: value for key, value in oracle.items() if key in LegacyOutcome.model_fields})
    return LegacyOutcome.model_validate(values)


def run_shadow_safely(
    admitted_snapshot,
    current_text,
    *,
    adapter=None,
    facts=None,
    mode="legacy",
    legacy_outcome=None,
):
    """Compute one inert shadow interpretation/resolution/compile or skip."""
    if mode != "shadow":
        return ShadowRunResult(
            ran=False,
            status="skipped",
            telemetry=_telemetry({"phase": "off"}),
        )
    try:
        context = build_turn_context(copy.deepcopy(admitted_snapshot))
        chosen_adapter = adapter if adapter is not None else default_shadow_adapter()
        interpreted = interpret_turn(
            current_text,
            context.minimal_context(),
            chosen_adapter,
        )
        if isinstance(interpreted, tt.InterpretationFailure):
            return ShadowRunResult(
                ran=True,
                status="failure",
                failure_code=interpreted.code,
                telemetry=_telemetry({
                    "phase": "shadow",
                    "fixture_id": context.request_digest,
                    "validation_reason": interpreted.code,
                }),
            )
        resolution = resolve_state(interpreted, context, current_text)
        if facts is None:
            return ShadowRunResult(
                ran=True,
                status="failure",
                failure_code="facts_unavailable",
                telemetry=_telemetry({
                    "phase": "shadow",
                    "fixture_id": context.request_digest,
                    "validation_reason": "invalid_input",
                    "guard_state": "unknown",
                }),
            )
        if isinstance(facts, AuthoritativeFacts):
            facts_obj = AuthoritativeFacts.model_validate(facts.model_dump(mode="json"))
        else:
            facts_obj = AuthoritativeFacts.model_validate(copy.deepcopy(facts))
        compiled = compile_plan(resolution, context, facts_obj)
        outcome = _parse_outcome(legacy_outcome)
        observation = (
            compare_shadow(compiled, outcome)
            if outcome is not None
            else None
        )
        operation_class = (
            compiled.operation
            if compiled.kind == "would_mutate"
            else compiled.kind
        )
        return ShadowRunResult(
            ran=True,
            status="completed",
            decision_kind=compiled.kind,
            compiled=compiled,
            observation=observation,
            telemetry=_telemetry({
                "fixture_id": context.request_digest,
                "phase": "shadow",
                "operation_class": operation_class,
                "validation_reason": getattr(compiled, "reason", "other"),
                "result_count": outcome.result_count if outcome is not None else None,
                "guard_state": outcome.guard_state if outcome is not None else "unknown",
                "replay_state": outcome.replay_state if outcome is not None else "unknown",
                "provider_calls": 0,
                "category": observation.category if observation is not None else None,
            }),
        )
    except Exception:  # noqa: BLE001 - observer failures must stay isolated
        return ShadowRunResult(
            ran=True,
            status="error",
            failure_code="observer_error",
            telemetry=_telemetry({"phase": "shadow"}),
        )


class _OutcomeJoin:
    def __init__(self, ttl=_JOIN_TTL, max_entries=_JOIN_MAX):
        self.ttl = ttl
        self.max_entries = max_entries
        self.entries: OrderedDict[str, tuple[float, LegacyOutcome]] = OrderedDict()
        self.lock = threading.Lock()

    def _expire(self):
        now = time.monotonic()
        for key, (expires, _) in list(self.entries.items()):
            if expires <= now:
                self.entries.pop(key, None)

    def put(self, turn_key, outcome):
        if type(turn_key) is not str or not turn_key or len(turn_key) > 256:
            return
        with self.lock:
            self._expire()
            self.entries[turn_key] = (time.monotonic() + self.ttl, _parse_outcome(outcome))
            self.entries.move_to_end(turn_key)
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)

    def pop(self, turn_key):
        if type(turn_key) is not str:
            return None
        with self.lock:
            self._expire()
            item = self.entries.pop(turn_key, None)
            return item[1] if item is not None else None

    def clear(self):
        with self.lock:
            self.entries.clear()


_OUTCOME_JOIN = _OutcomeJoin()


def record_legacy_outcome(turn_key, outcome):
    _OUTCOME_JOIN.put(turn_key, outcome)


def pop_legacy_outcome(turn_key):
    return _OUTCOME_JOIN.pop(turn_key)


def clear_outcome_join():
    _OUTCOME_JOIN.clear()


def _bound_text(value):
    if type(value) is not str or not value.strip() or len(value) > tt.MAX_UTTERANCE_CHARS:
        return None
    try:
        value.encode("utf8")
    except UnicodeEncodeError:
        return None
    return value


class _ShadowJob:
    __slots__ = (
        "adapter", "current_text", "enqueued_at", "estimated_bytes",
        "facts", "legacy_outcome", "runner", "snapshot",
    )

    def __init__(self, snapshot, current_text, runner, adapter, facts, legacy_outcome):
        self.enqueued_at = time.monotonic()
        self.snapshot = snapshot
        self.current_text = current_text
        self.runner = runner
        self.adapter = adapter
        self.facts = facts
        self.legacy_outcome = legacy_outcome
        self.estimated_bytes = (
            len(current_text.encode("utf8")) * 2
            + len(repr(snapshot).encode("utf8"))
            + len(repr(facts).encode("utf8"))
        )


class _ShadowPool:
    def __init__(self, workers=_DEFAULT_WORKERS, queue_size=_DEFAULT_QUEUE, max_age=_DEFAULT_MAX_AGE):
        self.workers = workers
        self.queue_capacity = queue_size
        self.max_age = max_age
        self.queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self.lock = threading.Lock()
        self.stats = {
            "capacity": workers,
            "queue_capacity": queue_size,
            "admitted": 0,
            "dropped_full": 0,
            "dropped_stale": 0,
            "dropped_invalid": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "max_queue_depth": 0,
            "queue_memory_bytes": 0,
            "max_queue_memory_bytes": 0,
            "shutdown": False,
        }
        self.threads = []
        self._stopped = False
        for index in range(workers):
            thread = threading.Thread(
                target=self._worker,
                name=f"turn-shadow-worker-{index + 1}",
                daemon=True,
            )
            thread.start()
            self.threads.append(thread)

    def _worker(self):
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                job = item
                with self.lock:
                    self.stats["queue_memory_bytes"] = max(
                        0, self.stats["queue_memory_bytes"] - job.estimated_bytes
                    )
                if time.monotonic() - job.enqueued_at > self.max_age:
                    with self.lock:
                        self.stats["dropped_stale"] += 1
                    continue
                try:
                    if asyncio.iscoroutinefunction(job.runner):
                        asyncio.run(job.runner(
                            job.snapshot,
                            job.current_text,
                            adapter=job.adapter,
                            facts=job.facts,
                            mode="shadow",
                            legacy_outcome=job.legacy_outcome,
                        ))
                    else:
                        job.runner(
                            job.snapshot,
                            job.current_text,
                            adapter=job.adapter,
                            facts=job.facts,
                            mode="shadow",
                            legacy_outcome=job.legacy_outcome,
                        )
                except asyncio.CancelledError:
                    with self.lock:
                        self.stats["cancelled"] += 1
                except BaseException:  # noqa: BLE001 - observer job failures stay isolated
                    with self.lock:
                        self.stats["failed"] += 1
                else:
                    with self.lock:
                        self.stats["completed"] += 1
            finally:
                self.queue.task_done()

    def submit(self, snapshot, current_text, runner, adapter, facts, legacy_outcome):
        if self._stopped:
            with self.lock:
                self.stats["dropped_full"] += 1
            return False
        job = _ShadowJob(
            snapshot, current_text, runner, adapter, facts, legacy_outcome
        )
        try:
            self.queue.put_nowait(job)
        except queue.Full:
            with self.lock:
                self.stats["dropped_full"] += 1
            return False
        with self.lock:
            self.stats["admitted"] += 1
            depth = self.queue.qsize()
            self.stats["max_queue_depth"] = max(self.stats["max_queue_depth"], depth)
            self.stats["queue_memory_bytes"] += job.estimated_bytes
            self.stats["max_queue_memory_bytes"] = max(
                self.stats["max_queue_memory_bytes"], self.stats["queue_memory_bytes"]
            )
        return True

    def snapshot_stats(self):
        with self.lock:
            data = dict(self.stats)
            data["queue_depth"] = self.queue.qsize()
            return data

    def shutdown(self, wait=False, timeout=0.5):
        if not self._stopped:
            self._stopped = True
            for _ in self.threads:
                try:
                    self.queue.put_nowait(None)
                except queue.Full:
                    break
        if wait:
            deadline = time.monotonic() + max(0.0, timeout)
            for thread in self.threads:
                remaining = max(0.0, deadline - time.monotonic())
                thread.join(timeout=remaining)
        with self.lock:
            self.stats["shutdown"] = True
        return self.snapshot_stats()


_POOL_LOCK = threading.Lock()
_POOL: _ShadowPool | None = None


def start_observer_pool(*, workers=_DEFAULT_WORKERS, queue_size=_DEFAULT_QUEUE, max_age=_DEFAULT_MAX_AGE):
    global _POOL
    with _POOL_LOCK:
        if _POOL is None or _POOL._stopped:
            _POOL = _ShadowPool(workers, queue_size, max_age)
        return _POOL.snapshot_stats()


def shutdown_observer_pool(*, wait=False, timeout=0.5):
    global _POOL
    with _POOL_LOCK:
        pool = _POOL
        _POOL = None
    if pool is not None:
        return pool.shutdown(wait=wait, timeout=timeout)
    return None


def observer_stats():
    with _POOL_LOCK:
        return _POOL.snapshot_stats() if _POOL is not None else {
            "capacity": 0,
            "queue_capacity": 0,
            "queue_depth": 0,
            "admitted": 0,
            "dropped_full": 0,
            "dropped_stale": 0,
            "dropped_invalid": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "max_queue_depth": 0,
            "queue_memory_bytes": 0,
            "max_queue_memory_bytes": 0,
            "shutdown": True,
        }


def enqueue_shadow(
    admitted_snapshot,
    current_text,
    *,
    adapter=None,
    facts=None,
    mode=None,
    timeout=0.05,
    runner=None,
    legacy_outcome=None,
    turn_key=None,
):
    """Bound and enqueue one non-waiting observer job; OFF/errors return None."""
    if mode is None:
        mode = "shadow" if observer_enabled() else "legacy"
    if mode != "shadow":
        return None
    try:
        bounded_snapshot = bounded_plain(admitted_snapshot, strict_unicode=False)
        text = _bound_text(current_text)
        if text is None:
            with _POOL_LOCK:
                if _POOL is not None:
                    with _POOL.lock:
                        _POOL.stats["dropped_invalid"] += 1
            return None
        bounded_facts = (
            bounded_plain(facts, strict_unicode=False) if facts is not None else None
        )
        outcome = _parse_outcome(legacy_outcome)
        if outcome is None and turn_key is not None:
            outcome = pop_legacy_outcome(turn_key)
        chosen_runner = runner or run_shadow_safely
        start_observer_pool()
        with _POOL_LOCK:
            pool = _POOL
        return pool.submit(
            bounded_snapshot,
            text,
            chosen_runner,
            adapter,
            bounded_facts,
            outcome,
        )
    except Exception:  # noqa: BLE001 - observer admission can never raise
        return None


async def observe_shadow_nonblocking(
    admitted_snapshot,
    current_text,
    *,
    adapter=None,
    facts=None,
    mode=None,
    timeout=0.05,
    runner=None,
    legacy_outcome=None,
    turn_key=None,
) -> ShadowRunResult | None:
    """Best-effort detached observer; OFF/errors/saturation return None."""
    if mode is None:
        mode = "shadow" if observer_enabled() else "legacy"
    if mode != "shadow":
        return None
    enqueue_shadow(
        admitted_snapshot,
        current_text,
        adapter=adapter,
        facts=facts,
        mode=mode,
        timeout=timeout,
        runner=runner,
        legacy_outcome=legacy_outcome,
        turn_key=turn_key,
    )
    return None


def benchmark_shadow_admission(
    snapshot_factory,
    text,
    *,
    mode,
    samples=200,
    warmup=20,
    runner=None,
):
    """Measure request-path cost including snapshot construction and enqueue."""
    timings = []
    for index in range(warmup + samples):
        started = time.perf_counter_ns()
        if mode == "shadow":
            snapshot = snapshot_factory()
            enqueue_shadow(
                snapshot,
                text,
                runner=runner or run_shadow_safely,
                mode="shadow",
            )
        elif mode != "off":
            raise ValueError("mode must be off or shadow")
        elapsed = (time.perf_counter_ns() - started) / 1_000_000
        if index >= warmup:
            timings.append(elapsed)
    ordered = sorted(timings)

    def pct(percent):
        if not ordered:
            return 0.0
        index = min(len(ordered) - 1, int((percent / 100) * (len(ordered) - 1)))
        return ordered[index]

    duration = sum(timings) / 1000 if timings else 0.0
    stats = observer_stats()
    return {
        "mode": mode,
        "samples": len(timings),
        "p50_ms": pct(50),
        "p95_ms": pct(95),
        "p99_ms": pct(99),
        "throughput_per_s": (len(timings) / duration) if duration else 0.0,
        "dropped": stats.get("dropped_full", 0) + stats.get("dropped_stale", 0),
        "queue_max_depth": stats.get("max_queue_depth", 0),
        "queue_memory_bytes": stats.get("max_queue_memory_bytes", 0),
    }
