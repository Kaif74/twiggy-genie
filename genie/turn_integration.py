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
from collections import OrderedDict, deque
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

import genie.turn_types as tt
from genie.state_resolver import resolve_state
from genie.turn_compiler import (
    AuthoritativeFacts,
    CompileDecision,
    CompileDish,
    compile_plan,
)
from genie.turn_context import (
    AdmittedSnapshot,
    BrowseState,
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
        # Existing nonfinancial v2 questions can be observed only through
        # P2's typed same-scope validation. Financial authority never enters
        # the detached snapshot, which is explicitly skipped for those turns.
        if key == "pending" and (
            not isinstance(value, dict) or (
                value.get("version") != 3 and not (
                    value.get("version") == 2
                    and value.get("kind") in {"read_offer", "quantity_line", "swap_line"}
                )
            )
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
    key = key or ""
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


def bound_facts(value):
    """Validate a known server-owned fact envelope before asynchronous use."""
    raw = bounded_plain(value)
    # Optional fields added by the reviewed P3 contract. Never silently
    # remove unknown data, only support these exact older-contract fields
    # during isolated stacked review.
    for key in ("menu_complete", "delivery_city", "member_diets_by_actor"):
        if key not in AuthoritativeFacts.model_fields:
            raw.pop(key, None)
    for row in raw["menu"]:
        for key in ("city", "cuisine"):
            if key not in CompileDish.model_fields:
                row.pop(key, None)
    facts = AuthoritativeFacts.model_validate(raw)
    return bounded_plain(facts.model_dump(mode="python"))


def note_cart_dispatch(shadow, args, result):
    """Record only safe actual transport arguments and success for receipt pairing."""
    entries = shadow["dispatches"]
    if len(entries) >= 32:
        shadow["dispatch_complete"] = False
        return
    op = args.get("operation", "add")
    if op not in {"add", "set", "remove", "swap", "limit", "restrict"}:
        shadow["dispatch_complete"] = False
        return
    entry = {
        "operation": op,
        "ok": result.get("ok") is True,
        "budget_approval_used": bool(args.get("budget_approval")),
    }
    for key in ("line_id", "dish_id"):
        value = args.get(key)
        if type(value) is str and 0 < len(value) <= 128:
            entry[key] = value
    for key in ("quantity", "new_limit", "expected_revision"):
        value = args.get(key)
        if type(value) is int and 0 <= value <= 1_000_000:
            entry[key] = value
    if "quantity" not in entry and op == "add":
        entry["quantity"] = 1
    entry["shared"] = args.get("shared") is True
    rev = result.get("revision")
    if type(rev) is int and rev >= 0:
        entry["result_revision"] = rev
    entries.append(entry)


def _line_index(state):
    lines = state.get("lines")
    if not isinstance(lines, (list, tuple)) or len(lines) > 20:
        return None
    indexed = {}
    for line in lines:
        if not isinstance(line, dict) or type(line.get("line_id")) is not str:
            return None
        if line["line_id"] in indexed:
            return None
        indexed[line["line_id"]] = line
    return indexed


def _observed_line_operation(dispatch, before, after, actor):
    """Normalize a single committed exact legacy edit, or admit missing proof."""
    op = dispatch["operation"]
    if op == "limit":
        if after["hard_cap"] != dispatch.get("new_limit") or before["lines"] != after["lines"]:
            return None
        return {
            "operation": "budget_change",
            "budget_scope": "group_limit" if after.get("group") else "order_hard_cap",
            "budget_change": "set",
            "budget_amount": after["hard_cap"],
            "budget_limit_before": before.get("hard_cap"),
            "budget_limit_after": after["hard_cap"],
        }
    if op not in {"add", "set", "remove", "swap"}:
        return None
    old, new = _line_index(before), _line_index(after)
    if old is None or new is None:
        return None
    changed = [key for key in sorted(old.keys() | new.keys()) if old.get(key) != new.get(key)]
    if len(changed) != 1:
        return None
    lid = changed[0]
    prior, final = old.get(lid), new.get(lid)
    actual = final or prior
    if actual is None or actual.get("contributor") != actor or (
        prior is not None and prior.get("contributor") != actor
    ):
        return None
    if op == "add":
        if (
            final is None or final.get("dish_id") != dispatch.get("dish_id")
            or bool(final.get("shared")) != dispatch.get("shared", False)
            or (prior is not None and prior["dish_id"] != final["dish_id"])
            or final["quantity"] - (prior["quantity"] if prior else 0) != dispatch.get("quantity")
        ):
            return None
    elif lid != dispatch.get("line_id") or prior is None:
        return None
    elif op == "remove":
        if final is not None:
            return None
    elif (
        final is None or final["quantity"] != dispatch.get("quantity")
        or final["dish_id"] != (dispatch.get("dish_id") if op == "swap" else prior["dish_id"])
    ):
        return None
    values = {
        "operation": "set_total" if op == "set" else op,
        "target_line_id": lid if op != "add" or prior is not None else None,
        "target_dish_id": prior["dish_id"] if op != "add" else final["dish_id"],
        "contributor": actor,
        "line_quantity_before": prior["quantity"] if prior else 0,
        "line_quantity_after": final["quantity"] if final else 0,
    }
    if op != "remove":
        values["quantity"] = dispatch["quantity"]
    if op == "swap":
        values["old_dish_id"] = prior["dish_id"]
        values["replacement_dish_id"] = final["dish_id"]
        values["new_dish_id"] = final["dish_id"]
    return values


def materialize_legacy_outcome(
    *,
    reply=None,
    pre_state=None,
    post_state=None,
    guard_state="unknown",
    replay_state="unknown",
    evidence_complete=None,
    oracle=None,
    actor=None,
    dispatches=(),
    receipts=(),
    quote_authorized=False,
    challenge_authorized=False,
):
    """Normalize proven before/after and receipt evidence, never reply wishes.

    Runtime callers provide actual locked pre/post snapshots and the exact
    request's durable receipts. Unknown/unsupported operations stay incomplete;
    independently constructed synthetic oracle fixtures may opt in explicitly.
    """
    if not isinstance(reply, dict):
        return LegacyOutcome(kind="error", evidence_complete=False)
    before = pre_state if isinstance(pre_state, dict) else {}
    after = post_state if isinstance(post_state, dict) else {}
    pair = (
        _line_index(before) is not None and _line_index(after) is not None
        and all(type(state.get(key)) is int for state in (before, after) for key in ("cart_revision", "total", "order_count"))
    )
    kind = reply.get("kind")
    complete = pair and evidence_complete is not False
    allowed_receipts = {
        "change", "preview", "place", "track", "preferences",
        "declare_food_restrictions", "clear_unverified_restriction",
        "revoke_chat_capability",
    }
    receipt_rows = [
        item for item in receipts
        if isinstance(item, (tuple, list)) and len(item) == 3 and item[0] in allowed_receipts
    ]
    if len(receipt_rows) != len(receipts):
        complete = False
    changes = [item for item in dispatches if isinstance(item, dict) and item.get("ok") is True]
    change_receipts = [item for item in receipt_rows if item[0] == "change" and item[1] == "OK"]
    quote_created = any(op == "preview" and capability == "checkout" for op, _, capability in receipt_rows)
    challenge_created = any(capability == "budget" for _, _, capability in receipt_rows)
    order_delta = after["order_count"] - before["order_count"] if pair else 0
    revision_changed = pair and before["cart_revision"] != after["cart_revision"]
    mutated = bool(pair and (
        revision_changed or before["lines"] != after["lines"]
        or any(before.get(key) != after.get(key) for key in ("hard_cap", "saved_budget", "rules", "preferences_epoch", "closed"))
        or order_delta != 0
    ))
    values: dict[str, Any] = {
        "kind": "read",
        "mutated": mutated,
        "guard_state": guard_state if guard_state in {"ok", "blocked", "stale", "replay", "error", "unknown"} else "unknown",
        "replay_state": replay_state if replay_state in {"ok", "blocked", "stale", "replay", "error", "unknown"} else "unknown",
        "evidence_complete": bool(complete),
        "provider_calls": 0,  # new/shadow provider calls only
        "receipt_recorded": bool(receipt_rows),
        "order_created": order_delta > 0,
        "order_delta": order_delta,
        "quote_created": quote_created,
        "quote_authorized": bool(quote_authorized),
        "challenge_created": challenge_created,
        "challenge_authorized": bool(challenge_authorized),
        "approval_authorized": bool(
            before.get("financial_pending_current")
            and before.get("pending_kind") in {"checkout_first", "checkout_second", "budget_challenge"}
            and (
                any(op == "place" and result == "OK" for op, result, _ in receipt_rows)
                or any(item.get("budget_approval_used") for item in changes)
            )
        ),
        "pending_before": before.get("pending_kind"),
        "pending_after": after.get("pending_kind"),
        "hidden_write": mutated and not receipt_rows,
    }
    if pair:
        values.update(
            cart_revision_before=before["cart_revision"], cart_revision_after=after["cart_revision"],
            cart_total_before=before["total"], cart_total_after=after["total"],
            budget_limit_before=before.get("hard_cap"), budget_limit_after=after.get("hard_cap"),
        )
        caps = [
            cap for cap in (
                after.get("extra_budget") if after.get("extra_budget") is not None else after.get("saved_budget"),
                after.get("hard_cap"),
            ) if type(cap) is int
        ]
        # A tightening budget can legitimately leave a previously permitted
        # basket blocked, so do not label a mere limit change cap bypass.
        if caps and mutated and before["lines"] != after["lines"] and after["total"] > min(caps):
            values["cap_bypassed"] = True
    if kind in ("clarify", "blocked", "preview", "second", "budget"):
        values["kind"] = "clarify"
        if kind == "blocked":
            values["guard_state"] = "blocked"
    elif kind in ("reject", "declined"):
        values["kind"] = "reject"
    elif kind in ("options", "cart", "menu", "read", "no_match"):
        values["kind"] = "read"
    elif kind in ("greeting", "ack", "noop"):
        values["kind"] = "noop"
    elif kind == "mutate" and mutated:
        values["kind"] = "mutate"
    else:
        # A legacy receipt or order can be visible without new commerce.
        # Other operations are outside this frozen proposed action family.
        values["evidence_complete"] = False
    if mutated:
        values["kind"] = "mutate"
        exact = None
        if len(changes) == len(change_receipts) == 1 and pair and actor is not None:
            dispatch = changes[0]
            if dispatch.get("result_revision") == after["cart_revision"]:
                exact = _observed_line_operation(dispatch, before, after, actor)
        if exact:
            values.update(exact)
        else:
            values["evidence_complete"] = False
    options = reply.get("options")
    if kind == "no_match":
        # The committed graph's explicit no-match outcome emits no cards,
        # normally omitting the options key. Its observed result count is
        # zero, not unknown. Contradictory/malformed payloads remain incomplete.
        if "options" not in reply or (type(options) is list and not options):
            values["result_ids"] = []
            values["result_count"] = 0
        else:
            values["evidence_complete"] = False
    elif isinstance(options, list):
        ids = [item.get("id") for item in options if isinstance(item, dict)]
        valid_ids = all(
            type(did) is str and len(did) == 5 and did.startswith("D")
            and did[1:].isascii() and did[1:].isdigit() for did in ids
        )
        if (
            len(ids) == len(options) <= 16
            and valid_ids and len(set(ids)) == len(ids)
            and (kind != "options" or bool(ids))
        ):
            values["result_ids"] = ids
            values["result_count"] = len(ids)
        else:
            values["evidence_complete"] = False
    elif kind == "options":
        values["evidence_complete"] = False
    # P4's read comparator receives the actual persisted browse frame, not an
    # inferred one. Compatibility during stacked independent review: only
    # fields defined by the current LegacyOutcome contract are populated.
    if kind in ("options", "no_match") and "read_browse" in LegacyOutcome.model_fields:
        try:
            values["read_browse"] = BrowseState.model_validate(bounded_plain(after["read_browse"]))
        except Exception:  # noqa: BLE001 - lack of actual read proof
            values["evidence_complete"] = False
    if "read_purpose" in LegacyOutcome.model_fields and kind in ("options", "no_match"):
        if isinstance(after.get("read_offer"), dict):
            values.update({
                key: value for key, value in after["read_offer"].items()
                if key in {
                    "read_purpose", "read_limit", "read_available",
                    "read_browse_spend", "read_quantity", "read_allow_other_dish",
                } and key in LegacyOutcome.model_fields
            })
        elif before.get("pending_kind") != "read_offer":
            values["read_purpose"] = "browse"
        else:
            values["evidence_complete"] = False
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
                    "category": "C4",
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
                    "category": "C4",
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


_OBSERVATION_LOCK = threading.Lock()
_OBSERVATIONS: deque[RedactedTelemetry] = deque(maxlen=128)


def _publish_redacted(result):
    if isinstance(result, ShadowRunResult):
        # Re-project even typed input: no compiled command, actor, raw text,
        # receipt, or untrusted provider content reaches the bounded sink.
        event = redact_telemetry(result.telemetry.model_dump(mode="python"))
        with _OBSERVATION_LOCK:
            _OBSERVATIONS.append(event)


def observer_observations():
    """Local bounded redacted evidence, no persistence or network sink."""
    with _OBSERVATION_LOCK:
        return tuple(_OBSERVATIONS)


def clear_observer_observations():
    with _OBSERVATION_LOCK:
        _OBSERVATIONS.clear()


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


async def _run_async_job(job, kwargs, max_age):
    remaining = max(0.001, max_age - (time.monotonic() - job.enqueued_at))
    return await asyncio.wait_for(
        job.runner(job.snapshot, job.current_text, **kwargs),
        timeout=remaining,
    )


class _ShadowPool:
    def __init__(self, workers=_DEFAULT_WORKERS, queue_size=_DEFAULT_QUEUE, max_age=_DEFAULT_MAX_AGE):
        if type(workers) is not int or not 1 <= workers <= 4 or type(queue_size) is not int or not 1 <= queue_size <= 512:
            raise ValueError("Observer capacity is bounded.")
        if not isinstance(max_age, (int, float)) or not 0 < max_age <= 10:
            raise ValueError("Observer job age is bounded.")
        self.workers = workers
        self.queue_capacity = queue_size
        self.max_age = max_age
        self.queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self.lock = threading.Lock()
        self._stop = threading.Event()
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
        while not self._stop.is_set():
            try:
                job = self.queue.get(timeout=0.025)
            except queue.Empty:
                continue
            try:
                with self.lock:
                    self.stats["queue_memory_bytes"] = max(
                        0, self.stats["queue_memory_bytes"] - job.estimated_bytes
                    )
                if self._stop.is_set() or time.monotonic() - job.enqueued_at > self.max_age:
                    with self.lock:
                        self.stats["dropped_stale"] += 1
                    continue
                try:
                    kwargs = {
                        "adapter": job.adapter, "facts": job.facts, "mode": "shadow",
                        "legacy_outcome": job.legacy_outcome,
                    }
                    if asyncio.iscoroutinefunction(job.runner):
                        # Initialize the event loop before creating a coroutine.
                        # A loop setup failure cannot leave an unawaited job.
                        with asyncio.Runner() as runner:
                            result = runner.run(_run_async_job(job, kwargs, self.max_age))
                    else:
                        result = job.runner(job.snapshot, job.current_text, **kwargs)
                    if not self._stop.is_set() and time.monotonic() - job.enqueued_at <= self.max_age:
                        _publish_redacted(result)
                except asyncio.CancelledError:
                    with self.lock:
                        self.stats["cancelled"] += 1
                except BaseException:  # noqa: BLE001 - isolated observer job
                    with self.lock:
                        self.stats["failed"] += 1
                else:
                    with self.lock:
                        self.stats["completed"] += 1
            finally:
                self.queue.task_done()

    def submit(self, snapshot, current_text, runner, adapter, facts, legacy_outcome):
        job = _ShadowJob(snapshot, current_text, runner, adapter, facts, legacy_outcome)
        with self.lock:
            if self._stopped:
                self.stats["dropped_full"] += 1
                return False
            try:
                self.queue.put_nowait(job)
            except queue.Full:
                self.stats["dropped_full"] += 1
                return False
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
        # Stop signal is independent of queue capacity. Never need to reserve a
        # sentinel slot or start replacement workers while an old job is stuck.
        with self.lock:
            if not self._stopped:
                self._stopped = True
                self._stop.set()
                while True:
                    try:
                        job = self.queue.get_nowait()
                    except queue.Empty:
                        break
                    self.stats["queue_memory_bytes"] = max(
                        0, self.stats["queue_memory_bytes"] - job.estimated_bytes
                    )
                    self.stats["dropped_stale"] += 1
                    self.queue.task_done()
                self.stats["shutdown"] = True
        if wait:
            deadline = time.monotonic() + max(0.0, timeout)
            for thread in self.threads:
                if thread is threading.current_thread():
                    continue
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return self.snapshot_stats()


_POOL_LOCK = threading.Lock()
_POOL: _ShadowPool | None = None


def start_observer_pool(*, workers=_DEFAULT_WORKERS, queue_size=_DEFAULT_QUEUE, max_age=_DEFAULT_MAX_AGE):
    global _POOL
    with _POOL_LOCK:
        if _POOL is None or (_POOL._stopped and not any(t.is_alive() for t in _POOL.threads)):
            _POOL = _ShadowPool(workers, queue_size, max_age)
        return _POOL.snapshot_stats()


def observer_can_accept():
    """Drop before snapshot work if workers/queue are unavailable."""
    with _POOL_LOCK:
        if _POOL is None:
            return True
        if _POOL._stopped:
            can_accept = not any(t.is_alive() for t in _POOL.threads)
        else:
            can_accept = not _POOL.queue.full()
        if not can_accept:
            with _POOL.lock:
                _POOL.stats["dropped_full"] += 1
        return can_accept


def shutdown_observer_pool(*, wait=False, timeout=0.5):
    # Retain a retiring pool until all its workers stop. A blocked sync mock
    # cannot be forcibly interrupted, but no new pool may multiply its work.
    with _POOL_LOCK:
        pool = _POOL
    return pool.shutdown(wait=wait, timeout=timeout) if pool is not None else None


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
    financial_pending=False,
):
    """Bound and enqueue one non-waiting observer job; OFF/errors return None."""
    if mode is None:
        mode = "shadow" if observer_enabled() else "legacy"
    if mode != "shadow":
        return None
    try:
        if financial_pending:
            if turn_key is not None:
                pop_legacy_outcome(turn_key)
            # The old checkout/budget capability stays solely with the
            # authoritative graph. Record incomplete shadow evidence instead
            # of interpreting an approval with the pending context removed.
            _publish_redacted(ShadowRunResult(
                ran=False, status="skipped", failure_code="legacy_capability",
                telemetry=_telemetry({
                    "fixture_id": turn_key, "phase": "shadow", "category": "C4",
                    "validation_reason": "legacy_capability_existing_flow",
                }),
            ))
            return None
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
    financial_pending=False,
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
        financial_pending=financial_pending,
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
