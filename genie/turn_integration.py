"""P5 default-OFF, detached pure shadow observer integration helpers.

No DB, MCP, HTTP/provider, commerce, route or persistence import. When mode is
not explicitly shadow, observe_shadow_nonblocking returns immediately with zero
observer work. Shadow failures/timeouts/bad input never raise into or alter
the authoritative legacy turn.
"""

from __future__ import annotations

import asyncio
import copy
import os
import threading
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

import genie.turn_types as tt
from genie.state_resolver import resolve_state
from genie.turn_compiler import AuthoritativeFacts, CompileDecision, compile_plan
from genie.turn_context import build_turn_context
from genie.turn_interpreter import NoProviderAdapter, interpret_turn
from genie.turn_shadow import RedactedTelemetry, redact_telemetry

ENV_MODE = "GENIE_TURN_OBSERVER"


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
    request_digest="",
    memory_enabled=True,
    memory_epoch=0,
    visible_cards=(),
    own_lines=(),
):
    """Copy a pre-turn admitted snapshot without touching legacy memory."""
    return {
        "actor": actor,
        "cart": cart,
        "scope_key": scope_key,
        "generation": generation,
        "chat_revision": chat_revision,
        "cart_revision": cart_revision,
        "now": now,
        "memory_enabled": memory_enabled,
        "memory_epoch": memory_epoch,
        "request_digest": request_digest,
        "state": copy.deepcopy(memory or {}),
        "visible_cards": copy.deepcopy(list(visible_cards or ())),
        "own_lines": copy.deepcopy(list(own_lines or ())),
    }


def _telemetry(event):
    try:
        return redact_telemetry(event)
    except Exception:  # noqa: BLE001 - observer telemetry can never raise
        return redact_telemetry({})


def run_shadow_safely(
    admitted_snapshot,
    current_text,
    *,
    adapter=None,
    facts=None,
    mode="legacy",
) -> ShadowRunResult:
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
                    "validation_reason": "other",
                }),
            )
        resolution = resolve_state(interpreted, context, current_text)
        if facts is None:
            facts_obj = AuthoritativeFacts(
                actor=context.actor,
                cart=context.cart,
                scope_key=context.scope_key,
                generation=context.generation,
                chat_revision=context.chat_revision,
                cart_revision=context.cart_revision,
                original_text=current_text,
            )
        elif isinstance(facts, AuthoritativeFacts):
            facts_obj = AuthoritativeFacts.model_validate(facts.model_dump(mode="json"))
        else:
            facts_obj = AuthoritativeFacts.model_validate(copy.deepcopy(facts))
        compiled = compile_plan(resolution, context, facts_obj)
        return ShadowRunResult(
            ran=True,
            status="completed",
            decision_kind=compiled.kind,
            compiled=compiled,
            telemetry=_telemetry({
                "fixture_id": context.request_digest,
                "phase": "shadow",
                "operation_class": compiled.kind,
                "validation_reason": getattr(compiled, "reason", "other"),
                "result_count": 0,
                "guard_state": "ok",
                "replay_state": "ok",
                "provider_calls": 0,
            }),
        )
    except Exception:  # noqa: BLE001 - observer failures must stay isolated
        return ShadowRunResult(
            ran=True,
            status="error",
            failure_code="observer_error",
            telemetry=_telemetry({"phase": "shadow"}),
        )


def _call_in_daemon_thread(fn, *args, timeout):
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def deliver(callback):
        try:
            if not loop.is_closed():
                loop.call_soon_threadsafe(callback)
        except RuntimeError:
            pass

    def worker():
        try:
            result = fn(*args)
        except BaseException as exc:  # noqa: BLE001 - delivered to awaiting caller
            deliver(lambda exc=exc: not future.done() and future.set_exception(exc))
        else:
            deliver(lambda result=result: not future.done() and future.set_result(result))

    threading.Thread(target=worker, daemon=True, name="turn-shadow").start()
    return asyncio.wait_for(future, timeout=timeout)


async def observe_shadow_nonblocking(
    admitted_snapshot,
    current_text,
    *,
    adapter=None,
    facts=None,
    mode=None,
    timeout=0.05,
    runner=None,
) -> ShadowRunResult | None:
    """Best-effort detached observer; OFF/errors/timeouts return None."""
    if mode is None:
        mode = "shadow" if observer_enabled() else "legacy"
    if mode != "shadow":
        return None
    runner = runner or run_shadow_safely
    try:
        if asyncio.iscoroutinefunction(runner):
            return await asyncio.wait_for(
                runner(
                    admitted_snapshot,
                    current_text,
                    adapter=adapter,
                    facts=facts,
                    mode="shadow",
                ),
                timeout=timeout,
            )
        return await _call_in_daemon_thread(
            lambda: runner(
                admitted_snapshot,
                current_text,
                adapter=adapter,
                facts=facts,
                mode="shadow",
            ),
            timeout=timeout,
        )
    except Exception:  # noqa: BLE001 - observer cannot alter the primary turn
        return None
