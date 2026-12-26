"""P6 pure read-only activation gate and lossless legacy browse bridge.

Default mode is legacy/OFF. This module only maps validated read plans,
clarifications, acknowledgements and nonfinancial declines into typed inert
commands; it never writes, executes commerce/tools, calls providers/network,
creates capabilities or imports production DB/agent/browse modules.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from genie.state_resolver import Resolution
from genie.turn_context import BrowseState, ImmutableTurnContext

ENV_MODE = "GENIE_TURN_READS"
REASON_RE = r"^[a-z][a-z0-9_]*$"


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False,
        revalidate_instances="always",
    )


def read_mode(environ=None) -> Literal["legacy", "shadow", "active"]:
    env = os.environ if environ is None else environ
    value = env.get(ENV_MODE, "legacy")
    if value == "active":
        return "active"
    if value == "shadow":
        return "shadow"
    return "legacy"


def read_activation_enabled(environ=None) -> bool:
    return read_mode(environ) == "active"


def legacy_browse_task(browse: BrowseState | None) -> dict | None:
    """Map projected browse state back to the exact legacy BrowseTask shape."""
    if browse is None:
        return None
    if not isinstance(browse, BrowseState):
        raise TypeError("A projected BrowseState is required.")
    return browse.model_dump(mode="json")


class ReadTurnCommand(StrictModel):
    kind: Literal["read_plan", "clarify", "ack", "decline", "reject"]
    reason: str = Field(min_length=1, max_length=64, pattern=REASON_RE)
    required_field: str | None = Field(
        default=None, min_length=1, max_length=40, pattern=REASON_RE
    )
    browse: BrowseState | None = None
    purpose: Literal["browse", "additional"] = "browse"
    limit: int | None = Field(default=None, ge=0, le=1_000_000)
    available: int | None = Field(default=None, ge=0, le=1_000_000)
    browse_spend: int | None = Field(default=None, ge=0, le=1_000_000)
    quantity: int | None = Field(default=None, ge=1, le=100)
    allow_other_dish: bool = False
    writes_allowed: Literal[False] = False

    @model_validator(mode="after")
    def _read_only_contract(self):
        if self.kind == "read_plan" and self.browse is None:
            raise ValueError("A read plan requires validated browse context.")
        if self.kind in ("clarify", "ack", "decline", "reject") and self.browse is not None:
            raise ValueError("Non-plan commands cannot carry browse authority.")
        return self

    def legacy_browse_task(self):
        return legacy_browse_task(self.browse)


def _reject(reason: str) -> ReadTurnCommand:
    return ReadTurnCommand(kind="reject", reason=reason)


def prepare_read_turn(resolution, context) -> ReadTurnCommand:
    """Validate a P2 resolution for read-only activation without any write."""
    if not isinstance(resolution, Resolution):
        return _reject("invalid_input")
    if not isinstance(context, ImmutableTurnContext):
        return _reject("invalid_input")
    decision = resolution.decision
    kind = decision.kind
    if kind == "would_mutate":
        return _reject("read_only_activation_rejects_mutation")
    if kind == "read_plan":
        browse = getattr(decision, "browse", None)
        if browse is not None and not isinstance(browse, BrowseState):
            return _reject("invalid_input")
        if browse is not None and (
            getattr(browse, "max_dish_rating", None) is not None
            or getattr(browse, "max_restaurant_rating", None) is not None
        ):
            return ReadTurnCommand(
                kind="clarify",
                reason="legacy_bridge_unsupported_filter",
                required_field="rating",
            )
        if browse is not None and getattr(browse, "ranking_mode", None) not in (None, "default"):
            return ReadTurnCommand(
                kind="clarify",
                reason="legacy_bridge_unsupported_filter",
                required_field="subject",
            )
        if browse is None:
            return _reject("invalid_input")
        return ReadTurnCommand(
            kind="read_plan",
            reason=decision.reason,
            browse=browse,
            purpose=getattr(decision, "purpose", "browse"),
            limit=getattr(decision, "limit", None),
            available=getattr(decision, "available", None),
            browse_spend=getattr(decision, "browse_spend", None),
            quantity=getattr(decision, "quantity", None),
            allow_other_dish=getattr(decision, "allow_other_dish", False),
        )
    if kind == "clarify":
        return ReadTurnCommand(
            kind="clarify",
            reason=decision.reason,
            required_field=getattr(decision, "required_field", None),
        )
    if kind == "reject":
        return ReadTurnCommand(kind="reject", reason=decision.reason)
    if kind == "ack":
        command_kind = "decline" if getattr(decision, "ack_kind", None) == "decline" else "ack"
        return ReadTurnCommand(kind=command_kind, reason=decision.reason)
    return _reject("unsupported_action")
