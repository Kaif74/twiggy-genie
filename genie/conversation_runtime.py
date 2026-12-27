"""Opt-in chat bridge. Provider proposals never contain commerce arguments."""

import os
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .browse import BrowseResolution, BrowseTask, resolve_browse
from .cart_actions import Operation, runtime_quantity_operation
from .intent import model_config, request_tool
from .pending import PENDING_TTL, LineOption, QuantityQuestion
from .state_resolver import resolve_state
from .turn_actions import plan_write
from .turn_compiler import compile_plan
from .turn_context import (
    MAX_MONEY,
    build_turn_context,
    is_budget_command,
    is_canonical_order_limit,
    literal_budget_claims,
)
from .turn_interpreter import decode_tool_object, interpret_turn, make_failure
from .turn_reads import prepare_read_turn
from .turn_types import InterpretationFailure, ProposedTurnV1

_PRICE = r"(?:under ₹?[1-9]\d{0,4}|[1-9]\d{0,4} ke under)"
_READ = re.compile(
    r"(?:(?:show|find|suggest|list)(?: me)? )?"
    r"(?P<topic>desserts?|sweet food|sweets|kuch meetha(?: hai kya)?|meetha|mithai|"
    r"foods?|dishes|dosa|masala dosa|idli|biryani|pizza|vada pav|paneer|burger)"
    rf"(?: {_PRICE})?"
)
_EDIT = re.compile(
    r"(?:(?:isko|ise) [1-9] kar ?do|make it (?:[1-9]|one|two|three|four)|one more|"
    r"iski quantity (?:ek|do|teen|[1-9]) kar (?:do|dena)|ek aur daa?l do)"
)
_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "ek": 1, "do": 2, "teen": 3}


# The bridge owns access to the pure turn contract. Production graph routing
# consumes this nonmutating literal boundary instead of importing it directly.
MAX_ORDER_LIMIT = MAX_MONEY


def literal_budget_route(text):
    return is_budget_command(text), *literal_budget_claims(text)


def eligible(text, memory):
    if os.getenv("GENIE_CONVERSATION_MODE") not in {"reads", "verified", "full"}:
        return None
    s = text.casefold().strip(" \n.!?,")
    frame = memory.get("browse_context")
    literal_type = isinstance(frame, dict) and frame.get("dish_type") is not None
    if os.getenv("GENIE_CONVERSATION_MODE") == "full":
        if re.fullmatch(
            r"(?:what about |how about |instead )?" + _PRICE, s
        ) and memory.get("browse_context") and not literal_type:
            return "read"
        if re.fullmatch(r"(?:isko|ise) [1-9] kar ?do", s):
            return "quantity"
    if not literal_type and (_READ.fullmatch(s) or (memory.get("browse_context") and re.fullmatch(_PRICE, s))):
        return "read"
    if os.getenv("GENIE_CONVERSATION_MODE") in {"verified", "full"}:
        if (
            s.startswith(("isko ", "ise "))
            and os.getenv("GENIE_CONVERSATION_MODE") != "full"
        ):
            return None
        if _EDIT.fullmatch(s):
            return "quantity"
        # Keep the historical, fully literal "set limit N" command on the
        # authoritative deterministic graph, even if a provider is configured
        # but unavailable. Never retry an admitted provider-backed action.
        if is_canonical_order_limit(text):
            return None
        scope, change, amount = literal_budget_claims(text)
        if (
            (is_budget_command(text) and change is not None)
            or (memory.get("limit_question") and (scope is not None or amount is not None))
        ):
            return "limit"
    return None


def route_search(frame, text, inferred, usage):
    """Combine catalogue facts and explicit constraints with a bounded model hint."""
    baseline = resolve_browse(frame, text)
    task = baseline.task
    if task and (task.excluded_dish or task.topic_status == "unavailable"):
        usage["conversation_path"] = "catalogue_constraints"
        return baseline
    if baseline.kind == "ack" or (task and task.history_mode):
        usage["conversation_path"] = "context"
        return baseline
    resolved = (
        resolve_browse(frame, text, inferred) if inferred is not None else baseline
    )
    usage["conversation_path"] = "grounded_search"
    return resolved


def presentation_language(text):
    """Ground presentation language in the current literal utterance only.

    This is never an action, quantity, budget or catalogue authority. A
    numeric-only answer does not reset an established language; an explicit
    English or Hinglish turn can switch it without another model call.
    """
    if re.search(r"[\u0904-\u0939\u0958-\u0961]", text):
        return "hi"
    if re.search(
        r"\b(?:kuchh?|meetha|mitha|mithai|hai\s+kya|ke\s+under|ke\s+andar|"
        r"isko|ise|iski|kar\s*do|karo|mujhe|chahiye|ek\s+aur|teekha|tikha|"
        r"se\s+kam|se\s+upar|se\s+neeche)\b", text, re.IGNORECASE,
    ):
        return "mixed"
    return "en" if re.search(r"\b[A-Za-z]{2,}\b", text) else "und"


class Interpretation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    operation: Literal[
        "browse", "refine", "set_total", "increment", "budget_change", "unsupported"
    ]
    subject: str = Field(max_length=40)
    value: int = Field(ge=0, le=1_000_000)

    def propose(self, request):
        """Bind the decoded fields to literal user evidence and server-owned aliases."""
        text = request.current_text
        s = text.casefold().strip(" \n.!?,")

        def ev(role="action", quote=text):
            return {"quote": quote, "role": role}

        op = self.operation
        if op in ("browse", "refine"):
            if not (
                _READ.fullmatch(s)
                if op == "browse"
                else re.fullmatch(r"(?:what about |how about |instead )?" + _PRICE, s)
            ):
                raise ValueError
            a = {"kind": op, "evidence": ev(), "patches": {}}
            if op == "browse":
                topic = _READ.fullmatch(s)["topic"]
                if self.subject == "Desserts" and re.search(
                    r"dessert|sweet|meetha|mithai", topic
                ):
                    a["subject"] = {"kind": "category", "category": "Desserts"}
                elif self.subject == "food" and topic in {"food", "foods", "dishes"}:
                    a["subject"] = {"kind": "broad_availability"}
                elif self.subject.casefold() == topic:
                    a["subject"] = {"kind": "named", "name": self.subject}
                else:
                    raise ValueError
            elif self.subject:
                raise ValueError
            price = re.search(_PRICE, s)
            if self.value != (int(re.search(r"\d+", price[0])[0]) if price else 0):
                raise ValueError
            if price:
                a["patches"]["money"] = {
                    "kind": "set",
                    "value": {"maximum": self.value, "maximum_inclusive": False},
                    "evidence": ev("money", price[0]),
                }
        elif op == "budget_change" and not self.subject:
            scope, change, amount = literal_budget_claims(text)
            if (
                all(value is None for value in (scope, change, amount))
                or self.value != (amount if amount is not None else 0)
            ):
                raise ValueError
            a = {
                "kind": op,
                "scope": scope or "unspecified",
                "change": change or "unspecified",
                "action_evidence": ev(),
            }
            if amount is not None:
                # The complete literal grammar has exactly one amount.
                # Keep its original digits/comma formatting as evidence.
                token = re.search(r"\d[\d,]*(?:\.0+)?", text)
                if token is None:
                    raise ValueError
                a.update(
                    amount={"value": amount, "currency": "INR"},
                    amount_evidence=ev("money", token[0]),
                )
        elif (
            op in ("set_total", "increment") and _EDIT.fullmatch(s) and not self.subject
        ):
            word = re.search(r"\b(?:[1-9]|one|two|three|four|ek|do|teen)\b", s)[0]
            if self.value != (int(word) if word.isdigit() else _NUMBERS[word]):
                raise ValueError
            a = {
                "kind": op,
                "target": {
                    "kind": "single_own_line",
                    "alias": "L1",
                    "evidence": ev("target"),
                },
                "action_evidence": ev(),
                "count" if op == "set_total" else "delta": {
                    "value": self.value,
                    "evidence": ev("quantity", word),
                },
            }
        else:
            raise ValueError
        return ProposedTurnV1.model_validate(
            {"schema_version": 1, "language": presentation_language(text), "acts": [a]}
        )


class BridgeDecodeError(ValueError):
    """Typed, sanitized provider decoding failure; no raw output in errors."""

    def __init__(self, failure: InterpretationFailure):
        self.failure = failure
        super().__init__(failure.code)


def decode(data):
    arguments = decode_tool_object(data, tool_name="interpret_turn")
    if isinstance(arguments, InterpretationFailure):
        raise BridgeDecodeError(arguments)
    try:
        return Interpretation.model_validate(arguments)
    except (ValidationError, TypeError, ValueError):
        raise BridgeDecodeError(make_failure("invalid_proposal")) from None


# The HTTP transport gives this strict decoder the original bytes instead of
# first calling response.json(), which would silently discard duplicate keys.
decode.requires_raw_response = True


def _failure_code(error):
    return error.failure.code if type(error) is BridgeDecodeError else None


decode.failure_code = _failure_code


async def propose(text, usage, user_id, kind):
    config = model_config()
    if not config:
        usage.update(live=False, reason="configuration")
        return None
    choices, instruction = {
        "read": (
            ["browse", "refine"],
            (
                "Food search. For browse, subject is Desserts for sweets/meetha/mithai, food for generic food/dishes, "
                "otherwise the entire literal dish. A filter alone like 'under 180' means refine with empty subject. "
                "Value is the stated price ceiling or 0 if absent."
            ),
        ),
        "quantity": (
            ["increment", "set_total"],
            (
                "Cart quantities. Empty subject. Make it N / isko N kardo / iski quantity teen kar dena = set_total "
                "(teen=3, do=2, ek=1). One more / ek aur daal do = increment by 1. Value is the count."
            ),
        ),
        "limit": (
            ["budget_change"],
            (
                "Budget clarification. Empty subject. Literal budget commands and scope/amount answers are budget_change. "
                "Value is the stated rupee amount, including an increase/decrease amount, or 0 if absent. "
                "Do not translate a relative delta into a new total."
            ),
        ),
    }[kind]
    schema = Interpretation.model_json_schema()
    schema["properties"]["operation"]["enum"] = choices + ["unsupported"]
    body = {
        "model": config["model"],
        "messages": [
            {
                "role": "system",
                "content": (
                    "Call interpret_turn exactly once. Classify only the current English, Hindi or Hinglish utterance. "
                    + instruction
                    + " Never authorize an order. Otherwise unsupported."
                ),
            },
            {"role": "user", "content": text},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "interpret_turn",
                    "parameters": schema,
                },
            }
        ],
        "tool_choice": "required",
        "temperature": 0,
        "max_tokens": 180,
    }
    return await request_tool(body, usage, user_id, config, decode)


def _quantity_line_question(context, facts, proposal, text):
    """Hold an exact verified quantity while asking for one owned line.

    A model cannot establish edit authority. Require the accepted proposal
    AND the complete literal quantity grammar to agree before persisting a
    non-mutating, current-cart clarification. Never make this a fallback from
    an invalid provider response or competing visible card.
    """
    if (
        context.visible_options or context.result_set is not None
        or context.result_issue is not None or facts["is_group"] or facts["closed"]
        or not 2 <= len(context.visible_own_lines) == len(facts["lines"]) <= 20
        or len(proposal.acts) != 1
    ):
        return None
    edit = runtime_quantity_operation(text)
    act = proposal.acts[0]
    if (
        edit is None or edit.target or edit.operation not in (Operation.SET_TOTAL, Operation.INCREMENT)
        or act.kind != edit.operation.value or act.target.kind != "single_own_line"
    ):
        return None
    amount = act.count.value if act.kind == "set_total" else act.delta.value
    if amount != edit.amount:
        return None
    facts_by_line = {item["line_id"]: item for item in facts["lines"]}
    if len(facts_by_line) != len(context.visible_own_lines):
        return None
    for line in context.visible_own_lines:
        row = facts_by_line.get(line.line_id)
        if row is None or (
            row["contributor"], row["dish_id"], row["quantity"], row["label"]
        ) != (context.actor, line.dish_id, line.quantity, line.label):
            return None
    return QuantityQuestion(
        actor=context.actor, cart=context.cart, revision=context.cart_revision,
        expires_at=context.now + PENDING_TTL,
        quantity=edit.amount, operation=edit.operation,
        lines=[
            LineOption(line_id=line.line_id, dish_id=line.dish_id, name=line.label)
            for line in context.visible_own_lines
        ],
    )


async def verified_turn(active, text, usage, user_id, kind):
    usage["conversation_path"] = "read_fallback" if kind == "read" else "edit_clarify"
    if not active.get("snapshot"):
        return None
    context = build_turn_context(active["snapshot"])
    adapter = await propose(text, usage, user_id, kind)
    if adapter is None:
        return None
    proposal = interpret_turn(text, context.minimal_context(), adapter)
    if not isinstance(proposal, ProposedTurnV1):
        return None
    resolution = resolve_state(proposal, context, text)
    if kind == "read":
        command = prepare_read_turn(resolution, context)
        if command.kind == "read_plan":
            task = BrowseTask.model_validate(command.legacy_browse_task())
            usage["conversation_path"] = "verified_read"
            return BrowseResolution(
                task.as_intent(),
                task,
                "refinement" if adapter.operation == "refine" else "new",
            )
        return None
    if (
        kind == "limit"
        and resolution.proposed_question
        and resolution.required_field in ("budget_scope", "budget_amount")
    ):
        usage["conversation_path"] = "limit_question"
        return resolution.proposed_question
    facts = active["facts"]
    if kind == "quantity" and (len(facts["lines"]) != 1 or context.visible_options):
        question = _quantity_line_question(context, facts, proposal, text)
        if question is not None:
            usage["conversation_path"] = "quantity_question"
            return question
        return None
    plan = compile_plan(resolution, context, facts)
    decision = plan_write(plan, context, facts)
    if decision.kind == "write_request" and decision.operation == (
        "set" if kind == "quantity" else "limit"
    ):
        usage["conversation_path"] = "verified_" + kind
        return decision
    return None
