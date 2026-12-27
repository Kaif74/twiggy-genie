"""Scoped, versioned one-purpose conversation questions.

Browse acceptance, cart-line clarification, extra-budget approval and checkout
confirmation are distinct capabilities. Persisted legacy dictionaries never
confer authority. Revocation is limited to a chat's exact server-issued token.
"""
import re
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from . import db as d
from .browse import BrowseTask
from .cart_actions import Operation, norm
from .catalog import Restrictions, Strict
from .commerce import locked
from .history_epoch import capability_epoch_current
from .intent import Intent

PENDING_TTL = 300


class PendingBase(Strict):
    version: Literal[2] = 2
    actor: str
    cart: str
    revision: int = Field(ge=0)
    expires_at: float


class LiteralLimitTurn(Strict):
    """An admitted exact user statement, never a model proposal."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    request: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload: str = Field(pattern=r"^[0-9a-f]{64}$")
    turn: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=800)


class LiteralLimitQuestion(PendingBase):
    """OFF-mode budget clarification, deliberately not an approval question.

    The authoritative request/proof and literal fields are checked again on
    consumption. Stored money/operation claims alone grant no cart authority.
    """
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    kind: Literal["literal_order_limit"] = "literal_order_limit"
    scope_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    generation: int = Field(ge=1)
    issued_at: float
    requested_field: Literal["scope", "amount"]
    origin: LiteralLimitTurn
    scope_answer: LiteralLimitTurn | None = None

    @model_validator(mode="after")
    def check_scope(self):
        if self.cart != self.actor:
            raise ValueError("Literal limit clarification requires personal scope.")
        if not self.issued_at < self.expires_at <= self.issued_at + PENDING_TTL:
            raise ValueError("Invalid literal limit question expiry.")
        if self.scope_answer is not None and (
            self.requested_field != "amount"
            or self.scope_answer.turn != self.origin.turn + 1
            or self.scope_answer.request == self.origin.request
        ):
            raise ValueError("Invalid literal limit question lineage.")
        return self


class CartEdit(Strict):
    operation: Literal["add", "set", "swap", "remove"] = "add"
    dish_id: str | None = None
    line_id: str | None = None
    quantity: int = Field(default=1, strict=True, ge=1, le=100)
    expected_revision: int | None = Field(default=None, ge=0)
    cart_id: str | None = None
    shared: bool = False
    constraints: Restrictions | None = None
    budget_approval: str


class BudgetQuestion(PendingBase):
    kind: Literal["budget_challenge"] = "budget_challenge"
    args: CartEdit
    total: int = Field(ge=0)
    limit: int = Field(ge=0)


class CheckoutFirst(PendingBase):
    kind: Literal["checkout_first"] = "checkout_first"
    confirmation_id: str
    total: int = Field(ge=0)


class CheckoutSecond(PendingBase):
    kind: Literal["checkout_second"] = "checkout_second"
    confirmation_id: str
    second_confirmation_id: str
    total: int = Field(ge=0)


class ReadOffer(PendingBase):
    kind: Literal["read_offer"] = "read_offer"
    purpose: Literal["browse", "additional"]
    limit: int | None = Field(default=None, ge=0)
    available: int | None = Field(default=None, ge=0)
    browse_spend: int | None = Field(default=None, ge=0)
    quantity: int = Field(default=1, ge=1, le=100)
    allow_other_dish: bool = False
    query: str = Field(default="", max_length=90)
    cuisine: str = Field(default="", max_length=40)
    restaurant: str = Field(default="", max_length=80)
    min_spice: int | None = Field(default=None, ge=0, le=5)
    max_spice: int | None = Field(default=None, ge=0, le=5)
    # Snapshot read-only task constraints when the offer is issued. This is
    # not an approval and cannot grant or revoke any checkout capability.
    browse_task: BrowseTask | None = None


class LineOption(Strict):
    line_id: str
    dish_id: str
    name: str


class QuantityQuestion(PendingBase):
    kind: Literal["quantity_line"] = "quantity_line"
    lines: list[LineOption] = Field(min_length=2, max_length=100)
    operation: Literal[Operation.SET_TOTAL, Operation.MULTIPLY, Operation.INCREMENT]
    quantity: int = Field(ge=1, le=100)


class CardChoiceProof(Strict):
    """Exact current server result at issuance; never a new display token."""
    id: str = Field(min_length=1, max_length=128)
    options: tuple[Annotated[str, Field(pattern=r"^D\d{4}$")], ...] = Field(min_length=2, max_length=3)
    generation: int = Field(ge=0)
    origin_revision: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    quantity: int = Field(ge=1, le=100, strict=True)
    spend: int | None = Field(default=None, ge=0)
    frame: BrowseTask
    expires: float
    personalization_epoch: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _valid_proof(self):
        if len(set(self.options)) != len(self.options):
            raise ValueError("Card IDs must be distinct.")
        if self.frame.quantity != self.quantity or self.frame.spend != self.spend:
            raise ValueError("Card filter/count proof does not match.")
        return self


class CardChoiceQuestion(PendingBase):
    kind: Literal["card_choice"] = "card_choice"
    view_scope_hash: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    issue_revision: int = Field(ge=0)
    quantity: int = Field(ge=1, le=100, strict=True)
    proof: CardChoiceProof

    @model_validator(mode="after")
    def _bound_origin(self):
        if (
            self.generation != self.proof.generation
            or self.revision != self.proof.cart_revision
            or self.issue_revision != self.proof.origin_revision + 1
            or self.expires_at > self.proof.expires
        ):
            raise ValueError("Choice question must retain only its current result proof.")
        return self


class SwapQuestion(PendingBase):
    kind: Literal["swap_line"] = "swap_line"
    lines: list[LineOption] = Field(min_length=2, max_length=100)
    text: str = Field(max_length=800)
    intent: Intent


class ReplacementQuestion(PendingBase):
    """A line or replacement choice, never a checkout or Add capability."""
    kind: Literal["swap_replacement"] = "swap_replacement"
    stage: Literal["line", "dish"]
    lines: list[LineOption] = Field(min_length=1, max_length=100)
    replacement: str = Field(min_length=1, max_length=160)
    candidates: list[str] = Field(default_factory=list, max_length=100)


PendingQuestion = Annotated[
    BudgetQuestion | CheckoutFirst | CheckoutSecond | ReadOffer | QuantityQuestion | CardChoiceQuestion | SwapQuestion | ReplacementQuestion,
    Field(discriminator="kind"),
]
_adapter = TypeAdapter(PendingQuestion)


def load_pending(raw, actor, cart):
    if not isinstance(raw, dict) or raw.get("version") != 2:
        return None
    try:
        question = _adapter.validate_python(raw)
    except ValidationError:
        return None
    if (question.actor, question.cart) != (actor, cart):
        return None
    if isinstance(question, BudgetQuestion) and (
        (question.args.cart_id or actor) != cart
        or question.args.expected_revision != question.revision
    ):
        return None
    if isinstance(question, ReplacementQuestion) and (
        (question.stage == "line" and question.candidates)
        or (question.stage == "dish" and (len(question.lines) != 1 or len(question.candidates) < 2))
        or len(set(question.candidates)) != len(question.candidates)
        or any(not re.fullmatch(r"D\d{4}", did) for did in question.candidates)
    ):
        return None
    if isinstance(question, ReadOffer) and question.purpose == "additional" and (
        question.limit is None or question.available is None
        or question.available > question.limit or question.quantity != 1
    ):
        return None
    return question


def scope_fields(user, cart):
    return {
        "actor": user.id, "cart": cart["cart_id"], "revision": cart["revision"],
        "expires_at": d.now() + PENDING_TTL,
    }


def line_options(lines):
    return [
        LineOption(line_id=item["line_id"], dish_id=item["dish_id"], name=item["name"])
        for item in lines if item["mine"]
    ]


def matching_line(question, text):
    answer = text.casefold().strip(" .!?,")
    for prefix in ("the ", "my "):
        answer = answer.removeprefix(prefix)
    answer = answer.removesuffix(" please")
    exact = [
        line for line in question.lines
        if norm(answer) in {norm(line.name), norm(line.dish_id)}
    ]
    if exact:
        return exact[0] if len(exact) == 1 else None
    bases = [line for line in question.lines if norm(answer) == norm(line.name.split("(")[0])]
    return bases[0] if len(bases) == 1 else None


def revoke_capability_digest(db, actor_id, cart, kind, digest):
    """Revoke an exact digest under its already locked, authorized cart.

    A receipt digest is forensic housekeeping, never redemption authority.
    An old view's token cannot invalidate a newer/direct token or any other
    cart's quote, even if a corrupted digest is supplied from storage.
    """
    if cart.owner != actor_id or not isinstance(digest, str) or len(digest) != 64:
        return
    if kind == "checkout":
        quote = db.scalar(
            d.select(d.Preview).where(
                d.Preview.id == digest, d.Preview.cart == cart.id,
                d.Preview.owner == actor_id,
            ).with_for_update()
        )
        if quote and quote.stage in {"first", "second"}:
            quote.stage = "stale"
    elif kind == "budget" and isinstance(cart.challenge, dict) and cart.challenge.get("key") == digest:
        cart.challenge = {}


def digest_scope_matches(db, actor_id, cart_id, kind, digest, chat_scope, *, require_issued=False):
    if chat_scope is None:
        return not require_issued
    scopes = set(db.scalars(
        d.select(d.ChatRequest.chat_scope)
        .join(d.ChatActionReceipt, d.ChatActionReceipt.request == d.ChatRequest.id)
        .where(
            d.ChatRequest.owner == actor_id, d.ChatRequest.cart == cart_id,
            d.ChatActionReceipt.capability_kind == kind, d.ChatActionReceipt.capability_hash == digest,
            d.ChatRequest.chat_scope.is_not(None),
        )
    ))
    # Legacy typed pending rows may predate receipt association. Never invent
    # their ownership. When exact issuance is recorded, it must belong only
    # to this view, including a quote promoted to its second stage.
    return scopes == {chat_scope} or (not require_issued and not scopes)


def revoke_chat_capability(db, user, cart_id, raw_pending, *, cart=None, chat_scope=None):
    """Revoke only the exact quote/challenge present in this authorized chat.

    Scoped matching is required even for legacy rows. Does not change cart
    revision/basket, and never invalidates newer or separately issued tokens.
    The caller may pass its already locked authorized Cart (reset path).
    """
    if not isinstance(raw_pending, dict):
        return
    cid = cart_id or user.id
    if raw_pending.get("version") == 2 and (
        raw_pending.get("actor"), raw_pending.get("cart")
    ) != (user.id, cid):
        return
    kind = raw_pending.get("kind")
    if not isinstance(kind, str):
        return
    args = raw_pending.get("args")
    if not isinstance(args, dict):
        args = {}
    if kind in {"checkout_first", "checkout_second", "preview", "second"}:
        token = raw_pending.get("confirmation_id") or args.get("confirmation_id")
        capability_kind = "checkout"
    elif kind in {"budget_challenge", "budget"}:
        token = args.get("budget_approval")
        capability_kind = "budget"
    else:
        return
    if not isinstance(token, str) or not 1 <= len(token) <= 150:
        return
    cart = cart or locked(db, user, cid)
    digest = d.digest(token)
    if cart.id == cid and digest_scope_matches(db, user.id, cid, capability_kind, digest, chat_scope):
        revoke_capability_digest(db, user.id, cart, capability_kind, digest)


def checkout_capability_current(db, question, *, chat_scope=None, require_issued_scope=False):
    """A checkout token must belong to the exact scoped and displayed quote.

    Commerce validates the cart snapshot and redemption again under lock;
    this precondition prevents malformed chat state from redeeming another
    cart's otherwise valid token belonging to the same actor.
    """
    digest = d.digest(question.confirmation_id)
    if not digest_scope_matches(
        db, question.actor, question.cart, "checkout", digest, chat_scope,
        require_issued=require_issued_scope,
    ):
        return False
    if require_issued_scope:
        # Additional language is authorized only against the immediately
        # preceding completed visible reply in this generation. An
        # interrupted/older/tampered pending row cannot launder a receipt
        # from a historical preview or a previous second-stage challenge.
        chat = db.get(d.Chat, chat_scope)
        if chat is None:
            return False
        operation, outcome = ("preview", "OK") if isinstance(question, CheckoutFirst) else (
            "place", "SECOND_CONFIRMATION_REQUIRED",
        )
        issued = db.scalar(d.select(d.ChatActionReceipt.id).join(
            d.ChatRequest, d.ChatActionReceipt.request == d.ChatRequest.id,
        ).where(
            d.ChatRequest.owner == question.actor,
            d.ChatRequest.cart == question.cart,
            d.ChatRequest.chat_scope == chat_scope,
            d.ChatRequest.generation == chat.generation,
            d.ChatRequest.revision == chat.revision - 1,
            d.ChatRequest.cart_revision == question.revision,
            d.ChatRequest.status == "done",
            d.ChatActionReceipt.operation == operation,
            d.ChatActionReceipt.outcome == outcome,
            d.ChatActionReceipt.capability_kind == "checkout",
            d.ChatActionReceipt.capability_hash == digest,
        ).limit(1))
        if issued is None:
            return False
    quote = db.scalar(d.select(d.Preview).where(
        d.Preview.id == digest,
        d.Preview.owner == question.actor, d.Preview.cart == question.cart,
    ))
    if not quote or quote.expires is None or quote.expires <= d.now() or not isinstance(quote.snapshot, dict):
        return False
    prefs = db.scalar(d.select(d.User.preferences).where(d.User.id == question.actor))
    if not capability_epoch_current(quote.snapshot, question.actor, prefs):
        return False
    snapshot = quote.snapshot.get("cart")
    if not isinstance(snapshot, dict) or (snapshot.get("revision"), snapshot.get("total")) != (
        question.revision, question.total
    ):
        return False
    if isinstance(question, CheckoutFirst):
        return quote.stage == "first"
    return quote.stage == "second" and quote.second == d.digest(question.second_confirmation_id)


def budget_capability_current(db, question, *, chat_scope=None):
    cart = db.get(d.Cart, question.cart)
    if not cart or cart.owner != question.actor or cart.revision != question.revision:
        return False
    check = cart.challenge
    args = question.args
    if not digest_scope_matches(db, question.actor, question.cart, "budget", d.digest(args.budget_approval), chat_scope):
        return False
    expected = [
        args.operation, args.line_id, args.dish_id, args.quantity, args.shared,
        question.total, question.revision,
    ]
    return bool(
        isinstance(check, dict) and check.get("key") == d.digest(args.budget_approval)
        and capability_epoch_current(check, question.actor, db.scalar(d.select(d.User.preferences).where(d.User.id == question.actor)))
        and isinstance(check.get("for"), list) and check["for"][:7] == expected
        and check.get("until", 0) > d.now()
    )
