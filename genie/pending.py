"""Scoped, versioned one-purpose conversation questions.

Browse acceptance, cart-line clarification, extra-budget approval and checkout
confirmation are distinct capabilities. Persisted legacy dictionaries never
confer authority. Revocation is limited to a chat's exact server-issued token.
"""
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, ValidationError

from . import db as d
from .cart_actions import Operation, norm
from .catalog import Restrictions, Strict
from .commerce import locked
from .intent import Intent

PENDING_TTL = 300


class PendingBase(Strict):
    version: Literal[2] = 2
    actor: str
    cart: str
    revision: int = Field(ge=0)
    expires_at: float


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


class LineOption(Strict):
    line_id: str
    dish_id: str
    name: str


class QuantityQuestion(PendingBase):
    kind: Literal["quantity_line"] = "quantity_line"
    lines: list[LineOption] = Field(min_length=2, max_length=100)
    operation: Literal[Operation.SET_TOTAL, Operation.MULTIPLY, Operation.INCREMENT]
    quantity: int = Field(ge=1, le=100)


class SwapQuestion(PendingBase):
    kind: Literal["swap_line"] = "swap_line"
    lines: list[LineOption] = Field(min_length=2, max_length=100)
    text: str = Field(max_length=800)
    intent: Intent


PendingQuestion = Annotated[
    BudgetQuestion | CheckoutFirst | CheckoutSecond | ReadOffer | QuantityQuestion | SwapQuestion,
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


def revoke_chat_capability(db, user, cart_id, raw_pending, *, cart=None):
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
        if not isinstance(token, str) or not 1 <= len(token) <= 150:
            return
        cart = cart or locked(db, user, cid)
        if cart.id != cid or cart.owner != user.id:
            return
        quote = db.scalar(
            d.select(d.Preview).where(
                d.Preview.id == d.digest(token), d.Preview.cart == cid,
                d.Preview.owner == user.id,
            ).with_for_update()
        )
        if quote and quote.stage in {"first", "second"}:
            quote.stage = "stale"
    elif kind in {"budget_challenge", "budget"}:
        token = args.get("budget_approval")
        if not isinstance(token, str) or not 1 <= len(token) <= 150:
            return
        cart = cart or locked(db, user, cid)
        if (
            cart.id == cid and cart.owner == user.id and isinstance(cart.challenge, dict)
            and cart.challenge.get("key") == d.digest(token)
        ):
            cart.challenge = {}


def checkout_capability_current(db, question):
    """A checkout token must belong to the exact scoped and displayed quote.

    Commerce validates the cart snapshot and redemption again under lock;
    this precondition prevents malformed chat state from redeeming another
    cart's otherwise valid token belonging to the same actor.
    """
    quote = db.scalar(d.select(d.Preview).where(
        d.Preview.id == d.digest(question.confirmation_id),
        d.Preview.owner == question.actor, d.Preview.cart == question.cart,
    ))
    if not quote or quote.expires is None or quote.expires <= d.now() or not isinstance(quote.snapshot, dict):
        return False
    snapshot = quote.snapshot.get("cart")
    if not isinstance(snapshot, dict) or (snapshot.get("revision"), snapshot.get("total")) != (
        question.revision, question.total
    ):
        return False
    if isinstance(question, CheckoutFirst):
        return quote.stage == "first"
    return quote.stage == "second" and quote.second == d.digest(question.second_confirmation_id)


def budget_capability_current(db, question):
    cart = db.get(d.Cart, question.cart)
    if not cart or cart.owner != question.actor or cart.revision != question.revision:
        return False
    check = cart.challenge
    args = question.args
    expected = [
        args.operation, args.line_id, args.dish_id, args.quantity, args.shared,
        question.total, question.revision,
    ]
    return bool(
        isinstance(check, dict) and check.get("key") == d.digest(args.budget_approval)
        and isinstance(check.get("for"), list) and check["for"][:7] == expected
        and check.get("until", 0) > d.now()
    )
