"""Owner-scoped, database-backed chat idempotency and execution fencing.

The cart row serializes scope admission, reset, each side effect and completion;
the conversation/request rows are locked beneath it. No reservation transaction
spans a model call. Every side effect is fenced and its receipt commits in the
same transaction. Failed/interrupted requests never execute again, even if
their final streamed answer was lost. The client must reconcile current state.
"""

import json
from contextvars import ContextVar
from dataclasses import dataclass

from sqlalchemy import func, select, update

from . import commerce as co
from . import db as d
from .catalog import catalogue
from .history_epoch import CAPABILITY_EPOCH, memory_epoch, memory_epoch_matches
from .pending import (
    BudgetQuestion,
    CheckoutFirst,
    CheckoutSecond,
    budget_capability_current,
    checkout_capability_current,
    load_pending,
    revoke_capability_digest,
    revoke_chat_capability,
)

LEASE_SECONDS = 90
REPLY_SECONDS = 86400
# Internal HTTP transport conveys only a random, scoped per-turn capability,
# never the user-provided client request ID as a write authorization.
HEADER = "X-Twiggy-Chat-Lease"
lease_header = ContextVar("chat_lease_header", default="")


@dataclass(frozen=True)
class Admission:
    owner: str
    cart: str
    key: str
    request: str
    revision: int
    generation: int
    lease: str
    memory: dict
    view_id: str | None = None
    selection: dict | None = None
    cart_revision: int = 0
    payload_fingerprint: str = ""
    memory_enabled: bool = False
    memory_epoch: int | None = None
    profile_version: int | None = None


def hash_object(value):
    return d.digest(json.dumps(value, sort_keys=True, separators=(",", ":")))


def request_key(actor, cid, request_id):
    return hash_object([actor, cid, request_id])


def scope_key(actor, cid, view_id=None):
    # Preserve the existing personal-chat key while canonicalizing explicit
    # personal ID and absent ID. Scope authorization precedes every lookup.
    if view_id is not None:
        return hash_object(["visible-chat", actor, cid, view_id])
    return d.digest(actor + "|" + str(None if cid == actor else cid))


def locked_scope(db, user, cart_id):
    if cart_id == "":
        raise d.Problem("INVALID", "Specify a valid cart.", 422)
    return co.locked(db, user, cart_id)


def require_token(db, raw, owner):
    # Serialize a chat's authenticated side effect against logout/revocation.
    # This runs after locking the cart, not before it. Ordinary external MCP
    # and REST requests retain their existing authentication contract.
    token = db.scalar(
        select(d.Token).where(d.Token.id == d.digest(raw or ""))
        .with_for_update().execution_options(populate_existing=True)
    )
    if not token or token.owner != owner or token.expires <= d.now():
        raise d.Problem("UNAUTHORIZED", "Sign in again.", 401)


def recovery(db, record):
    committed = db.scalar(
        select(func.count()).select_from(d.ChatActionReceipt).where(
            d.ChatActionReceipt.request == record.id
        )
    )
    return d.Problem(
        "CHAT_RECOVERY_REQUIRED",
        "This request did not finish. Check your cart or orders before sending a new action.",
        actions_recorded=committed,
    )


def discard_visible_reply(db, chat):
    if chat.last_id:
        previous = db.get(d.ChatRequest, chat.last_id)
        if previous and previous.chat_scope == chat.id:
            previous.reply = None
            previous.reply_expires = None
    chat.last_id = None


def revoke_issued(db, chat, cart, record, retain=None):
    """Dispose of only capabilities issued by this cart/actor/generation.

    The caller owns the cart lock and the matching active/last request of
    this view. Receipt association survives a graph exception or dead process
    before pending memory is written. It never grants redemption authority.
    """
    if not record or (
        record.owner != chat.owner or record.cart != cart.id or record.chat_scope != chat.id
        or record.generation != chat.generation or record.revision > chat.revision
        or record.id not in (chat.active_request, chat.last_id)
    ):
        return
    for kind, digest in db.execute(select(
        d.ChatActionReceipt.capability_kind, d.ChatActionReceipt.capability_hash,
    ).where(d.ChatActionReceipt.request == record.id, d.ChatActionReceipt.capability_hash.is_not(None))):
        if (kind, digest) != retain:
            revoke_capability_digest(db, record.owner, cart, kind, digest)


def retained_capability(db, record, cart, memory, reply):
    """Only a validated, actually presented typed question can retain a token."""
    question = load_pending(memory.get("pending"), record.owner, cart.id)
    if not question or question.expires_at <= d.now():
        return None
    kind = reply.get("kind")
    if ((kind == "preview" and isinstance(question, CheckoutFirst))
        or (kind == "second" and isinstance(question, CheckoutSecond))) and checkout_capability_current(db, question, chat_scope=record.chat_scope):
        return "checkout", d.digest(question.confirmation_id)
    if kind == "budget" and isinstance(question, BudgetQuestion) and budget_capability_current(db, question, chat_scope=record.chat_scope):
        return "budget", d.digest(question.args.budget_approval)
    return None


def abandon(db, chat, cart):
    # Reset, lease expiry and failed completion are housekeeping for the
    # exact durable chat scope. Its already-locked cart grants no authority
    # over other views' newer quotes or independently issued capabilities.
    actor = db.get(d.User, chat.owner)
    if actor:
        revoke_chat_capability(db, actor, cart.id, chat.state.get("pending"), cart=cart, chat_scope=chat.id)
    # An interrupted graph may have created a quote/challenge before it
    # had the chance to save typed pending memory. Also consult the durable
    # receipts, including the last completed request if reset is explicit.
    if chat.last_id and chat.last_id != chat.active_request:
        revoke_issued(db, chat, cart, db.get(d.ChatRequest, chat.last_id))
    if chat.active_request:
        record = db.get(d.ChatRequest, chat.active_request)
        revoke_issued(db, chat, cart, record)
        if record and record.status == "running" and (
            record.chat_scope in (None, chat.id) and record.owner == chat.owner and record.cart == cart.id
            and record.generation == chat.generation and record.revision == chat.revision
        ):
            record.status = "interrupted"
            record.lease = None
    chat.active_request = None
    chat.busy = 0
    # The uncommitted graph may have consumed pending approvals or changed
    # the cart. Discard old transient authority; durable cart policy survives.
    chat.state = {}
    discard_visible_reply(db, chat)
    chat.reply = {}


def cached(db, chat, record, c):
    if record.chat_scope != chat.id or record.generation != chat.generation or record.status == "expired":
        raise d.Problem("CHAT_STALE", "This request belongs to an earlier chat. Review current state.")
    if record.status == "rejected":
        if record.reply and record.reply_expires and record.reply_expires > d.now():
            raise d.Problem(record.reply["code"], record.reply["message"], record.reply["status"])
        raise d.Problem("CHAT_STALE", "This rejected request has expired. Ask for fresh suggestions.")
    if record.status == "running":
        if chat.active_request == record.id and chat.busy > d.now():
            raise d.Problem("BUSY", "Finish the previous message first.")
        raise recovery(db, record)
    if record.status != "done":
        raise recovery(db, record)
    if not record.reply_expires or record.reply_expires <= d.now() or record.reply is None:
        raise d.Problem("CHAT_STALE", "This request's saved reply has expired. Review current state.")
    # A completed old request must not re-execute or revive hidden choices,
    # declines, or quotes. If newer state exists, require fresh reconciliation
    # rather than delivering obsolete cards into a current conversation.
    if record.revision != chat.revision or record.cart_revision != c.revision:
        raise d.Problem("CHAT_STALE", "A newer message or cart update exists. Review current state.")
    epoch = chat.state.get("reply_personalization_epoch")
    if epoch is not None:
        preferences = db.scalar(select(d.User.preferences).where(d.User.id == record.owner))
        if not memory_epoch_matches(preferences, epoch):
            raise d.Problem("CHAT_STALE", "Preference memory changed. Ask for fresh options.")
    kind = record.reply.get("kind")
    pending = load_pending(chat.state.get("pending"), record.owner, c.id)
    if kind in ("preview", "second"):
        expected = CheckoutFirst if kind == "preview" else CheckoutSecond
        if not isinstance(pending, expected) or pending.expires_at <= d.now() or not checkout_capability_current(db, pending, chat_scope=record.chat_scope):
            raise d.Problem("CHAT_STALE", "This preview is no longer current. Review your cart.")
    if kind == "options" and record.reply.get("result_set"):
        shown = chat.state.get("result_set") or {}
        if shown.get("id") != record.reply["result_set"]["id"] or shown.get("expires", 0) <= d.now():
            raise d.Problem("CHAT_STALE", "These options have expired. Ask for fresh suggestions.")
    if kind == "budget" and (
        not isinstance(pending, BudgetQuestion) or pending.expires_at <= d.now()
        or not budget_capability_current(db, pending, chat_scope=record.chat_scope)
    ):
        raise d.Problem("CHAT_STALE", "This budget offer is no longer current. Review your cart.")
    return record.reply


def validate_selection(db, user, chat, c, text, selection):
    if selection is None:
        return None
    did = selection["dish_id"]
    expected = ("shared " if selection["shared"] else "add ") + did
    if text.strip().casefold() != expected.casefold():
        return d.Problem("INVALID_SELECTION", "The selected dish does not match the requested action.", 422)
    if selection["result_set_id"] is None:
        return None  # Deliberate exact menu choice, not a prior chat card.
    shown = chat.state.get("result_set") or {}
    epoch = shown.get("personalization_epoch")
    if epoch is not None:
        preferences = db.scalar(select(d.User.preferences).where(d.User.id == user.id))
        if not memory_epoch_matches(preferences, epoch):
            return d.Problem("STALE_SELECTION", "Preference memory changed. Ask for fresh options.")
    if (
        shown.get("id") != selection["result_set_id"]
        or shown.get("generation") != chat.generation
        or shown.get("cart_revision") != c.revision
        or shown.get("expires", 0) <= d.now()
        or did not in shown.get("options", [])
    ):
        return d.Problem("STALE_SELECTION", "These options are no longer current. Ask for fresh suggestions.")
    return None


def reserve(raw, expected_user, text, request_id, cart_id, view_id=None, selection=None):
    # Separate committed expiration cleanup from raising conflict/recovery.
    # The scope transaction locks cart then chat; creation of either row for
    # a single actor/cart is serialized by the existing cart row.
    with d.transaction() as db:
        user = d.identify(db, raw)
        if user.id != expected_user.id:
            raise d.Problem("ACCOUNT_CHANGED", "Your account changed. Refresh this page.")
        c = locked_scope(db, user, cart_id)
        require_token(db, raw, user.id)
        key = scope_key(user.id, c.id, view_id)
        chat = db.get(d.Chat, key)
        if not chat:
            chat = d.Chat(id=key, owner=user.id, state={}, busy=0, revision=0, generation=1)
            db.add(chat)
            db.flush()
        if chat.active_request and chat.busy <= d.now():
            abandon(db, chat, c)
        # Reply data is bounded; the identifier/hash tombstone is not erased by
        # reset or expiry, since an arbitrary old client ID otherwise executes as new.
        db.execute(
            update(d.ChatRequest)
            .where(
                d.ChatRequest.owner == user.id,
                d.ChatRequest.cart == c.id,
                d.ChatRequest.reply_expires <= d.now(),
            )
            .values(reply=None, reply_expires=None)
        )
        rid = request_key(user.id, c.id, request_id)
        payload = hash_object([text, c.id] if view_id is None and selection is None else [text, c.id, view_id, selection])
        record = db.get(d.ChatRequest, rid)
        if record:
            # Return the error out of the transaction so expiry cleanup and
            # interrupted-state transitions above actually commit.
            if record.payload_hash not in (payload, "legacy-unavailable"):
                return d.Problem("REQUEST_ID_CONFLICT", "This request ID was already used with different text.")
            try:
                return cached(db, chat, record, c)
            except d.Problem as exc:
                return exc
        if chat.busy > d.now():
            return d.Problem("BUSY", "Finish the previous message first.")
        raw_lease = d.uid()
        if problem := validate_selection(db, user, chat, c, text, selection):
            # A rejected selection is still a received payload. Bind its ID
            # without admitting a graph, advancing the visible revision or
            # discarding another valid result. Never repurpose it later.
            db.add(d.ChatRequest(
                id=rid, owner=user.id, cart=c.id, chat_scope=key, payload_hash=payload,
                generation=chat.generation, revision=chat.revision,
                status="rejected", cart_revision=c.revision,
                reply={"code": problem.body["code"], "message": problem.body["message"], "status": problem.status},
                reply_expires=d.now() + REPLY_SECONDS,
            ))
            return problem
        # A new turn supersedes this visible scope, not other tabs.
        discard_visible_reply(db, chat)
        chat.busy = d.now() + LEASE_SECONDS
        chat.revision += 1
        chat.active_request = rid
        db.add(
            d.ChatRequest(
                id=rid, owner=user.id, cart=c.id, chat_scope=key, payload_hash=payload,
                generation=chat.generation, revision=chat.revision,
                lease=d.digest(raw_lease), status="running", cart_revision=c.revision,
            )
        )
        preferences = user.preferences if isinstance(user.preferences, dict) else {}
        enabled = preferences.get("enabled") is True
        return Admission(
            user.id, c.id, key, rid, chat.revision, chat.generation,
            raw_lease, dict(chat.state), view_id, selection, c.revision,
            payload, enabled, memory_epoch(preferences) if enabled else None,
            getattr(user, "version", None),
        )


def reset(db, user, cart_id, raw, view_id=None):
    c = locked_scope(db, user, cart_id)
    require_token(db, raw, user.id)
    key = scope_key(user.id, c.id, view_id)
    chat = db.get(d.Chat, key)
    if not chat:
        return
    if chat.busy > d.now():
        raise d.Problem("BUSY", "Wait for the previous reply.")
    abandon(db, chat, c)
    chat.generation += 1
    chat.revision += 1



def owns(chat, record, raw_lease):
    return (
        chat is not None and record is not None
        and record.status == "running" and record.lease == d.digest(raw_lease)
        and chat.active_request == record.id and chat.id == record.chat_scope and chat.owner == record.owner
        and chat.generation == record.generation
        and chat.revision == record.revision
        and chat.busy > d.now()
    )


def guard(db, user, raw_lease, fn=None, args=None, *, raw):
    # Lookup lease to determine its scope, then take the cart lock BEFORE
    # rereading the request and the current chat. Never trust a header alone.
    rid, cid = db.execute(
        select(d.ChatRequest.id, d.ChatRequest.cart).where(
            d.ChatRequest.lease == d.digest(raw_lease), d.ChatRequest.owner == user.id
        )
    ).first() or (None, None)
    if rid is None:
        raise d.Problem("CHAT_STALE", "This chat request is no longer active.")
    c = locked_scope(db, user, cid)
    require_token(db, raw, user.id)
    record = db.get(d.ChatRequest, rid, populate_existing=True)
    chat = db.get(d.Chat, record.chat_scope, populate_existing=True) if record and record.chat_scope else None
    if not owns(chat, record, raw_lease) or record.cart_revision != c.revision:
        raise d.Problem("CHAT_STALE", "This chat request is no longer active.")
    if chat.state.get("active_history_request") == record.id:
        epoch = chat.state.get("active_history_epoch")
        people = co.members(db, c)
        if user.id not in people or not memory_epoch_matches(people[user.id].preferences, epoch):
            raise d.Problem("CHAT_STALE", "Preference memory changed. Ask for fresh options.")
    args = args or {}
    if fn in (co.change, co.preview, co.cart) and (args.get("cart_id") or user.id) != cid:
        raise d.Problem("CHAT_STALE", "This chat request belongs to a different cart.")
    if fn is catalogue and args.get("cart_id") != cid:
        # The combined effective-policy catalogue acquires its own cart lock.
        # Internal chat reads must remain bound to this exact admitted cart,
        # not bypass policy or take a second cart's lock in reverse order.
        raise d.Problem("CHAT_STALE", "This chat search belongs to a different cart.")
    if fn is co.place:
        quoted_cart = db.scalar(
            select(d.Preview.cart).where(
                d.Preview.id == d.digest(args["confirmation_id"]), d.Preview.owner == user.id
            )
        )
        if quoted_cart != c.id:
            raise d.Problem("CHAT_STALE", "This approval belongs to a different cart.")
    return record


def bind_history_epoch(admission, raw, epoch):
    """Fence this precise authorized actor/cart/view before personalized writes."""
    with d.transaction() as db:
        user = d.identify(db, raw)
        record = guard(db, user, admission.lease, raw=raw)
        if record.chat_scope != admission.key:
            raise d.Problem("CHAT_STALE", "This chat request belongs to an earlier view.")
        people = co.members(db, db.get(d.Cart, record.cart))
        if user.id not in people or not memory_epoch_matches(people[user.id].preferences, epoch):
            raise d.Problem("CHAT_STALE", "Preference memory changed. Ask for fresh options.")
        chat = db.get(d.Chat, admission.key, populate_existing=True)
        chat.state = {**chat.state, "active_history_request": record.id, "active_history_epoch": epoch}


def before_action(db, record, operation, args):
    # Chat currently authorizes at most one identical action per turn. An
    # accidental repeated internal call with exactly the same typed payload
    # is recovery, not another user authorization.
    payload = hash_object(args)
    key = hash_object([record.id, operation, payload])
    if db.get(d.ChatActionReceipt, key):
        raise recovery(db, record)
    return key, payload


def after_action(db, record, operation, marker, outcome="OK", *, capability=None):
    key, payload = marker
    record.cart_revision = db.get(d.Cart, record.cart).revision
    kind, raw_token = capability or (None, None)
    if raw_token:
        chat = db.get(d.Chat, record.chat_scope)
        if chat and chat.state.get("active_history_request") == record.id:
            epoch = chat.state.get("active_history_epoch")
            proof = {"actor": record.owner, "epoch": epoch}
            digest = d.digest(raw_token)
            if kind == "checkout":
                db.flush()
                quote = db.get(d.Preview, digest)
                if quote and (quote.owner, quote.cart) == (record.owner, record.cart):
                    quote.snapshot = {**quote.snapshot, CAPABILITY_EPOCH: proof}
            elif kind == "budget":
                cart = db.get(d.Cart, record.cart)
                if cart.owner == record.owner and cart.challenge.get("key") == digest:
                    cart.challenge = {**cart.challenge, CAPABILITY_EPOCH: proof}
    db.add(
        d.ChatActionReceipt(
            id=key, request=record.id, operation=operation,
            payload_hash=payload, outcome=outcome,
            capability_kind=kind, capability_hash=d.digest(raw_token) if raw_token else None,
        )
    )


def scrub(reply):
    # Visible output only, never raw confirmation/allowance IDs or full
    # address, bearer, or prompt. Keep None fields for API replay compatibility.
    if isinstance(reply, dict):
        forbidden = {
            "confirmation_id", "second_confirmation_id", "budget_challenge",
            "token", "address", "password", "authorization",
        }
        return {
            k: (None if k.lower() in forbidden else scrub(v))
            for k, v in reply.items()
        }
    if isinstance(reply, list):
        return [scrub(v) for v in reply]
    return reply


def complete(admission, memory, reply, raw):
    with d.transaction() as db:
        # No model or stream work under this lock. Do not rely on a revision
        # that could be reused after reset/recreation: check generation AND lease.
        c = db.scalar(
            select(d.Cart).where(d.Cart.id == admission.cart).with_for_update()
        )
        if not c:
            return False
        chat = db.get(d.Chat, admission.key)
        record = db.get(d.ChatRequest, admission.request)
        if not owns(chat, record, admission.lease) or record.owner != admission.owner or record.cart != c.id:
            if chat and chat.active_request == admission.request and record and record.status == "running":
                abandon(db, chat, c)
            return False
        try:
            require_token(db, raw, admission.owner)
        except d.Problem:
            abandon(db, chat, c)
            return False
        if record.cart_revision != c.revision:
            abandon(db, chat, c)
            return False
        epoch = memory.get("reply_personalization_epoch")
        if epoch is not None:
            people = co.members(db, c)
            if admission.owner not in people or not memory_epoch_matches(people[admission.owner].preferences, epoch):
                abandon(db, chat, c)
                return False
        if reply is None:
            abandon(db, chat, c)
        else:
            # Even a normally returning graph must not leave newly issued
            # authority behind unless its final reply presents the matching,
            # still-current typed question. This is the same owned cart lock
            # used to create the capability receipt.
            retain = retained_capability(db, record, c, memory, reply)
            revoke_issued(db, chat, c, record, retain)
            chat.state = memory
            chat.busy = 0
            chat.active_request = None
            # last_id now points at the hashed ledger ID for this visible
            # scope. No other tab's response is invalidated by a read-only turn.
            chat.last_id = record.id
            record.status = "done"
            record.reply = scrub(reply)
            record.reply_expires = d.now() + REPLY_SECONDS
            record.cart_revision = c.revision
            record.lease = None
        return True


def delivery(raw, expected_user, request_id, cart_id, view_id=None):
    """Revalidate completion at delivery, not merely at graph finish.

    Independent HTTP streams can still arrive out of order; the browser must
    ignore old request/scope envelopes. The server never intentionally emits
    an obsolete final payload after a newer state already committed.
    """
    with d.transaction() as db:
        user = d.identify(db, raw)
        if user.id != expected_user.id:
            raise d.Problem("ACCOUNT_CHANGED", "Your account changed. Refresh this page.")
        c = locked_scope(db, user, cart_id)
        require_token(db, raw, user.id)
        chat = db.get(d.Chat, scope_key(user.id, c.id, view_id))
        record = db.get(d.ChatRequest, request_key(user.id, c.id, request_id))
        if not chat or not record:
            raise d.Problem("CHAT_STALE", "This request is no longer current. Review current state.")
        cached(db, chat, record, c)
        return {"request_id": request_id, "generation": record.generation, "revision": record.revision}
