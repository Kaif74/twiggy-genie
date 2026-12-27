import os
import secrets

from sqlalchemy import select, update

from .catalog import combine, eligible, normalize, open_ids, travel, violations
from .db import (
    DISH,
    REST,
    Cart,
    Line,
    Member,
    Order,
    Preview,
    Problem,
    User,
    digest,
    now,
    uid,
)
from .history_epoch import CAPABILITY_EPOCH, capability_epoch_current


def locked(db, u, cart_id=None, host=False):
    cid = cart_id or u.id
    c = db.scalar(select(Cart).where(Cart.id == cid).with_for_update())
    if not c:
        raise Problem("NOT_FOUND", "Cart unavailable.", 404)
    member = c.owner == u.id or (c.group and db.get(Member, (cid, u.id)))
    if not member:
        raise Problem("NOT_FOUND", "Cart unavailable.", 404)
    if host and c.owner != u.id:
        raise Problem("HOST", "Only the host can do that.", 403)
    return c


def members(db, c):
    ids = [c.owner] + list(db.scalars(select(Member.user).where(Member.cart == c.id)))
    users = {
        u.id: u
        for u in db.scalars(
            select(User)
            .where(User.id.in_(ids))
            .order_by(User.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    }
    return {i: users[i] for i in ids}


def invalidate(db, c):
    c.revision += 1
    c.challenge = {}
    db.execute(
        update(Preview)
        .where(Preview.cart == c.id, Preview.stage.in_(["first", "second"]))
        .values(stage="stale")
    )


def _declaration_rules(db, c, u):
    member = None if c.owner == u.id else db.get(Member, (c.id, u.id))
    return member, dict(c.rules if member is None else member.restrictions or {})


def _save_declaration_rules(db, c, member, rules):
    if member is None:
        c.rules = rules
    else:
        member.restrictions = rules
    c.extra = None
    invalidate(db, c)


def declare_chat_allergens(
    db, u, cart_id, allergens, *, unresolved=False, unknown=(), diet=None
):
    """Write only the caller's declared policy; invalidate earlier authority."""
    c = locked(db, u, cart_id)
    if c.closed:
        raise Problem("CLOSED_CART", "This cart has already been ordered.")
    member, rules = _declaration_rules(db, c, u)
    old = dict(rules)
    new = sorted(set(rules.get("allergens", [])) | set(normalize(allergens)))
    if new:
        rules["allergens"] = new
    if diet:
        rules["diet"] = combine(rules, {"diet": diet})["diet"]
    if unresolved or unknown:
        # A legacy boolean without a name cannot be removed by a named
        # correction. Retain that unresolved legacy marker separately.
        names = set(rules.get("unverified_food_names", []))
        if rules.get("unverified_food_restriction") and not names:
            names.add("previous unverified restriction")
        names.update(unknown)
        if len(names) > 32:
            # Bound per-cart text metadata without dropping the safety hold.
            names = set(sorted(names - {"additional unverified restrictions"})[:31])
            names.add("additional unverified restrictions")
        if names:
            rules["unverified_food_names"] = sorted(names)
        rules["unverified_food_restriction"] = True
    if rules != old:
        _save_declaration_rules(db, c, member, rules)


def clear_unverified_food_restriction(db, u, cart_id, label=None):
    """Retract only an exact, caller-owned unsupported declaration.

    The legacy explicit clear command is allowed for a single hold, but
    not for a multi-label hold without specifying which was entered in error.
    """
    c = locked(db, u, cart_id)
    if c.closed:
        raise Problem("CLOSED_CART", "This cart has already been ordered.")
    member, rules = _declaration_rules(db, c, u)
    names = set(rules.get("unverified_food_names", []))
    if not rules.get("unverified_food_restriction"):
        return False, []
    if label is None and len(names) > 1:
        return False, sorted(names)
    if label is not None and label not in names:
        return False, sorted(names)
    if label is None:
        names.clear()
    else:
        names.remove(label)
    if names:
        rules["unverified_food_names"] = sorted(names)
    else:
        rules.pop("unverified_food_restriction", None)
        rules.pop("unverified_food_names", None)
    _save_declaration_rules(db, c, member, rules)
    return True, sorted(names)


def rows(db, c):
    return list(db.scalars(select(Line).where(Line.cart == c.id).order_by(Line.id)))


def summarize(db, c, people, items):
    owner = people[c.owner]
    p = owner.profile
    profiles = [x.profile for x in people.values()]
    lines = []
    rules = dict(c.rules)
    unresolved = rules.get("unverified_food_restriction")
    member_diets = {}
    if c.group:
        for member_id, restriction in db.execute(
            select(Member.user, Member.restrictions).where(Member.cart == c.id)
        ):
            if restriction:
                # Allergens affect all dishes; a guest's personal diet only
                # governs their own private items and food marked shared.
                rules = combine(rules, {k: v for k, v in restriction.items() if k != "diet"})
                if restriction.get("diet"):
                    member_diets[member_id] = restriction["diet"]
                unresolved = unresolved or restriction.get("unverified_food_restriction")
    issues = ["UNVERIFIED_ALLERGEN"] if unresolved else []
    total = 0
    eta = 0
    rest = None
    opened = open_ids(db)
    for item in sorted(items, key=lambda x: x.id):
        d = DISH[item.dish]
        rid = d["restaurant_id"]
        r = REST[rid]
        if rest and rest["id"] != rid:
            issues.append("ONE_RESTAURANT")
        rest = r
        if r["city"] != p["city"]:
            issues.append("CITY")
        if rid not in opened:
            issues.append("CLOSED")
        failure = violations(d, profiles, rules, item.shared)
        if failure:
            issues.append(failure)
        person = people[item.contributor]
        if not eligible(d, person.profile["diet"]):
            issues.append("DIET")
        relevant_diets = member_diets.values() if item.shared else [member_diets.get(item.contributor)]
        if not all(eligible(d, diet) for diet in relevant_diets):
            issues.append("DIET")
        amount = item.quantity * d["price"]
        total += amount
        eta = max(eta, travel(p, r) + d["prep_minutes"])
        lines.append(
            {
                "line_id": item.id,
                "dish_id": item.dish,
                "name": d["name"],
                "quantity": item.quantity,
                "unit_price": d["price"],
                "subtotal": amount,
                "shared": item.shared,
                "contributor": person.name,
                "member_id": person.id,
                "veg_type": d["veg_type"],
            }
        )
    if eta > c.rules.get("max_eta", 10**6):
        issues.append("ETA")
    cap = min(
        c.extra if c.extra != None else p["budget"], c.rules.get("max_total", 10**9)
    )
    if total > cap:
        issues.append("BUDGET")
    return {
        "cart_id": c.id,
        "revision": c.revision,
        "items": lines,
        "restaurant": rest["name"] if rest else None,
        "group": c.group,
        "closed": c.closed,
        "members": [x.name for x in people.values()],
        "total": total,
        "budget": cap,
        "eta_minutes": eta,
        "blockers": sorted(set(issues)),
    }


def visible(summary, c, u):
    items = [
        {
            **{k: v for k, v in line.items() if k != "member_id"},
            "mine": line["member_id"] == u.id,
        }
        for line in summary["items"]
    ]
    return {**summary, "items": items, "host": c.owner == u.id}


def clear_personal_lines(db, actor, revision):
    """Called only after a same-view, revision-bound clear confirmation."""
    c = locked(db, actor, None)
    if c.group or c.closed or c.owner != actor.id or c.revision != revision:
        raise Problem("STALE", "The cart changed. Review it again.")
    items = rows(db, c)
    if not items or any(line.contributor != actor.id for line in items):
        raise Problem("STALE", "Review the current cart first.")
    for item in items:
        db.delete(item)
    c.extra = None
    invalidate(db, c)
    db.flush()
    return cart(db, actor)


def cart(db, u, cart_id=None):
    c = locked(db, u, cart_id)
    people = members(db, c)
    summary = visible(summarize(db, c, people, rows(db, c)), c, u)
    # Read the cap, effective limit and (only for its owner) the saved
    # preference under the same cart/member snapshot. Group guests must not
    # see the host's saved profile amount. These live display fields are not
    # part of the persisted checkout snapshot or approval contract.
    result = {**summary, "order_limit": c.rules.get("max_total")}
    if c.owner == u.id:
        result["owner_saved_budget"] = people[c.owner].profile["budget"]
    return result


MESSAGES = {
    "ALLERGEN": "This item conflicts with an allergy or ingredient restriction.",
    "UNVERIFIED_ALLERGEN": "This cart has an unverified ingredient restriction. Check ingredients before ordering. "
    "Only if it was entered in error, retract that exact unverified restriction in chat.",
    "DIET": "This item conflicts with a dietary restriction.",
    "BUDGET": "This change exceeds the spending limit.",
    "CLOSED": "Restaurant is closed.",
    "CITY": "Outside the delivery city.",
    "ETA": "This would exceed your delivery time.",
    "ONE_RESTAURANT": "Keep one restaurant per cart. Remove other items first.",
}


def change(
    db,
    u,
    dish_id=None,
    quantity=1,
    operation="add",
    line_id=None,
    shared=False,
    cart_id=None,
    expected_revision=None,
    constraints=None,
    budget_approval=None,
    new_limit=None,
):
    c = locked(db, u, cart_id)
    if c.closed:
        raise Problem("CLOSED_CART", "This cart has already been ordered.")
    if expected_revision != None and expected_revision != c.revision:
        raise Problem("STALE", "The cart changed. Review it again.")
    if budget_approval is not None and operation not in ("add", "set", "swap"):
        raise Problem("STALE", "Budget approval is not valid for this cart edit.")
    if operation == "restrict":
        if c.owner != u.id:
            raise Problem("HOST", "Only the host can set group constraints.", 403)
        if not constraints:
            raise Problem("RULE", "Specify an order restriction.", 422)
        updated = combine(c.rules, constraints)
        if updated != c.rules:
            c.rules = updated
            c.extra = None
            invalidate(db, c)
        return cart(db, u, c.id)
    # A budget allowance applies to the single approved basket, never a later edit.
    c.extra = None
    people = members(db, c)
    items = rows(db, c)
    if operation == "limit":
        if c.owner != u.id or new_limit is None or new_limit < 0:
            raise Problem("LIMIT", "Only the host can change a limit.", 403)
        c.rules = {**c.rules, "max_total": new_limit}
        invalidate(db, c)
        return cart(db, u, c.id)
    cleaned = None
    if constraints:
        cleaned = {
            k: v for k, v in constraints.items() if v not in (None, [], "")
        }
    if cleaned:
        if c.owner != u.id:
            raise Problem("HOST", "Only the host can set group constraints.", 403)
        c.rules = combine(c.rules, cleaned)
    if operation != "remove" and (type(quantity) != int or not 1 <= quantity <= 100):
        raise Problem("QUANTITY", "Choose 1 to 100 items.", 422)
    target = next((x for x in items if x.id == line_id and x.contributor == u.id), None)
    if operation != "add" and not target:
        raise Problem("LINE", "Select your own cart item.", 404)
    if operation in ("add", "swap") and dish_id not in DISH:
        raise Problem("DISH", "Check the dish ID.", 404)
    if operation == "add":
        target = next(
            (
                x
                for x in items
                if x.contributor == u.id and x.dish == dish_id and x.shared == shared
            ),
            None,
        )
        if target:
            target.quantity += quantity
        else:
            target = Line(
                id=uid(),
                cart=c.id,
                dish=dish_id,
                quantity=quantity,
                contributor=u.id,
                shared=shared,
            )
            items.append(target)
            db.add(target)
    elif operation == "set":
        target.quantity = quantity
    elif operation == "remove":
        items.remove(target)
        db.delete(target)
    elif operation == "swap":
        target.dish = dish_id
        target.quantity = quantity
    else:
        raise Problem("OPERATION", "Unsupported cart action.", 422)
    if target.quantity > 100:
        raise Problem("QUANTITY", "Maximum quantity is 100.")
    candidate = summarize(db, c, people, items)
    match = [
        operation, line_id, dish_id, quantity, shared, candidate["total"],
        c.revision, people[u.id].version, c.rules,
    ]
    approved = False
    if budget_approval is not None:
        check = c.challenge
        approved = (
            isinstance(check, dict) and check.get("key") == digest(budget_approval)
            and check.get("for") == match and now() < check.get("until", 0)
            and capability_epoch_current(check, u.id, people[u.id].preferences)
            and "BUDGET" in candidate["blockers"]
        )
        if not approved:
            # A stale or altered approval is not a fresh edit request. Never
            # replace a newer challenge or apply an edit now within budget.
            raise Problem("STALE", "Budget approval expired or changed. Review the cart again.")
    if operation != "remove" and candidate["blockers"]:
        reason = next((x for x in candidate["blockers"] if x != "BUDGET"), "BUDGET")
        if reason != "BUDGET":
            raise Problem(reason, MESSAGES[reason])
        total = candidate["total"]
        if total > c.rules.get("max_total", 10**9) or u.id != c.owner:
            raise Problem(
                "BUDGET",
                MESSAGES["BUDGET"],
                proposed_total=total,
                limit=candidate["budget"],
            )
        if approved:
            c.extra = total
        else:
            # Roll back the candidate while retaining only a challenge for this exact edit.
            raise NeedsBudget(match, c.id, c.revision, candidate["budget"])
    invalidate(db, c)
    db.flush()
    return cart(db, u, c.id)


class NeedsBudget(Exception):
    def __init__(self, proposal, cid, rev, cap):
        self.proposal, self.cid, self.rev, self.cap = proposal, cid, rev, cap

    def record(self, db, u):
        c = locked(db, u, self.cid, True)
        if c.revision != self.rev:
            raise Problem("STALE", "The cart changed.")
        raw = uid()
        c.challenge = {"key": digest(raw), "until": now() + 300, "for": self.proposal}
        return {
            "ok": False,
            "code": "BUDGET_APPROVAL_REQUIRED",
            "message": "Ask to increase the limit for this order only.",
            "proposed_total": self.proposal[5],
            "limit": self.cap,
            "budget_challenge": raw,
        }


def snapshot(db, c, u):
    people = members(db, c)
    data = visible(summarize(db, c, people, rows(db, c)), c, u)
    if c.closed:
        raise Problem("CLOSED", "This cart has already been ordered.")
    if not data["items"]:
        raise Problem("EMPTY", "Add an item first.")
    if data["blockers"]:
        key = data["blockers"][0]
        raise Problem(key, MESSAGES[key])
    return {
        "cart": data,
        "address": people[c.owner].profile["address"],
        "versions": {k: v.version for k, v in people.items()},
    }


def preview(db, u, cart_id=None):
    c = locked(db, u, cart_id, True)
    data = snapshot(db, c, u)
    db.execute(
        update(Preview)
        .where(Preview.cart == c.id, Preview.stage.in_(["first", "second"]))
        .values(stage="stale")
    )
    raw = secrets.token_urlsafe(32)
    exp = now() + 300
    db.add(
        Preview(
            id=digest(raw),
            cart=c.id,
            owner=u.id,
            snapshot=data,
            expires=exp,
            stage="first",
        )
    )
    return {
        **data["cart"],
        "order_limit": c.rules.get("max_total"),
        "confirmation_id": raw,
        "expires_at": exp,
        "high_value": data["cart"]["total"] > 2000,
        "destination": (
            "••• " + data["address"][-4:] if len(data["address"]) > 4 else ""
        )
        + " "
        + u.profile["city"],
    }


def place(db, u, confirmation_id, second_confirmation_id=None, request_id=None):
    key = digest(confirmation_id)
    cid = db.scalar(
        select(Preview.cart).where(Preview.id == key, Preview.owner == u.id)
    )
    if not cid:
        raise Problem("INVALID_PREVIEW", "Preview your cart first.")
    c = locked(db, u, cid, True)
    rec = db.scalar(select(Preview).where(Preview.id == key).with_for_update())
    if rec.stage == "used" and request_id:
        previous = db.scalar(
            select(Order).where(
                Order.checkout == key,
                Order.owner == u.id,
                Order.receipt == digest(request_id),
            )
        )
        if previous:
            return status(previous)
    if rec.stage not in ("first", "second") or rec.expires <= now():
        raise Problem("STALE", "Preview expired, changed or already used. Review the cart again.")
    current = snapshot(db, c, u)
    # Snapshot locks all participating users in canonical order. Same-actor
    # epoch applies only to a chat-issued personalized pending capability,
    # not direct reviews or an existing committed order receipt.
    owner = db.get(User, u.id)
    stored = {k: v for k, v in rec.snapshot.items() if k != CAPABILITY_EPOCH}
    if (stored != current or not capability_epoch_current(rec.snapshot, u.id, owner.preferences)):
        raise Problem(
            "STALE", "Preview expired, changed or already used. Review the cart again."
        )
    if rec.snapshot["cart"]["total"] > 2000:
        if rec.stage == "first":
            second = secrets.token_urlsafe(32)
            rec.stage = "second"
            rec.second = digest(second)
            rec.expires = min(rec.expires, now() + 120)
            return {
                "ok": False,
                "code": "SECOND_CONFIRMATION_REQUIRED",
                "message": "Ask the customer to confirm the exact amount again.",
                "second_confirmation_id": second,
                "total": rec.snapshot["cart"]["total"],
                "expires_at": rec.expires,
            }
        if not secrets.compare_digest(rec.second, digest(second_confirmation_id or "")):
            raise Problem(
                "SECOND_CONFIRMATION_REQUIRED", "A second approval is required."
            )
    rec.stage = "used"
    order = Order(
        owner=u.id,
        checkout=key,
        snapshot=rec.snapshot["cart"],
        receipt=digest(request_id) if request_id else None,
        speed=max(0.001, float(os.getenv("SIM_SPEED", "1"))),
    )
    db.add(order)
    if c.group:
        c.closed = True
        c.invite = None
    else:
        for line in rows(db, c):
            db.delete(line)
        c.extra = None
        c.rules = {}
    invalidate(db, c)
    db.flush()
    return status(order)


STAGES = [
    (0, "PLACED"),
    (15, "ACCEPTED"),
    (45, "PREPARING"),
    (90, "OUT_FOR_DELIVERY"),
    (150, "DELIVERED"),
]


def status(order):
    until = order.cancelled or now()
    events = [
        {"status": label, "at": order.created + t / order.speed}
        for t, label in STAGES
        if order.created + t / order.speed <= until
    ]
    if order.cancelled:
        events.append({"status": "CANCELLED", "at": order.cancelled})
    state = events[-1]["status"]
    return {
        "order_id": order.id,
        "created": order.created,
        "status": state,
        "events": events,
        "can_cancel": state in ("PLACED", "ACCEPTED"),
        "total": order.snapshot["total"],
        "eta_minutes": order.snapshot["eta_minutes"],
        "items": order.snapshot["items"],
        "restaurant": order.snapshot["restaurant"],
    }


def track(db, u, order_id, cancel=False):
    order = db.scalar(
        select(Order).where(Order.id == order_id, Order.owner == u.id).with_for_update()
    )
    if not order:
        raise Problem("NOT_FOUND", "Order unavailable.", 404)
    if cancel and not order.cancelled:
        if not status(order)["can_cancel"]:
            raise Problem("TOO_LATE", "Preparation already started.")
        order.cancelled = now()
    return status(order)
