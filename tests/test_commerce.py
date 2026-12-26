"""Commerce policy, checkout boundaries and lifecycle tests."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from genie import commerce as co
from genie import db as d
from genie import tools as t
from genie.catalog import Profile, catalogue, combine, eligible, travel, violations


def new_user(**overrides):
    profile = {
        "diet": "nonveg",
        "allergens": [],
        "city": "Bengaluru",
        "budget": 5000,
        "address": "14 Church Street, Bengaluru 560001",
    }
    profile.update(overrides)
    with d.transaction() as db:
        user, raw = d.make_user(db, Profile(**profile).model_dump())
        return raw, user.id


def web_user(name="Web User", **overrides):
    profile = {
        "diet": "nonveg",
        "allergens": [],
        "city": "Bengaluru",
        "budget": 5000,
        "address": "14 Church Street, Bengaluru 560001",
    }
    profile.update(overrides)
    with d.transaction() as db:
        user, raw = d.make_user(
            db,
            Profile(**profile).model_dump(),
            "user",
            name,
            f"user-{d.uid()}@example.test",
            "correct horse battery",
        )
        return raw, user.id


def tool(cls, raw, fn, **args):
    holder = t.bearer.set(raw)
    try:
        return t.call(cls, fn, **args)
    finally:
        t.bearer.reset(holder)


def add(raw, dish_id, quantity=1, **kwargs):
    return tool(t.Basket, raw, co.change, dish_id=dish_id, quantity=quantity, **kwargs)


def view(raw, cart_id=None):
    return tool(t.Basket, raw, co.cart, cart_id=cart_id)


def quote(raw, cart_id=None):
    return tool(t.Quote, raw, co.preview, cart_id=cart_id)


def place(raw, confirmation_id, **kwargs):
    return tool(t.Receipt, raw, co.place, confirmation_id=confirmation_id, **kwargs)


def item(model, dish_id):
    return next(x for x in model.items if x.dish_id == dish_id)


def test_budget_boundary_rules_and_one_order_allowance_reset():
    raw, _ = new_user(budget=300)
    blocked = add(raw, "D0001")
    assert blocked.ok is False
    assert blocked.code == "BUDGET_APPROVAL_REQUIRED"
    assert blocked.proposed_total == 343 and blocked.limit == 300
    assert blocked.budget_challenge
    assert view(raw).total == 0

    approved = add(raw, "D0001", budget_approval=blocked.budget_challenge)
    assert approved.ok and approved.total == 343 and approved.budget == 343
    assert len(approved.items) == 1

    removed = tool(
        t.Basket,
        raw,
        co.change,
        operation="remove",
        line_id=item(approved, "D0001").line_id,
    )
    assert removed.ok and removed.total == 0 and removed.budget == 300
    with d.transaction(False) as db:
        stored = db.get(d.Cart, view(raw).cart_id)
        assert stored.extra is None

    again = add(raw, "D0001")
    assert again.ok is False
    assert again.code == "BUDGET_APPROVAL_REQUIRED"


def test_explicit_tighter_cap_blocks_approval_and_persists_across_edits():
    raw, _ = new_user(budget=1000)
    blocked = add(raw, "D0001", constraints={"max_total": 300})
    assert blocked.ok is False
    assert blocked.code == "BUDGET"
    assert view(raw).total == 0

    ok = add(raw, "D0001", constraints={"max_total": 500})
    assert ok.ok and ok.budget == 500 and ok.total == 343
    line_id = item(ok, "D0001").line_id
    second = add(raw, "D0005")
    assert second.ok is False and second.code == "BUDGET"
    assert second.budget_challenge is None
    assert view(raw).total == 343

    removed = tool(t.Basket, raw, co.change, operation="remove", line_id=line_id)
    assert removed.ok and removed.budget == 500
    assert add(raw, "D0005").ok is True
    assert add(raw, "D0005").ok is False


def test_strict_cap_survives_quantity_change_and_stale_revision():
    raw, _ = new_user(budget=2000)
    cart = add(raw, "D0001", constraints={"max_total": 600})
    assert cart.ok
    line_id = item(cart, "D0001").line_id
    blocked = tool(
        t.Basket,
        raw,
        co.change,
        operation="set",
        line_id=line_id,
        quantity=2,
        expected_revision=cart.revision,
    )
    assert blocked.ok is False and blocked.code == "BUDGET"
    assert view(raw).total == 343

    stale = tool(
        t.Basket,
        raw,
        co.change,
        operation="set",
        line_id=line_id,
        quantity=2,
        expected_revision=cart.revision - 1,
    )
    assert stale.ok is False and stale.code == "STALE"


@pytest.mark.parametrize(
    "first,second,total",
    [
        (("D0101", 8), ("D0102", 5), 1999),
        (("D0101", 10), ("D0106", 5), 2000),
    ],
)
def test_at_or_below_2000_needs_one_confirmation(first, second, total):
    raw, _ = new_user(city="Pune", budget=3000)
    assert add(raw, first[0], first[1]).ok
    assert add(raw, second[0], second[1]).ok
    q = quote(raw)
    assert q.ok and q.total == total and q.high_value is False
    assert "14 Church Street" not in q.destination
    receipt = place(
        raw, q.confirmation_id, request_id="req-one-confirm-" + str(total)
    )
    assert receipt.ok, receipt
    assert receipt.order_id and receipt.total == total
    assert receipt.second_confirmation_id is None


def test_2001_needs_two_distinct_confirmation_ids():
    raw, _ = new_user(budget=3000)
    assert add(raw, "D0001", 5).ok
    assert add(raw, "D0002", 1).ok
    q = quote(raw)
    assert q.ok and q.total == 2001 and q.high_value is True

    first = place(raw, q.confirmation_id, request_id="req-high-1")
    assert first.ok is False
    assert first.code == "SECOND_CONFIRMATION_REQUIRED"
    assert first.second_confirmation_id
    assert first.order_id is None

    missing = place(raw, q.confirmation_id)
    assert missing.ok is False and missing.code == "SECOND_CONFIRMATION_REQUIRED"
    wrong = place(raw, q.confirmation_id, second_confirmation_id="not-the-id")
    assert wrong.ok is False and wrong.code == "SECOND_CONFIRMATION_REQUIRED"

    done = place(
        raw,
        q.confirmation_id,
        second_confirmation_id=first.second_confirmation_id,
        request_id="req-high-2",
    )
    assert done.ok and done.order_id and done.total == 2001
    assert place(raw, q.confirmation_id).ok is False


def test_preview_is_bound_to_owner_cart_and_expiry(monkeypatch):
    raw, _ = new_user()
    other, _ = new_user()
    assert add(raw, "D0001").ok
    q = quote(raw)
    assert q.ok and q.confirmation_id
    assert "14 Church Street" not in q.destination
    assert q.destination.startswith("•••")
    foreign = place(other, q.confirmation_id)
    assert foreign.ok is False and foreign.code == "INVALID_PREVIEW"

    modified = add(raw, "D0005")
    assert modified.ok
    assert place(raw, q.confirmation_id).ok is False

    q2 = quote(raw)
    assert q2.ok
    removed = tool(
        t.Basket,
        raw,
        co.change,
        operation="remove",
        line_id=item(modified, "D0005").line_id,
    )
    assert removed.ok
    assert place(raw, q2.confirmation_id).ok is False

    q3 = quote(raw)
    now = time.time()
    monkeypatch.setattr(co, "now", lambda: now + 301)
    expired = place(raw, q3.confirmation_id)
    assert expired.ok is False and expired.code == "STALE"


@pytest.mark.asyncio
async def test_profile_change_invalidates_existing_preview(client):
    raw, _ = web_user()
    assert add(raw, "D0001").ok
    q = quote(raw)
    changed = await client.patch(
        "/api/me",
        headers={"Authorization": "Bearer " + raw},
        json={
            "profile": Profile(
                diet="nonveg",
                city="Bengaluru",
                budget=5000,
                address="99 New Address, Bengaluru 560002",
            ).model_dump()
        },
    )
    assert changed.status_code == 200
    assert changed.json()["profile"]["address"].startswith("99 New")
    assert place(raw, q.confirmation_id).ok is False
    assert quote(raw).ok


@pytest.mark.asyncio
async def test_group_invite_permissions_preview_and_closed_state(client):
    host_raw, _ = web_user()
    guest_raw, _ = web_user()
    created = await client.post(
        "/api/groups", headers={"Authorization": "Bearer " + host_raw}, json={}
    )
    assert created.status_code == 200, created.text
    group_id, invite = created.json()["cart_id"], created.json()["invite"]
    assert add(host_raw, "D0001", cart_id=group_id).ok

    preview = quote(host_raw, cart_id=group_id)
    assert preview.ok and preview.confirmation_id
    joined = await client.post(
        "/api/groups/join",
        headers={"Authorization": "Bearer " + guest_raw},
        json={"invite": invite},
    )
    assert joined.status_code == 200
    assert place(host_raw, preview.confirmation_id).ok is False
    joined_again = await client.post(
        "/api/groups/join",
        headers={"Authorization": "Bearer " + guest_raw},
        json={"invite": invite},
    )
    assert joined_again.status_code == 200
    denied = tool(t.Basket, guest_raw, co.change, operation="restrict",
                  cart_id=group_id, constraints={"max_total": 1})
    assert denied.code == "HOST"
    assert not view(host_raw, group_id).blockers

    guest_preview = quote(guest_raw, cart_id=group_id)
    assert guest_preview.ok is False and guest_preview.code == "HOST"
    guest_add = add(guest_raw, "D0005", cart_id=group_id)
    assert guest_add.ok is True
    assert item(guest_add, "D0005").mine is True
    guest_limit = tool(
        t.Basket,
        guest_raw,
        co.change,
        operation="limit",
        cart_id=group_id,
        new_limit=100,
    )
    assert guest_limit.ok is False and guest_limit.code == "LIMIT"
    guest_constraints = tool(
        t.Basket,
        guest_raw,
        co.change,
        cart_id=group_id,
        dish_id="D0003",
        constraints={"max_total": 100},
    )
    assert guest_constraints.ok is False and guest_constraints.code == "HOST"

    q = quote(host_raw, cart_id=group_id)
    assert q.ok and place(host_raw, q.confirmation_id).ok
    closed = view(host_raw, cart_id=group_id)
    assert closed.ok and closed.closed
    assert add(host_raw, "D0001", cart_id=group_id).ok is False
    assert quote(host_raw, cart_id=group_id).ok is False
    assert view(guest_raw, cart_id=group_id).ok


@pytest.mark.asyncio
async def test_group_member_joining_with_new_allergy_blocks_conflicts_without_naming(
    client,
):
    host_raw, _ = web_user(name="Host Alpha", diet="nonveg")
    guest_raw, _ = web_user(name="Guest Beta", diet="veg", allergens=["peanut"])
    created = await client.post(
        "/api/groups", headers={"Authorization": "Bearer " + host_raw}, json={}
    )
    group_id, invite = created.json()["cart_id"], created.json()["invite"]
    assert add(host_raw, "D0010", cart_id=group_id).ok

    early = quote(host_raw, cart_id=group_id)
    assert early.ok
    joined = await client.post(
        "/api/groups/join",
        headers={"Authorization": "Bearer " + guest_raw},
        json={"invite": invite},
    )
    assert joined.status_code == 200
    stale = place(host_raw, early.confirmation_id)
    assert stale.ok is False and stale.code == "STALE"

    blocked = quote(host_raw, cart_id=group_id)
    assert blocked.ok is False and blocked.code == "ALLERGEN"
    assert blocked.message == "This item conflicts with an allergy or ingredient restriction."
    assert "Host Alpha" not in blocked.message and "Guest Beta" not in blocked.message

    line = item(view(host_raw, group_id), "D0010")
    removed = tool(
        t.Basket,
        host_raw,
        co.change,
        operation="remove",
        cart_id=group_id,
        line_id=line.line_id,
    )
    assert removed.ok
    shared = add(host_raw, "D0010", cart_id=group_id, shared=True)
    assert shared.ok is False and shared.code == "ALLERGEN"
    guest_nonveg = add(guest_raw, "D0002", cart_id=group_id)
    assert guest_nonveg.ok is False and guest_nonveg.code == "DIET"
    safe = add(guest_raw, "D0005", cart_id=group_id, shared=True)
    assert safe.ok


@pytest.mark.asyncio
async def test_group_edit_between_host_approvals_invalidates_checkout(client):
    host_raw, host_id = web_user(name="Host Alpha")
    guest_raw, guest_id = web_user(name="Guest Beta", diet="veg")
    created = await client.post(
        "/api/groups", headers={"Authorization": "Bearer " + host_raw}, json={}
    )
    group_id, invite = created.json()["cart_id"], created.json()["invite"]
    joined = await client.post(
        "/api/groups/join",
        headers={"Authorization": "Bearer " + guest_raw},
        json={"invite": invite},
    )
    assert joined.status_code == 200

    assert add(host_raw, "D0001", 5, cart_id=group_id).ok
    added = add(host_raw, "D0002", 1, cart_id=group_id)
    assert added.ok and added.total == 2001
    q = quote(host_raw, cart_id=group_id)
    assert q.ok and q.high_value is True and q.total == 2001
    first = place(host_raw, q.confirmation_id, request_id="group-high-1")
    assert first.ok is False and first.code == "SECOND_CONFIRMATION_REQUIRED"
    assert first.second_confirmation_id

    edited = add(guest_raw, "D0005", cart_id=group_id)
    assert edited.ok and edited.total == 2287
    stale = place(
        host_raw,
        q.confirmation_id,
        second_confirmation_id=first.second_confirmation_id,
        request_id="group-high-2",
    )
    assert stale.ok is False and stale.code == "STALE"
    with d.transaction(False) as db:
        for uid in (host_id, guest_id):
            assert (
                list(db.scalars(d.select(d.Order).where(d.Order.owner == uid))) == []
            )


@pytest.mark.asyncio
async def test_group_shared_dish_must_meet_host_and_member_diets(client):
    host_raw, _ = web_user(diet="nonveg")
    guest_raw, _ = web_user(diet="veg")
    created = await client.post(
        "/api/groups", headers={"Authorization": "Bearer " + host_raw}, json={}
    )
    group_id, invite = created.json()["cart_id"], created.json()["invite"]
    await client.post(
        "/api/groups/join",
        headers={"Authorization": "Bearer " + guest_raw},
        json={"invite": invite},
    )
    shared_nonveg = add(host_raw, "D0002", cart_id=group_id, shared=True)
    assert shared_nonveg.ok is False and shared_nonveg.code == "DIET"
    guest_nonveg = add(guest_raw, "D0002", cart_id=group_id)
    assert guest_nonveg.ok is False and guest_nonveg.code == "DIET"
    host_nonveg = add(host_raw, "D0002", cart_id=group_id)
    assert host_nonveg.ok is True
    shared_veg = add(guest_raw, "D0001", cart_id=group_id, shared=True)
    assert shared_veg.ok is True


def test_replay_recovery_and_concurrent_placement_create_one_order():
    raw, _ = new_user()
    assert add(raw, "D0001").ok
    q = quote(raw)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: place(raw, q.confirmation_id, request_id="stable-request-id"),
                range(4),
            )
        )
    successes = [r for r in results if r.ok]
    assert successes
    assert len({r.order_id for r in successes}) == 1
    with d.transaction(False) as db:
        orders = list(
            db.scalars(d.select(d.Order).where(d.Order.owner == d.identify(db, raw).id))
        )
        assert len(orders) == 1
    same = place(raw, q.confirmation_id, request_id="stable-request-id")
    assert same.ok and same.order_id == successes[0].order_id
    different = place(raw, q.confirmation_id, request_id="another-request-id")
    assert different.ok is False and different.code == "STALE"


def test_personal_checkout_clears_cart_and_tracking_cancel_lifecycle():
    raw, _ = new_user()
    assert add(raw, "D0001").ok
    q = quote(raw)
    placed = place(raw, q.confirmation_id, request_id="lifecycle-request")
    assert placed.ok and placed.status == "PLACED" and placed.can_cancel
    empty = view(raw)
    assert empty.ok and empty.total == 0 and empty.items == []

    tracked = tool(t.Receipt, raw, co.track, order_id=placed.order_id)
    assert tracked.ok and tracked.order_id == placed.order_id

    d.engine.dispose()
    recovered = tool(t.Receipt, raw, co.track, order_id=placed.order_id)
    assert recovered.ok and recovered.status == "PLACED"

    cancelled = tool(t.Receipt, raw, co.track, order_id=placed.order_id, cancel=True)
    assert cancelled.ok and cancelled.status == "CANCELLED"
    assert cancelled.can_cancel is False

    other, _ = new_user()
    assert tool(t.Receipt, other, co.track, order_id=placed.order_id).ok is False

    assert add(raw, "D0001").ok
    q2 = quote(raw)
    placed2 = place(raw, q2.confirmation_id, request_id="cutoff-request")
    with d.transaction() as db:
        db.get(d.Order, placed2.order_id).created -= 50
    late = tool(t.Receipt, raw, co.track, order_id=placed2.order_id, cancel=True)
    assert late.ok is False and late.code == "TOO_LATE"
    assert tool(t.Receipt, raw, co.track, order_id=placed2.order_id).status == "PREPARING"


def test_eta_boundary_and_multiline_eta_aggregation():
    raw, _ = new_user()
    with d.transaction() as db:
        user = d.identify(db, raw)
        trip = travel(user.profile, d.REST["R001"])
        one = d.DISH["D0001"]
        two = max(
            (x for x in d.DISH.values() if x["restaurant_id"] == "R001"),
            key=lambda x: x["prep_minutes"],
        )
        eta_one = trip + one["prep_minutes"]
        eta_two = trip + two["prep_minutes"]
        exact = catalogue(db, user, city="Bengaluru", max_eta=eta_one)
        assert any(
            dish["id"] == "D0001"
            for row in exact["restaurants"]
            for dish in catalogue(db, user, restaurant_id=row["id"])["dishes"]
        )
        too_tight = catalogue(db, user, city="Bengaluru", max_eta=eta_one - 1)
        assert not any(
            dish["id"] == "D0001"
            for row in too_tight["restaurants"]
            for dish in catalogue(db, user, restaurant_id=row["id"])["dishes"]
        )

    assert add(raw, "D0001").ok
    both = add(raw, two["id"], constraints={"max_eta": eta_two})
    assert both.ok and both.eta_minutes == eta_two

    tight_raw, _ = new_user()
    assert add(tight_raw, "D0001").ok
    blocked = add(tight_raw, two["id"], constraints={"max_eta": eta_two - 1})
    assert blocked.ok is False and blocked.code == "ETA"


def test_diet_matrix_applies_to_cart():
    veg, _ = new_user(diet="veg", city="Bengaluru", budget=5000)
    egg_block = add(veg, "D0159")
    assert egg_block.ok is False and egg_block.code == "DIET"
    meat_block = add(veg, "D0002")
    assert meat_block.ok is False and meat_block.code == "DIET"
    assert add(veg, "D0005").ok

    jain, _ = new_user(diet="jain", city="Bengaluru", budget=5000)
    assert add(jain, "D0005").ok
    non_jain = add(jain, "D0001")
    assert non_jain.ok is False and non_jain.code == "DIET"

    egg, _ = new_user(diet="eggetarian", city="Bengaluru", budget=5000)
    assert add(egg, "D0159").ok
    egg_meat, _ = new_user(diet="eggetarian", city="Bengaluru", budget=5000)
    rejected = add(egg_meat, "D0002")
    assert rejected.ok is False and rejected.code == "DIET"


def test_shellfish_allergy_blocks_shellfish_but_allows_other_nonveg():
    raw, _ = new_user(
        diet="nonveg", allergens=["shellfish"], city="Delhi", budget=5000
    )
    blocked = add(raw, "D0353")
    assert blocked.ok is False and blocked.code == "ALLERGEN"
    assert "shellfish" not in (blocked.message or "").lower()
    assert add(raw, "D0352").ok


def test_allergen_distinction_multiple_allergens_and_shared_diet_policy():
    peanut_raw, _ = new_user(allergens=["peanut"])
    blocked = add(peanut_raw, "D0010")
    assert blocked.ok is False and blocked.code == "ALLERGEN"
    assert "peanut" not in (blocked.message or "").lower()
    assert add(peanut_raw, "D0003").ok  # tree nut + gluten is safe for peanut-only

    both_raw, _ = new_user(allergens=["peanut", "gluten"])
    assert add(both_raw, "D0010").ok is False
    assert add(both_raw, "D0003").ok is False
    assert add(both_raw, "D0001").ok

    assert eligible({"veg_type": "veg"}, "veg")
    assert not eligible({"veg_type": "egg"}, "veg")
    assert eligible({"veg_type": "egg"}, "eggetarian")
    assert not eligible({"veg_type": "nonveg"}, "eggetarian")
    assert eligible({"veg_type": "veg", "jain_friendly": True}, "jain")
    assert not eligible({"veg_type": "veg", "jain_friendly": False}, "jain")

    host = Profile(diet="nonveg").model_dump()
    guest = Profile(diet="veg").model_dump()
    assert violations(d.DISH["D0002"], [host, guest], {}, shared=True) == "DIET"
    assert violations(d.DISH["D0002"], [host, guest], {}, shared=False) is None
    assert combine(
        {"allergens": ["peanut"], "diet": "veg", "max_total": 500},
        {"allergens": ["dairy"], "max_total": 700},
    ) == {
        "allergens": ["dairy", "peanut"],
        "diet": "veg",
        "max_total": 500,
    }


def test_new_cap_revokes_second_approval_without_changing_profile():
    raw, uid = new_user()
    assert add(raw, "D0001", 6).ok
    token = quote(raw).confirmation_id
    second = place(raw, token).second_confirmation_id
    assert second
    before = view(raw).revision
    for cap in (100, 200):
        updated = tool(t.Basket, raw, co.change, operation="restrict", constraints={"max_total": cap})
        assert updated.revision == before + 1 and updated.budget == 100
    assert place(raw, token, second_confirmation_id=second).code == "STALE"
    assert quote(raw).code == "BUDGET"
    with d.transaction(False) as db:
        assert db.get(d.User, uid).profile["budget"] == 5000
