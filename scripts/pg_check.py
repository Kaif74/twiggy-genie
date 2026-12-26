"""Verify PostgreSQL concurrency: one confirmation yields at most one order.

Run after migrations and dataset seeding on a dedicated PostgreSQL database:
    DATABASE_URL=postgresql+psycopg://... python scripts/pg_check.py
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from genie import commerce as co
from genie import db as d
from genie import tools as t
from genie.catalog import Profile


def call(raw, cls, fn, **args):
    holder = t.bearer.set(raw)
    try:
        return t.call(cls, fn, **args)
    finally:
        t.bearer.reset(holder)


def check_scoped_catalogue():
    """Exercise the read-side membership join and policy snapshot on real PG."""
    with d.transaction() as db:
        owner, host = d.make_user(
            db, Profile(city="Bengaluru", allergens=["dairy"], budget=1000).model_dump()
        )
        member, guest = d.make_user(
            db, Profile(city="Delhi", diet="veg", allergens=["peanut"]).model_dump()
        )
        _, outsider = d.make_user(db, Profile().model_dump())
        c = d.Cart(owner=owner.id, group=True, rules={"max_total": 500, "max_eta": 30})
        db.add(c)
        db.flush()
        db.add(d.Member(cart=c.id, user=member.id))
        cid = c.id
    scope = {"cart_id": cid, "expected_revision": 0, "quantity": 2}
    found = call(guest, t.Search, t.catalogue, **scope)
    assert found.ok and found.restaurants
    assert all(r.city == "Bengaluru" and r.is_open for r in found.restaurants)
    dishes = [d.DISH[did] for r in found.restaurants for did in r.matching_dish_ids]
    assert all(
        x["veg_type"] == "veg" and x["price"] * 2 <= 500
        and not {"dairy", "peanut"}.intersection(x["allergens"]) for x in dishes
    )
    menu = call(guest, t.Menu, t.catalogue, restaurant_id=found.restaurants[0].restaurant_id, **scope)
    assert menu.ok and menu.dishes and all(x.eta_minutes <= 30 for x in menu.dishes)
    denied = call(outsider, t.Search, t.catalogue, **scope)
    assert not denied.ok and denied.code == "NOT_FOUND"
    with d.transaction() as db:
        actor = d.identify(db, host)
        co.declare_chat_allergens(db, actor, cid, ["gluten"])
    stale = call(guest, t.Search, t.catalogue, **scope)
    assert not stale.ok and stale.code == "STALE"
    refreshed = call(guest, t.Search, t.catalogue, **{**scope, "expected_revision": 1})
    assert refreshed.ok
    assert all(
        "gluten" not in d.DISH[did]["allergens"]
        for r in refreshed.restaurants for did in r.matching_dish_ids
    )
    with d.transaction(False) as db:
        assert not list(db.scalars(d.select(d.Line).where(d.Line.cart == cid)))
        assert not list(db.scalars(d.select(d.Order).where(d.Order.owner.in_([owner.id, member.id]))))
    print("PASS postgres authorized scoped catalogue and stale policy revision")


def main():
    if d.engine.dialect.name != "postgresql":
        raise SystemExit("Set DATABASE_URL to a dedicated PostgreSQL database.")
    d.seed()
    check_scoped_catalogue()
    with d.transaction() as db:
        user, raw = d.make_user(
            db,
            Profile(diet="nonveg", city="Bengaluru", budget=5000).model_dump(),
        )
        user_id = user.id
    added = call(raw, t.Basket, co.change, dish_id="D0001", quantity=1)
    assert added.ok, added
    quote = call(raw, t.Quote, co.preview)
    assert quote.ok and quote.confirmation_id, quote

    def attempt(_):
        return call(raw, t.Receipt, co.place, confirmation_id=quote.confirmation_id)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt, range(8)))
    successes = [row for row in results if row.ok]
    if len(successes) != 1:
        codes = [row.code for row in results]
        raise SystemExit(f"expected exactly one order, got {len(successes)}: {codes}")
    with d.transaction(False) as db:
        orders = list(db.scalars(d.select(d.Order).where(d.Order.owner == user_id)))
    if len(orders) != 1:
        raise SystemExit(f"expected one stored order, got {len(orders)}")
    print("PASS postgres concurrency: 1 order from 8 simultaneous placements")


if __name__ == "__main__":
    main()
