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


def main():
    if d.engine.dialect.name != "postgresql":
        raise SystemExit("Set DATABASE_URL to a dedicated PostgreSQL database.")
    d.seed()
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
