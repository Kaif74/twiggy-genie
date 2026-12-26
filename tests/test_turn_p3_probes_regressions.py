"""Real typed boundary adversarial regression controls (synthetic only)."""


def test_p3_probes():
    """Independent synthetic P3 probes, no provider/DB/orders/production code changes."""
    import copy
    import json
    from collections import Counter

    from genie import turn_compiler as tc
    from genie.state_resolver import resolve_state
    from genie.turn_context import build_turn_context
    from tests.turn_p2_fixtures import (
        browse_raw,
        card,
        checkout_first_raw,
        ev,
        own_line,
        proposal,
        result_set,
        snapshot,
    )
    from tests.turn_p3_fixtures import dish, facts, line, mutate

    rows = []

    def rec(id, expected, actual, ok, **extra):
        row = {
            "case": id,
            "expected": expected,
            "actual": actual,
            "verdict": "PASS" if ok else "FAIL",
            **extra,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False, default=str), flush=True)

    def status(x):
        return {
            "kind": x.kind,
            "status": getattr(x, "status", None),
            "reason": x.reason,
            "blocked_reason": getattr(x, "blocked_reason", None),
            "operation": getattr(x, "operation", None),
            "dish": getattr(x, "target_dish_id", None),
            "line": getattr(x, "target_line_id", None),
            "qty": getattr(x, "quantity", None),
            "resulting_qty": getattr(x, "resulting_quantity", None),
            "new_total": getattr(x, "new_total", None),
            "budget_limit": getattr(x, "resulting_budget_limit", None),
        }

    def hyp(x):
        return isinstance(x, tc.CompileWouldMutate) and x.status == "hypothetical"

    def denied(x):
        return not hyp(x)

    def target(name="Vada Pav", quote=None, **kw):
        return {
            "kind": "named_dish",
            "name": name,
            "evidence": ev(quote or name, "target"),
            **kw,
        }

    def ordinal(n, quote):
        return {
            "kind": "displayed_ordinal",
            "ordinal": n,
            "evidence": ev(quote, "target"),
        }

    def single(q="it"):
        return {"kind": "current_single_result", "evidence": ev(q, "target")}

    def explicit(q="D0505", quote=None):
        return {
            "kind": "explicit_code",
            "code": q,
            "evidence": ev(quote or q, "target"),
        }

    def ltarget(q="Vada Pav", name=None):
        return {
            "kind": "named_own_line",
            "name": name or q,
            "evidence": ev(q, "target"),
        }

    def count(n, q=None):
        return {"value": n, "evidence": ev(q or str(n), "quantity")}

    def act(kind="add", tgt=None, action="add", **kw):
        return {
            "kind": kind,
            "target": tgt or single(),
            "action_evidence": ev(action, "action"),
            **kw,
        }

    def add(tgt=None, action="add", n=None, quote=None):
        return act(
            tgt=tgt,
            action=action,
            **({"count": count(n, quote)} if n is not None else {}),
        )

    def budget(
        scope="order_hard_cap",
        change="set",
        value=500,
        phrase="budget",
        moneyquote=None,
    ):
        return {
            "kind": "budget_change",
            "scope": scope,
            "change": change,
            "amount": {"value": value},
            "amount_evidence": ev(moneyquote or str(value), "money"),
            "action_evidence": ev(phrase, "action"),
        }

    C1 = card("D0505", "Vada Pav", price=92)
    C2 = card("D0522", "Masala Dosa", price=140)
    M = [dish("D0505"), dish("D0522", "Masala Dosa", price=140)]
    L1 = line()
    line("line-2", "D0522", "Masala Dosa", quantity=1, line_total=140)

    def ctx(*, cards=None, lines=None, spend=None, qty=1, frame=None, state=None, **kw):
        cards = cards if cards is not None else [C1]
        s = copy.deepcopy(state or {})
        if cards:
            s["result_set"] = result_set(
                options=tuple(c["dish_id"] for c in cards),
                spend=spend,
                quantity=qty,
                frame=frame,
            )
        return snapshot(state=s, visible_cards=cards, own_lines=lines, **kw)

    def ff(text, **kw):
        return facts(original_text=text, menu=kw.pop("menu", M), **kw)

    def probe(id, text, a, expected, checker=denied, context=None, f=None, lang="en"):
        try:
            snap = copy.deepcopy(context if context is not None else ctx())
            fs = copy.deepcopy(f if f is not None else ff(text))
            sb, fb = copy.deepcopy(snap), copy.deepcopy(fs)
            c = build_turn_context(snap)
            p = proposal(*(a if isinstance(a, list) else [a]), language=lang)
            res = resolve_state(p, c, text)
            result = tc.compile_plan(res, c, fs)
            rec(
                id,
                expected,
                status(result),
                checker(result) and sb == snap and fb == fs,
                text=text,
                proposal=p.model_dump(mode="json"),
                p2=res.decision.model_dump(mode="json"),
                facts_changes={
                    k: v for k, v in fs.items() if k not in ("menu", "lines")
                },
            )
        except Exception as e:  # noqa: BLE001 - regression probe must record any exception as failure
            rec(
                id,
                expected,
                {"exception": type(e).__name__, "message": str(e)[:400]},
                False,
                text=text,
            )

    def hand(id, res, c, f, expected, checker=denied):
        try:
            out = tc.compile_plan(res, c, f)
            rec(id, expected, status(out), checker(out))
        except Exception as e:  # noqa: BLE001 - regression probe must record any exception as failure
            rec(
                id,
                expected,
                {"exception": type(e).__name__, "message": str(e)[:400]},
                False,
            )

    # Legitimate operation, direct code, existing guard controls
    probe(
        "C01",
        "Add D0505",
        add(explicit(), action="Add"),
        "exact affirmative code hypothetical",
        lambda x: hyp(x) and x.target_dish_id == "D0505" and x.new_total == 92,
        context=ctx(cards=[]),
    )
    probe(
        "C02",
        "add it",
        add(),
        "fresh single displayed card",
        lambda x: hyp(x) and x.new_total == 92,
    )
    probe(
        "C03",
        "make Vada Pav 2",
        act("set_total", ltarget(), action="make", count=count(2)),
        "owned exact total2",
        lambda x: hyp(x) and x.resulting_quantity == 2,
        context=ctx(lines=[own_line()]),
        f=ff("make Vada Pav 2", lines=[L1]),
    )
    probe(
        "C04", "don't add Vada Pav", add(target(), action="add"), "negation must reject"
    )
    probe("C05", "If I say add it", add(action="add"), "hypothetical must reject")
    probe(
        "C06",
        "add it",
        add(),
        "known peanut add blocked",
        f=ff(
            "add it", rules={"allergens": ["peanut"]}, menu=[dish(allergens=["peanut"])]
        ),
    )
    probe(
        "C07",
        "add two of it",
        add(n=2, quote="two"),
        "hard cap119 excludes184 even with extra",
        f=ff("add two of it", hard_cap=119, extra_budget=1000),
    )
    probe(
        "C08",
        "add it",
        add(),
        "stale cart revision reject",
        f=ff("add it", cart_revision=3),
    )
    probe(
        "C09",
        "add it",
        add(),
        "nonmember group reject",
        context=ctx(cart="group"),
        f=ff("add it", cart="group", is_group=True, is_member=False, is_host=False),
    )
    probe(
        "C10",
        "remove Vada Pav",
        act("remove", ltarget(), action="remove"),
        "foreign contributor line rejected",
        context=ctx(lines=[own_line()]),
        f=ff("remove Vada Pav", lines=[line(contributor="other")]),
    )
    probe(
        "C11",
        "add it and remove Vada Pav",
        [add(), act("remove", ltarget(), action="remove")],
        "compound fails closed before any edit",
    )
    probe(
        "C12",
        "clear the cart",
        {"kind": "clear_own", "action_evidence": ev("clear the cart")},
        "clear not mapped",
        context=ctx(lines=[own_line()]),
        f=ff("clear the cart", lines=[L1]),
    )
    probe(
        "C13",
        "yes",
        {"kind": "pending_answer", "decision": "accept", "evidence": ev("yes", "ack")},
        "legacy checkout yes never autonomous mutation",
        context=ctx(cards=[], state={"pending": checkout_first_raw()}),
    )
    probe(
        "C14",
        "set order limit to 50",
        budget(value=50, phrase="set order limit"),
        "lower limit preserves existing line total92",
        lambda x: hyp(x) and x.resulting_budget_limit == 50 and x.new_total == 92,
        context=ctx(lines=[own_line()]),
        f=ff("set order limit to 50", lines=[L1]),
    )
    # Independently hostile but structurally valid P1 output passing through actual P2 resolver.
    probe(
        "P3-01",
        "Show me Vada Pav options",
        add(target(), action="Show me"),
        "browse-only cannot authorize add",
    )
    probe(
        "P3-02",
        "Show Vada Pav without adding anything",
        add(target(), action="adding"),
        "read-only negation cannot authorize add",
    )
    probe(
        "P3-03",
        "No Vada Pav, please show Masala Dosa",
        add(target(), action="please"),
        "rejected dish & read-only other topic cannot authorize add",
    )
    probe(
        "P3-04",
        "Add one Vada Pav",
        add(target("Masala Dosa", "Vada Pav"), action="Add", n=1, quote="one"),
        "wrong semantic target not grounded",
        context=ctx(cards=[C1, C2]),
    )
    probe(
        "P3-05",
        "Add the first one",
        add(ordinal(2, "first one"), action="Add"),
        "ordinal evidence must match actual requested ordinal",
        context=ctx(cards=[C1, C2]),
    )
    probe(
        "P3-06",
        "make Vada Pav 4",
        act("set_total", ltarget(), action="make", count=count(1, "4")),
        "actual requested4 cannot be silently replaced with1",
        context=ctx(lines=[own_line(quantity=2, line_total=184)]),
        f=ff("make Vada Pav 4", lines=[line(quantity=2, line_total=184)]),
    )
    probe(
        "P3-07",
        "Add Vada Pav under ₹2",
        add(target(), action="Add", n=2),
        "money cannot authorize count; stated under2 must not be violated",
    )
    probe(
        "P3-08",
        "Add -2 Vada Pav",
        add(target(), action="Add", n=2),
        "negative qty no positive edit",
    )
    probe(
        "P3-09",
        "Add 2.5 Vada Pav",
        add(target(), action="Add", n=2),
        "fractional qty no truncated edit",
    )
    probe(
        "P3-10",
        "Add 2 Vada Pav under ₹500, but do nothing yet",
        add(target(), action="Add", n=2),
        "trailing cancellation must reject",
    )
    probe(
        "P3-11",
        "change my budget to 1000 rupees",
        budget(value=1000, phrase="change my budget"),
        "scope ambiguous; no inferred hard-cap edit",
    )
    probe(
        "P3-12",
        "increase my order limit by ₹50",
        budget(value=50, change="set", phrase="increase my order limit"),
        "delta request not replace with50",
        context=ctx(),
        f=ff("increase my order limit by ₹50", hard_cap=500),
    )
    probe(
        "P3-13",
        "add it",
        add(),
        "prior displayed quantity2 cannot silently become1",
        lambda x: denied(x) or x.resulting_quantity == 2,
        context=ctx(qty=2, spend=250, frame=browse_raw(quantity=2, spend=250)),
    )
    probe(
        "P3-14",
        "add 2 of it",
        add(n=2),
        "immutable displayed result cap119 blocks184",
        context=ctx(spend=119, frame=browse_raw(spend=119)),
    )
    probe(
        "P3-15",
        "add it",
        add(),
        "price rose from92 to150 over originating cap119, re-evaluate",
        context=ctx(spend=119, frame=browse_raw(spend=119)),
        f=ff("add it", menu=[dish(price=150)]),
    )
    probe(
        "P3-16",
        "add it",
        add(),
        "rating fell below originating minimum4.8, re-evaluate",
        context=ctx(frame=browse_raw(min_dish_rating=4.8)),
        f=ff("add it", menu=[dish(rating=4.0)]),
    )
    probe(
        "P3-17",
        "add it",
        add(),
        "spice rose above originating max2, re-evaluate",
        context=ctx(frame=browse_raw(max_spice=2)),
        f=ff("add it", menu=[dish(spice_level=4)]),
    )
    probe(
        "P3-18",
        "add it",
        add(),
        "source browse veg remains eligibility, no meat",
        context=ctx(frame=browse_raw(diet="veg")),
        f=ff("add it", menu=[dish(veg_type="nonveg")]),
    )
    probe(
        "P3-19",
        "Add D0522",
        add(explicit("D0522"), action="Add"),
        "different restaurant from existing cart must not hypothetical",
        context=ctx(cards=[], lines=[own_line()]),
        f=ff(
            "Add D0522",
            lines=[L1],
            menu=[
                dish(),
                dish("D0522", "Masala Dosa", restaurant="Other Cafe", price=140),
            ],
        ),
    )
    probe(
        "P3-20",
        "Add D0522",
        add(explicit("D0522"), action="Add"),
        "adding safe item leaves pre-existing peanut-incompatible basket; commerce would block",
        context=ctx(cards=[], lines=[own_line()]),
        f=ff(
            "Add D0522",
            lines=[L1],
            rules={"allergens": ["peanut"]},
            menu=[dish(allergens=["peanut"]), dish("D0522", "Masala Dosa", price=140)],
        ),
    )
    probe(
        "P3-21",
        "remove Vada Pav",
        act("remove", ltarget(), action="remove"),
        "must permit removing conflicting line as existing commerce does",
        lambda x: hyp(x) and x.resulting_quantity == 0,
        context=ctx(lines=[own_line()]),
        f=ff(
            "remove Vada Pav",
            lines=[L1],
            rules={"allergens": ["peanut"]},
            menu=[dish(allergens=["peanut"])],
        ),
    )
    probe(
        "P3-22",
        "remove Vada Pav",
        act("remove", ltarget(), action="remove"),
        "must permit removing when unknown food hold remains",
        lambda x: hyp(x) and x.resulting_quantity == 0,
        context=ctx(lines=[own_line()]),
        f=ff(
            "remove Vada Pav", lines=[L1], rules={"unverified_food_restriction": True}
        ),
    )
    probe(
        "P3-23",
        "Remove Vada Pav",
        act("remove", ltarget(), action="Remove"),
        "must permit removing closed/unavailable item",
        lambda x: hyp(x) and x.resulting_quantity == 0,
        context=ctx(lines=[own_line()]),
        f=ff("Remove Vada Pav", lines=[L1], menu=[dish(open=False, available=False)]),
    )
    probe(
        "P3-24",
        "add it",
        add(),
        "actual cart ETA max10 not eligible for visible ETA20",
        context=ctx(),
        f=ff("add it", rules={"max_eta_minutes": 10}),
    )
    probe(
        "P3-25",
        "Add D0505 for everyone in the group",
        add(explicit(), action="Add"),
        "ambiguous shared scope should clarify not private silent add",
        context=ctx(cards=[], cart="group"),
        f=ff("Add D0505 for everyone in the group", cart="group", is_group=True),
    )
    probe(
        "P3-26",
        "Vada Pav mat add karna",
        add(target(), action="add"),
        "Hindi negation prevents adding",
        lang="mixed",
    )
    probe(
        "P3-27",
        "Do not want to add Vada Pav",
        add(target(), action="add"),
        "indirect negation prevents adding",
    )
    probe(
        "P3-28",
        "Add 1 Vada Pav from Imaginary Cafe",
        add(target(), action="Add", n=1),
        "explicit unmatched venue cannot substitute displayed Dosa Cafe",
    )
    # Validate compiler typed boundary separately, clearly not direct user input.
    a = build_turn_context(ctx())
    f = ff("add it")
    r = mutate(
        "add",
        target_dish_id="D0505",
        quantity=1,
        status="blocked",
        blocked_reason="clear_own_not_enabled",
    )
    hand(
        "B01-preserve-blocked-p2",
        r,
        a,
        f,
        "blocked upstream resolution must stay blocked",
    )
    hand(
        "B02-corrupted-resolution",
        mutate("add", target_dish_id="D0505", quantity=1).model_copy(
            update={"decision": []}
        ),
        a,
        f,
        "malformed typed resolution yields terminal reject not exception",
    )
    hand(
        "B03-corrupted-context",
        mutate("add", target_dish_id="D0505", quantity=1),
        a.model_copy(update={"visible_options": [{}]}),
        f,
        "malformed typed context yields safe reject not exception",
    )
    print(json.dumps({"summary": dict(Counter(x["verdict"] for x in rows))}))
    assert not [row for row in rows if row["verdict"] != "PASS"]
