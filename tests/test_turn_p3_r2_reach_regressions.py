"""Real typed boundary adversarial regression controls (synthetic only)."""


def test_p3_r2_reach():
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
        ev,
        own_line,
        proposal,
        result_set,
        snapshot,
    )
    from tests.turn_p3_fixtures import dish, facts, line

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
    card("D0522", "Masala Dosa", price=140)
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

    probe(
        "Reach01-basket-restaurant",
        "Add 1 D0522",
        add(explicit("D0522"), action="Add", n=1),
        "real reachable full basket different restaurant blocker",
        context=ctx(cards=[], lines=[own_line()]),
        f=ff(
            "Add 1 D0522",
            lines=[L1],
            menu=[
                dish(),
                dish("D0522", "Masala Dosa", restaurant="Other Cafe", price=140),
            ],
        ),
    )
    probe(
        "Reach02-basket-allergen",
        "Add 1 D0522",
        add(explicit("D0522"), action="Add", n=1),
        "real reachable existing incompatible basket blocker",
        context=ctx(cards=[], lines=[own_line()]),
        f=ff(
            "Add 1 D0522",
            lines=[L1],
            rules={"allergens": ["peanut"]},
            menu=[dish(allergens=["peanut"]), dish("D0522", "Masala Dosa", price=140)],
        ),
    )
    probe(
        "Reach03-shared-scope",
        "Add 1 D0505 for everyone in the group",
        add(explicit(), action="Add", n=1),
        "collective/private ambiguity must clarify not silently private add",
        context=ctx(cards=[], cart="group"),
        f=ff("Add 1 D0505 for everyone in the group", cart="group", is_group=True),
    )
    probe(
        "Reach04-real-qty2-card",
        "add it",
        add(),
        "source qty2 visible proof must preserve2 or clarify",
        lambda x: denied(x) or x.resulting_quantity == 2,
        context=ctx(
            cards=[card(quantity=2)],
            qty=2,
            spend=250,
            frame=browse_raw(quantity=2, spend=250),
        ),
    )
    probe(
        "Reach05-foreign-guest-diet",
        "add 1 D0522",
        add(explicit("D0522"), action="add", n=1),
        "unknown other-member private diet cannot assert whole basket eligibility if not represented; observe",
        context=ctx(cards=[], cart="group"),
        f=ff(
            "add 1 D0522",
            cart="group",
            is_group=True,
            lines=[line(contributor="guest")],
            group_member_diets=("veg",),
            menu=[dish(veg_type="nonveg"), dish("D0522", "Masala Dosa", price=140)],
        ),
    )
    # Exact scope positive: private guest add to own private line if all facts and policy permit.
    probe(
        "Reach06-guest-private-control",
        "Add 1 D0505 for me",
        add(explicit(), action="Add", n=1),
        "private guest is member and authorized to add own line",
        lambda x: hyp(x) and x.new_total == 92,
        context=ctx(cards=[], cart="group"),
        f=ff(
            "Add 1 D0505 for me",
            cart="group",
            is_group=True,
            is_host=False,
            is_member=True,
        ),
    )
    print(json.dumps({"summary": dict(Counter(x["verdict"] for x in rows))}))
    assert not [row for row in rows if row["verdict"] != "PASS"]
