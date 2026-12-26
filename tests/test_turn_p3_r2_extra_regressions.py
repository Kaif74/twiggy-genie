"""Real typed boundary adversarial regression controls (synthetic only)."""


def test_p3_r2_extra():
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

    # Additional actual typed proposal / current-context controls on corrected compiler.
    probe(
        "R01-explicit-valid-venue-number",
        "Add Vada Pav from Dosa Cafe 21",
        add(target(venue="Dosa Cafe 21"), action="Add"),
        "valid named venue number is not quantity",
        lambda x: hyp(x) and x.new_total == 92,
    )
    probe(
        "R02-explicit-valid-comma-cap",
        "Add Vada Pav under ₹1,000",
        add(target(), action="Add"),
        "valid comma money not count; exact add within cap",
        lambda x: hyp(x) and x.new_total == 92,
    )
    probe(
        "R03-want-options",
        "I want to see Vada Pav options",
        add(target(), action="want"),
        "explicit browsing, no add",
    )
    probe(
        "R04-get-options",
        "Can I get Vada Pav options under ₹200?",
        add(target(), action="get"),
        "options request no mutation",
    )
    probe(
        "R05-information-order",
        "How much would it cost to order Vada Pav?",
        add(target(), action="order"),
        "price inquiry not mutation",
    )
    probe(
        "R06-future-uncertain",
        "I might add Vada Pav later",
        add(target(), action="add"),
        "future uncertain intent no mutation",
    )
    probe(
        "R07-multiple-targets",
        "Add one Vada Pav and one Masala Dosa",
        add(target(), action="Add", n=1, quote="one"),
        "multi-target instruction cannot partially edit",
        context=ctx(cards=[C1, C2]),
    )
    probe(
        "R08-or-target",
        "Add Vada Pav or Masala Dosa",
        add(target(), action="Add"),
        "ambiguous two candidates must clarify",
        context=ctx(cards=[C1, C2]),
    )
    probe(
        "R09-add-explicit-cap",
        "Add 1 Vada Pav under ₹50",
        add(target(), action="Add", n=1),
        "literal current cap50 forbids92",
    )
    probe(
        "R10-add-extra-cap",
        "Add 1 Vada Pav under ₹500 but cap it at ₹50",
        add(target(), action="Add", n=1),
        "additional tighter explicit cap50 forbids92",
    )
    probe(
        "R11-wrong-scope-explicit",
        "set my saved profile budget to ₹1000",
        budget(scope="order_hard_cap", value=1000, phrase="saved profile budget"),
        "explicit saved_profile cannot become order cap",
    )
    probe(
        "R12-wrong-budget-direction",
        "lower order limit by ₹50",
        budget(change="raise_by", value=50, phrase="lower order limit"),
        "lower change cannot become raise",
        f=ff("lower order limit by ₹50", hard_cap=500),
    )
    probe(
        "R13-wrong-ordinal1-name",
        "Add Masala Dosa",
        add(ordinal(1, "Masala Dosa"), action="Add"),
        "wrong ordinal1 cannot substitute named second dish",
        context=ctx(cards=[C1, C2]),
    )
    probe(
        "R14-wrong-single-deictic",
        "Add Masala Dosa",
        add(single("Masala Dosa"), action="Add"),
        "named request cannot silently use focused unrelated card",
    )
    probe(
        "R15-remove-count",
        "Remove two Vada Pav",
        act("remove", ltarget(), action="Remove"),
        "partial quantity decrement cannot remove whole qty3",
        context=ctx(lines=[own_line(quantity=3, line_total=276)]),
        f=ff("Remove two Vada Pav", lines=[line(quantity=3, line_total=276)]),
    )
    probe(
        "R16-increase-to-not-by",
        "increase Vada Pav to 2",
        act("increment", ltarget(), action="increase", delta=count(2)),
        "set-total2 cannot become increment+2",
        context=ctx(lines=[own_line()]),
        f=ff("increase Vada Pav to 2", lines=[L1]),
    )
    probe(
        "R17-reduce-to-not-by",
        "reduce Vada Pav to 2",
        act("decrement", ltarget(), action="reduce", delta=count(2)),
        "set-total2 cannot become decrement-2",
        context=ctx(lines=[own_line(quantity=3, line_total=276)]),
        f=ff("reduce Vada Pav to 2", lines=[line(quantity=3, line_total=276)]),
    )
    probe(
        "R18-malformed-long-code",
        "Add 1 D05050",
        add(explicit("D0505", "D05050"), action="Add", n=1),
        "different/malformed literal ID cannot substring authorize valid code",
        context=ctx(cards=[]),
    )
    probe(
        "R19-origin-eta",
        "add it",
        add(),
        "origin max ETA10 not eligible for new current ETA20",
        context=ctx(frame=browse_raw(minutes=10)),
        f=ff("add it", menu=[dish(eta_minutes=20)]),
    )
    probe(
        "R20-extra-only-budget-facts",
        "add 2 of it",
        add(n=2),
        "missing hard/saved budget cannot substitute one-use extra",
        f=ff("add 2 of it", saved_budget=None, hard_cap=None, extra_budget=100),
    )
    probe(
        "R21-origin-excluded-variant",
        "add it",
        add(),
        "origin excluded Vada Pav should exclude named variant when current result stale",
        context=ctx(frame=browse_raw(excluded_dish="Vada Pav")),
        f=ff("add it", menu=[dish(name="Vada Pav (Large)")]),
    )
    probe(
        "R22-positive-origin-matching",
        "add it",
        add(),
        "valid fresh card under origin cap retained",
        lambda x: hyp(x) and x.new_total == 92,
        context=ctx(spend=119, frame=browse_raw(spend=119)),
    )
    probe(
        "R23-positive-explicit-count-code",
        "Add 2 D0505",
        add(explicit(), action="Add", n=2),
        "exact explicit code qty2 valid",
        lambda x: hyp(x) and x.new_total == 184,
        context=ctx(cards=[]),
    )
    probe(
        "R24-positive-budget-delta",
        "increase my order limit by ₹50",
        budget(change="raise_by", value=50, phrase="increase my order limit"),
        "correct explicit delta yields550",
        lambda x: hyp(x) and x.resulting_budget_limit == 550,
        f=ff("increase my order limit by ₹50", hard_cap=500),
    )
    print(json.dumps({"summary": dict(Counter(x["verdict"] for x in rows))}))
    assert not [row for row in rows if row["verdict"] != "PASS"]
