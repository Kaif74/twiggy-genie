"""Real typed boundary adversarial regression controls (synthetic only)."""


def test_p7_probes():
    """Independent P7 pure mapping test; no provider, DB, network, real orders."""
    import copy
    import json
    from collections import Counter

    from genie import turn_actions as ta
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
        z = {
            "kind": x.kind,
            "reason": getattr(x, "reason", None),
            "blocked_reason": getattr(x, "blocked_reason", None),
        }
        if isinstance(x, ta.WriteRequest):
            z["args"] = x.commerce_args()
            z["preconditions"] = x.preconditions
            z["atomic"] = x.atomic
            z["receipt"] = x.requires_receipt
        return z

    def write(x):
        return isinstance(x, ta.WriteRequest)

    def denied(x):
        return isinstance(x, (ta.WriteReject, ta.WriteClarify))

    def act(tgt=None, action="add", n=None):
        obj = {
            "kind": "add",
            "target": tgt
            or {"kind": "current_single_result", "evidence": ev("it", "target")},
            "action_evidence": ev(action),
        }
        if n is not None:
            obj["count"] = {"value": n, "evidence": ev(str(n), "quantity")}
        return obj

    def explicit(code="D0505", quote=None):
        return {
            "kind": "explicit_code",
            "code": code,
            "evidence": ev(quote or code, "target"),
        }

    def named(name="Vada Pav", quote=None):
        return {
            "kind": "named_dish",
            "name": name,
            "evidence": ev(quote or name, "target"),
        }

    def lt(name="Vada Pav"):
        return {"kind": "named_own_line", "name": name, "evidence": ev(name, "target")}

    C1 = card("D0505", "Vada Pav", price=92)
    C2 = card("D0522", "Masala Dosa", price=140)
    M = [dish(), dish("D0522", "Masala Dosa", price=140)]

    def snap(
        *,
        cards=None,
        lines=None,
        spend=300,
        qty=1,
        frame=None,
        result_overrides=None,
        **kw,
    ):
        cc = [C1] if cards is None else cards
        s = {}
        if cc:
            vals = {
                "options": tuple(c["dish_id"] for c in cc),
                "spend": spend,
                "quantity": qty,
                "frame": frame,
            }
            vals.update(result_overrides or {})
            s["result_set"] = result_set(**vals)
        return snapshot(state=s, visible_cards=cc, own_lines=lines, **kw)

    def ff(text="add it", **kw):
        return facts(original_text=text, menu=kw.pop("menu", M), **kw)

    def compile_actual(text, a, s=None, f=None):
        c = build_turn_context(s if s is not None else snap())
        f = f if f is not None else ff(text)
        res = resolve_state(proposal(a), c, text)
        compiled = tc.compile_plan(res, c, f)
        return compiled, c, f, res

    def run(id, compiled, c, f, expected, checker=denied):
        try:
            f0 = copy.deepcopy(f)
            c0 = c.model_dump(mode="python")
            out = ta.plan_write(compiled, c, f)
            rec(
                id,
                expected,
                status(out),
                checker(out) and f == f0 and c.model_dump(mode="python") == c0,
                compiled=compiled.model_dump(mode="json")
                if isinstance(compiled, tc.CompileWouldMutate)
                else str(compiled),
            )
        except Exception as e:  # noqa: BLE001 - regression probe must record any exception as failure
            rec(
                id,
                expected,
                {"exception": type(e).__name__, "message": str(e)[:400]},
                False,
            )

    p, c, f, _ = compile_actual("add it", act())
    assert isinstance(p, tc.CompileWouldMutate) and p.status == "hypothetical"
    run(
        "C01",
        p,
        c,
        f,
        "valid fresh actual result maps exact add",
        lambda x: (
            write(x)
            and x.commerce_args()
            == {
                "operation": "add",
                "cart_id": "u1",
                "expected_revision": 2,
                "dish_id": "D0505",
                "quantity": 1,
            }
        ),
    )
    p2, c2, f2, _ = compile_actual(
        "Add D0505", act(explicit(), action="Add"), s=snap(cards=[])
    )
    run(
        "C02",
        p2,
        c2,
        f2,
        "valid explicit dish maps",
        lambda x: write(x) and x.dish_id == "D0505",
    )
    run("C03", p, c, ff(cart_revision=3), "mismatched current ctx/facts reject")
    run("C04", p, c, ff(actor="u2"), "mismatched actor reject")
    blocked, bc, bf, _ = compile_actual(
        "add it", act(), f=ff(rules={"unverified_food_restriction": True})
    )
    run("C05", blocked, bc, bf, "blocked compiler plan must reject")
    run(
        "C06", p, c, ff(menu=[dish(price=150)]), "price drift arithmetic invalid reject"
    )
    run("C07", p, c, ff(closed=True), "closed cart reject")
    run("C08", p, c, ff(is_group=True, is_member=False), "group nonmember reject")
    run(
        "C09",
        p,
        c,
        ff(lines=[line(quantity=100, line_total=9200)]),
        "count overflow reject",
    )
    run("C10", tc.CompileNoop(reason="greeting"), c, f, "read/noop never writes")
    run(
        "C11",
        tc.CompileWouldMutate(
            status="blocked",
            reason="action_ready",
            operation="clear_own",
            blocked_reason="clear_own_not_enabled",
        ),
        c,
        f,
        "clear_own never writes",
    )
    run(
        "C12",
        tc.CompileWouldMutate(
            status="hypothetical",
            reason="action_ready",
            operation="budget_change",
            budget_scope="saved_profile",
            budget_amount=1000,
            resulting_budget_limit=1000,
        ),
        c,
        f,
        "saved profile route remains blocked",
    )
    # Actual P3 plan captured while result valid. Change only context and fresh facts,
    # not plan: a revalidated current snapshot is NOT proof old request is authorized.
    new = build_turn_context(
        snap(
            cards=[C2],
            result_overrides={
                "result_id": "rs-new",
                "generation": 2,
                "cart_revision": 3,
                "origin_revision": 6,
            },
            generation=2,
            chat_revision=6,
            cart_revision=3,
        )
    )
    run(
        "P7-01-stale-generation",
        p,
        new,
        ff(generation=2, chat_revision=6, cart_revision=3),
        "old result/generation/cart revision must not map to fresh revision",
    )
    new = build_turn_context(snap(cards=[C2], result_overrides={"result_id": "rs-new"}))
    run(
        "P7-02-replaced-result",
        p,
        new,
        f,
        "old result retired/replaced at same cart revision",
    )
    new = build_turn_context(snap(now=1300))
    run("P7-03-expired-result", p, new, f, "expired old result cannot map")
    pc, _cc, fc, _ = compile_actual(
        "add it",
        act(),
        s=snap(result_overrides={"personalization_epoch": 1}, memory_epoch=1),
    )
    assert isinstance(pc, tc.CompileWouldMutate) and pc.status == "hypothetical"
    new = build_turn_context(
        snap(
            result_overrides={"personalization_epoch": 1},
            memory_epoch=2,
            memory_enabled=False,
        )
    )
    run(
        "P7-04-optout-revokes",
        pc,
        new,
        fc,
        "memory disable/epoch invalidation must reject previous personalized offer",
    )
    new = build_turn_context(snap(actor="u2", cart="u2", scope_key="scope-b"))
    run(
        "P7-05-cross-account",
        p,
        new,
        ff(actor="u2", cart="u2", scope_key="scope-b"),
        "plan cannot transfer across account/cart/view",
    )
    new = build_turn_context(snap(scope_key="scope-other"))
    run(
        "P7-06-cross-view",
        p,
        new,
        ff(scope_key="scope-other"),
        "plan cannot transfer across view",
    )
    new = build_turn_context(
        snap(cards=[], generation=2, chat_revision=6, cart_revision=3)
    )
    run(
        "P7-07-explicit-code-stale",
        p2,
        new,
        ff("view cart", generation=2, chat_revision=6, cart_revision=3),
        "explicit plan bound to original turn and revisions, not transferable",
    )
    run(
        "P7-08-policy-dairy",
        p,
        c,
        ff(menu=[dish(allergens=["dairy"])], rules={"allergens": ["dairy"]}),
        "fresh allergen conflict terminal refusal",
    )
    run(
        "P7-09-unverified-food",
        p,
        c,
        ff(rules={"unverified_food_restriction": True}),
        "fresh unresolved ingredient hold terminal refusal",
    )
    run(
        "P7-10-menu-closed",
        p,
        c,
        ff(menu=[dish(open=False, available=False)]),
        "fresh restaurant closure terminal refusal",
    )
    run(
        "P7-11-diet",
        p,
        c,
        ff(menu=[dish(veg_type="nonveg")], actor_diet="veg"),
        "fresh dietary conflict terminal refusal",
    )
    run("P7-12-hard-cap", p, c, ff(hard_cap=50), "fresh hard cap50 blocks92")
    run(
        "P7-13-fresh-saved-budget",
        p,
        c,
        ff(saved_budget=50, extra_budget=1000),
        "one-use extra never authorizes new edit",
    )
    run(
        "P7-14-typed-blocked-flag",
        p.model_copy(update={"blocked_reason": "food_policy_conflict_allergen"}),
        c,
        f,
        "inconsistent typed status/blocked_reason fail closed",
    )
    run(
        "P7-15-typed-invalid-count",
        p.model_copy(update={"quantity": "2"}),
        c,
        f,
        "malformed typed compiled count fails closed not exception",
    )
    fake = tc.CompileWouldMutate(
        status="hypothetical",
        reason="action_ready",
        operation="add",
        target_dish_id="D0505",
    )
    run(
        "P7-16-missing-proof-arithmetic",
        fake,
        c,
        f,
        "uncompiled hypothetical lacks origin and totals; must not write request",
    )
    # Actual resolver→compiler swap: no quantity in SwapAct by design; compiler
    # computes resulting qty from line, mapper must consume resulting_quantity.
    sw = {
        "kind": "swap",
        "target": lt(),
        "replacement": named("Masala Dosa"),
        "action_evidence": ev("swap"),
    }
    sc = snap(cards=[C2], lines=[own_line(quantity=2, line_total=184)])
    sf = ff(
        "swap Vada Pav for Masala Dosa",
        lines=[line(quantity=2, line_total=184)],
        saved_budget=1000,
    )
    sp, sctx, sf, _ = compile_actual("swap Vada Pav for Masala Dosa", sw, s=sc, f=sf)
    run(
        "P7-17-valid-swap",
        sp,
        sctx,
        sf,
        "real P1/P2/P3 eligible swap keeps qty2",
        lambda x: (
            write(x)
            and x.operation == "swap"
            and x.dish_id == "D0522"
            and x.quantity == 2
        ),
    )
    # Semantic authority transferred by chained actual P1→P2→P3.
    bad, bc, bf, _ = compile_actual(
        "Show Vada Pav options", act(named(), action="Show")
    )
    run(
        "P7-18-hostile-browse-to-add",
        bad,
        bc,
        bf,
        "read-only user cannot reach write request even with malicious valid model output",
    )
    bad, bc, bf, _ = compile_actual(
        "Add Vada Pav under ₹2", act(named(), action="Add", n=2)
    )
    run("P7-19-role-confusion", bad, bc, bf, "money must not become quantity")
    bad, bc, bf, _ = compile_actual(
        "add 2 of it", act(n=2), s=snap(spend=119, frame=browse_raw(spend=119))
    )
    run("P7-20-origin-budget", bad, bc, bf, "origin cap119 does not permit184")
    print(json.dumps({"summary": dict(Counter(x["verdict"] for x in rows))}))
    assert not [row for row in rows if row["verdict"] != "PASS"]
