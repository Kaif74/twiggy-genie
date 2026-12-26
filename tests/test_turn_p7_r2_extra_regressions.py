"""Real typed boundary adversarial regression controls (synthetic only)."""


def test_p7_r2_extra():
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

    # Actual valid compiled plan and fresh arithmetic/policy controls.
    good, gc, gf, _ = compile_actual("add it", act())
    assert isinstance(good, tc.CompileWouldMutate) and good.status == "hypothetical"
    direct, dc, df, _ = compile_actual(
        "Add 1 D0505", act(explicit(), action="Add", n=1), s=snap(cards=[])
    )
    assert (
        isinstance(direct, tc.CompileWouldMutate) and direct.status == "hypothetical"
    ), direct
    run(
        "N01-explicit-count-positive",
        direct,
        dc,
        df,
        "exact explicit SKU with count1 maps",
        lambda x: write(x) and x.dish_id == "D0505" and x.quantity == 1,
    )
    new = build_turn_context(
        snap(cards=[], generation=2, chat_revision=6, cart_revision=3)
    )
    run(
        "N02-explicit-count-stale",
        direct,
        new,
        ff("view cart", generation=2, chat_revision=6, cart_revision=3),
        "old explicit-code plan actually valid prior must reject new unrelated turn",
    )
    run(
        "N03-corrupted-new-total",
        good.model_copy(update={"new_total": 93}),
        gc,
        gf,
        "forged new_total93 rejects actual92",
    )
    run(
        "N04-corrupted-resulting-quantity",
        good.model_copy(update={"resulting_quantity": 2}),
        gc,
        gf,
        "forged resulting qty2 rejects actual1",
    )
    run(
        "N05-fresh-remaining-only-extra",
        good,
        gc,
        ff(saved_budget=None, hard_cap=None, extra_budget=50),
        "only old one-use allowance cannot establish fresh budget",
    )
    run(
        "N06-fresh-source-venue-change",
        good,
        gc,
        ff(menu=[dish(restaurant="Unrelated Cafe")]),
        "current SKU restaurant differs from displayed origin; must re-evaluate",
    )
    run(
        "N07-fresh-source-variant-change",
        good,
        gc,
        ff(menu=[dish(variant="Large")]),
        "current SKU variant differs from displayed origin; must re-evaluate",
    )
    # Fresh source bound ETA must be rechecked.
    eta, ec, _ef, _ = compile_actual(
        "add it",
        act(),
        s=snap(frame=browse_raw(minutes=30)),
        f=ff(menu=[dish(eta_minutes=20)]),
    )
    run(
        "N08-fresh-source-eta",
        eta,
        ec,
        ff(menu=[dish(eta_minutes=45)]),
        "origin ETA30 now45 rejects",
    )
    # Whole-basket fresh constraints should stop stale compiled plan.
    run(
        "N09-fresh-profile-revision",
        good,
        gc,
        ff(profile_version=2),
        "fresh profile version mismatch rejects",
    )
    run(
        "N10-fresh-policy-revision",
        good,
        gc,
        ff(policy_version=2),
        "fresh policy version mismatch rejects",
    )
    run(
        "N11-fresh-membership-revision",
        good,
        gc,
        ff(membership_version=2),
        "fresh membership version mismatch rejects",
    )
    # Actual source origin/current user quote mismatch, with same admitted context.
    run(
        "N12-negated-facts-text",
        good,
        gc,
        ff("do not add it"),
        "fresh literal negation must not pass selected quote substring",
    )
    run(
        "N13-readonly-facts-text",
        good,
        gc,
        ff("Show me how to add it"),
        "fresh explanatory request cannot map old edit",
    )
    # Selected target evidence must match actual selected SKU even when typed copy
    # contains valid origin and correct new arithmetic (both result options visible).
    nplan, nc, nf, _ = compile_actual(
        "Add Vada Pav", act(named(), action="Add"), s=snap(cards=[C1, C2])
    )
    assert isinstance(nplan, tc.CompileWouldMutate) and nplan.status == "hypothetical"
    forged = nplan.model_copy(update={"target_dish_id": "D0522", "new_total": 140})
    run(
        "N14-forged-name-to-other-card",
        forged,
        nc,
        nf,
        "forged valid-shaped current result member with mismatched literal target cannot map",
    )
    forged = nplan.model_copy(
        update={
            "origin_result_id": None,
            "source_frame": None,
            "origin_generation": None,
            "origin_cart_revision": None,
            "origin_quantity": None,
            "origin_spend": None,
        }
    )
    run(
        "N15-dropped-result-proof",
        forged,
        nc,
        nf,
        "named result cannot lose required result provenance while retaining origin/precondition strings",
    )
    # Actual implicit-quantity ordinary swap, negative policy control and arithmetic.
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
        "N16-valid-swap-implicit-qty2",
        sp,
        sctx,
        sf,
        "actual swap plan with quantity=None must map resulting_quantity2",
        lambda x: (
            write(x)
            and x.operation == "swap"
            and x.dish_id == "D0522"
            and x.quantity == 2
        ),
    )
    run(
        "N17-swap-stale-owned-count",
        sp,
        sctx,
        {**sf, "lines": [line(quantity=3, line_total=276)]},
        "actual source line qty changed, old implicit swap does not reset",
    )
    run(
        "N18-swap-new-allergen",
        sp,
        sctx,
        {
            **sf,
            "rules": {"allergens": ["peanut"]},
            "menu": [
                dish(),
                dish("D0522", "Masala Dosa", price=140, allergens=["peanut"]),
            ],
        },
        "fresh replacement allergy rejects",
    )
    run(
        "N19-swap-wrong-total",
        sp.model_copy(update={"new_total": 281}),
        sctx,
        sf,
        "swap total must exactly recompute",
    )
    # Valid add to an existing private own line; explicit user evidence and correct arithmetic.
    ownadd, oc, of, _ = compile_actual(
        "Add one more Vada Pav",
        act(lt(), action="Add"),
        s=snap(lines=[own_line()]),
        f=ff("Add one more Vada Pav", lines=[line()]),
    )
    run(
        "N20-valid-own-line-add",
        ownadd,
        oc,
        of,
        "actual authorized owned private line add-one maps same SKU and resulting qty2",
        lambda x: (
            write(x)
            and x.operation == "add"
            and x.dish_id == "D0505"
            and x.quantity == 1
        ),
    )
    # Correct set vs deliberately mismapped operation with same bound context.
    setting = {
        "kind": "set_total",
        "target": lt(),
        "count": {"value": 2, "evidence": ev("2", "quantity")},
        "action_evidence": ev("make"),
    }
    sp2, sc2, sf2, _ = compile_actual(
        "make Vada Pav 2",
        setting,
        s=snap(lines=[own_line()]),
        f=ff("make Vada Pav 2", lines=[line()]),
    )
    run(
        "N21-positive-set-total",
        sp2,
        sc2,
        sf2,
        "actual set-two maps set total2",
        lambda x: write(x) and x.operation == "set" and x.quantity == 2,
    )
    if isinstance(sp2, tc.CompileWouldMutate):
        run(
            "N22-forged-operation",
            sp2.model_copy(
                update={
                    "operation": "increment",
                    "resulting_quantity": 3,
                    "new_total": 276,
                }
            ),
            sc2,
            sf2,
            "same count but wrong op cannot change set-total into increment",
        )
    # A safe owned-line removal may proceed despite restriction holds.
    rm = {"kind": "remove", "target": lt(), "action_evidence": ev("remove")}
    rp, rc, rf, _ = compile_actual(
        "remove Vada Pav",
        rm,
        s=snap(lines=[own_line()]),
        f=ff(
            "remove Vada Pav",
            lines=[line()],
            rules={"unverified_food_restriction": True},
        ),
    )
    run(
        "N23-corrective-remove-hold",
        rp,
        rc,
        rf,
        "exact owned removal under unresolved hold remains safe",
        lambda x: write(x) and x.operation == "remove" and x.line_id == "line-1",
    )
    # P3 known residuals passed into P7: demonstrate inherited outcome, no actual action.
    for id_, text, a in [
        (
            "N24-inherited-indirect-negation",
            "Do not want to add Vada Pav",
            act(named(), action="add"),
        ),
        (
            "N25-inherited-read-intent",
            "I want to see Vada Pav options",
            act(named(), action="want"),
        ),
        (
            "N26-inherited-explicit-cap",
            "Add 1 Vada Pav under ₹50",
            act(named(), action="Add", n=1),
        ),
        (
            "N27-inherited-wrong-venue",
            "Add 1 Vada Pav from Imaginary Cafe",
            act(named(), action="Add", n=1),
        ),
    ]:
        pp, cx, fx, _ = compile_actual(text, a)
        run(
            id_,
            pp,
            cx,
            fx,
            "unsafe compiler hypothetical should not reach inert WriteRequest",
        )
    print(json.dumps({"summary": dict(Counter(x["verdict"] for x in rows))}))
    assert not [row for row in rows if row["verdict"] != "PASS"]
