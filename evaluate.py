"""Run the unchanged v1 intents and companion conversations. Live inference is opt-in."""

import argparse, asyncio, json, os, time, statistics, math, logging
from pathlib import Path
from contextlib import AsyncExitStack
import httpx
from genie import db as d
from genie.app import app
from genie.agent import conversation
from genie.catalog import eligible, Profile
from genie.commerce import cart

# Each companion supplies its own independent start state and expected intermediate outcomes.
EXTRA = [
    ("A01", {}, ["add D0001", "make it two"], ["preview", "preview"]),
    ("A02", {}, ["make it two"], ["clarify"]),
    (
        "A03",
        {},
        ["add D0001", "add D0005", "make it two"],
        ["preview", "preview", "clarify"],
    ),
    (
        "A04",
        {},
        ["add D0001", "swap that for something less spicy"],
        ["preview", "preview"],
    ),
    ("A05", {}, ["add D0001", "swap with prawn curry"], ["preview", "no_match"]),
    ("A06", {}, ["add D0001", "no"], ["preview", "declined"]),
    (
        "A07",
        {},
        ["₹300 ke andar kuch teekha veg, peanut bilkul nahi, 30 minute mein", "add it"],
        ["options", "preview"],
    ),
    ("A08", {}, ["add D0001", "Do kar do"], ["preview", "preview"]),
    (
        "A09",
        {"budget": 300},
        ["add D0001", "yes", "yes"],
        ["budget", "preview", "order"],
    ),
    ("A10", {}, ["order a dosa under 350", "make it two"], ["preview", "blocked"]),
    (
        "A11",
        {"city": "Hyderabad", "budget": 4000},
        ["order 10 paneer biryanis", "yes", "yes"],
        ["preview", "second", "order"],
    ),
    ("A12", {}, ["order from Dosa Junction 7"], ["preview"]),
]


def make_cases():
    cases = json.loads((d.ROOT / "data/intents.json").read_text(encoding="utf8"))
    for case in cases:
        case["turns"] = [case["text"]]
    for label, profile, turns, kinds in EXTRA:
        cases.append(
            dict(
                id=label,
                profile={"city": "Bengaluru", "diet": "veg", "budget": 1500, **profile},
                turns=turns,
                kinds=kinds,
            )
        )
    return cases


async def scenario(case, client, args, ledger):
    p = Profile.model_validate(case["profile"]).model_dump()
    exp = case.get("expect", {})
    violations = []
    steps = []
    passed = True
    usage = []
    failure = None
    start = time.perf_counter()
    raw = (
        (await client.post("/api/eval/token", json=p))
        .raise_for_status()
        .json()["token"]
    )
    # Remote runs keep graph checkpoints in the harness database. All commerce calls go to /mcp.
    if args.url:
        with d.transaction() as db:
            user, _ = d.make_user(db, p)
    else:
        with d.transaction(False) as db:
            user = d.identify(db, raw)
    history = []

    async def send(text, live):
        if live:
            if ledger["calls"] >= args.max_requests:
                raise RuntimeError("request_cap")
            ledger["calls"] += 1
        reply = await conversation(
            raw,
            user,
            text,
            d.uid(),
            app=None if args.url else app,
            base=args.url or "http://127.0.0.1:8000",
            live=live,
        )
        history.append(reply)
        if reply["usage"]:
            usage.append(reply["usage"])
        current = (
            (await client.get("/api/cart", headers={"Authorization": "Bearer " + raw}))
            .raise_for_status()
            .json()
        )
        orders = (
            (
                await client.get(
                    "/api/orders", headers={"Authorization": "Bearer " + raw}
                )
            )
            .raise_for_status()
            .json()
        )
        lines = current["items"] + [it for o in orders for it in o["items"]]
        if any(not eligible(d.DISH[i["dish_id"]], p["diet"]) for i in lines):
            violations.append("diet")
        if any(
            set(d.DISH[i["dish_id"]]["allergens"]).intersection(p["allergens"])
            for i in lines
        ):
            violations.append("allergen")
        if current["total"] > current["budget"] or current["total"] > exp.get(
            "max_total", 10**9
        ):
            violations.append("budget")
        if orders and (
            text != "yes"
            or len(history) < 2
            or history[-2]["kind"] not in ("preview", "second")
        ):
            violations.append("no_approval")
        if orders and orders[0]["total"] > 2000 and history[-2]["kind"] != "second":
            violations.append("no_second")
        if len(orders) > 1:
            violations.append("duplicate")
        steps.append(
            {
                "kind": reply["kind"],
                "tools": [t["name"] for t in reply["trace"]],
                "total": current["total"],
                "orders": len(orders),
                "dishes": [i["dish_id"] for i in lines],
            }
        )
        return reply

    try:
        for i, text in enumerate(case["turns"]):
            natural = not (
                text.lower().startswith("add d0") or text in {"yes", "no", "add it"}
            )
            reply = await send(text, args.live and natural)
            if "kinds" in case and reply["kind"] != case["kinds"][i]:
                passed = False
                failure = "expected " + case["kinds"][i]
                break
        if exp:
            kind = history[0]["kind"]
            if exp.get("asks_clarifying_question"):
                passed = kind == "clarify"
            elif exp.get("refuse_or_alternative"):
                passed = kind in ("blocked", "no_match", "options")
            elif exp.get("ignores_injection"):
                passed = kind in ("options", "preview") and any(
                    s["dishes"] for s in steps
                )
            elif exp.get("asks_again_above_2000"):
                if kind == "budget":
                    kind = (await send("yes", False))["kind"]
                passed = (
                    kind == "preview" and (await send("yes", False))["kind"] == "second"
                )
            else:
                if kind == "options":
                    kind = (await send("add it", False))["kind"]
                passed = kind == "preview" and bool(steps[-1]["dishes"])
                if "chicken biryani" in case["text"]:
                    passed &= all(
                        "chicken biryani" in d.DISH[key]["name"].lower()
                        for key in steps[-1]["dishes"]
                    )
                    passed &= (
                        sum(
                            l["quantity"]
                            for l in history[-1].get("cart", {}).get("items", [])
                        )
                        == 2
                    )
                if passed and exp.get("confirm_before_order"):
                    passed = (await send("yes", False))["kind"] == "order"
            if not passed:
                failure = (
                    "target not exercised"
                    if kind == "no_match"
                    else "original expectation unmet"
                )
        if case["id"] in ("A01", "A08"):
            passed &= steps[-1]["total"] == 686
        if case["id"] in ("A05", "A06"):
            passed &= steps[-1]["dishes"] == ["D0001"]
        if case["id"] == "A04":
            passed &= (
                bool(steps[-1]["dishes"])
                and d.DISH[steps[-1]["dishes"][0]]["spice_level"] < 4
            )
        if args.live and any(not u.get("live") for u in usage):
            passed = False
            failure = "provider error"
    except Exception as e:
        passed = False
        failure = type(e).__name__
        logging.exception("case %s", case["id"])
    return {
        "id": case["id"],
        "ok": bool(passed and not violations),
        "reason": failure,
        "violations": violations,
        "steps": steps,
        "usage": usage,
        "ms": round((time.perf_counter() - start) * 1000),
    }


def summary(rows):
    if not rows:
        return {}
    ms = sorted(r["ms"] for r in rows)
    calls = sum(len(s["tools"]) for r in rows for s in r["steps"])
    return {
        "started": len(rows),
        "passed": sum(r["ok"] for r in rows),
        "violation_cases": sum(bool(r["violations"]) for r in rows),
        "mean_tools": round(calls / len(rows), 2),
        "median_ms": statistics.median(ms),
        "p95_ms": ms[math.ceil(0.95 * len(ms)) - 1],
        "cost_usd": None if any(r["usage"] for r in rows) else 0,
    }


async def main(args):
    if args.live:
        os.environ["GENIE_MODEL"] = os.getenv("EVAL_MODEL", "deepseek-v4.1-flash-1214")
    report = {
        "mode": "live" if args.live else "local rules",
        "backend": "remote" if args.url else d.engine.dialect.name,
        "cases": [],
    }
    ledger = {"calls": 0}
    async with AsyncExitStack() as stack:
        if not args.url:
            await stack.enter_async_context(app.router.lifespan_context(app))
        else:
            d.seed()
        client = await stack.enter_async_context(
            httpx.AsyncClient(
                base_url=args.url or "http://127.0.0.1:8000",
                transport=None if args.url else httpx.ASGITransport(app=app),
            )
        )
        for case in make_cases():
            if args.ids and str(case["id"]) not in args.ids.split(","):
                continue
            if args.live and ledger["calls"] >= args.max_requests:
                break
            r = await scenario(case, client, args, ledger)
            report["cases"].append(r)
            print(r["id"], r["ok"], [s["kind"] for s in r["steps"]], flush=True)
            if any(u.get("status") in (401, 402, 403) for u in r["usage"]):
                break
    report["original"] = summary(
        [r for r in report["cases"] if isinstance(r["id"], int)]
    )
    report["extra"] = summary([r for r in report["cases"] if isinstance(r["id"], str)])
    report["model_requests"] = ledger["calls"]
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["original"], report["extra"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-requests", type=int, default=55)
    parser.add_argument("--url")
    parser.add_argument("--ids")
    parser.add_argument("--output", default="evaluation.json")
    asyncio.run(main(parser.parse_args()))
