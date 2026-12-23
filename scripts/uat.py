"""Opt-in acceptance checks for the Twiggy simulator. No model prompts or real orders."""

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from verify_mcp import verify

PUBLIC = "https://twiggy-genie-a4yq.onrender.com"


def journey(origin, width, height, out, record):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL") or None)
        page = browser.new_page(viewport={"width": width, "height": height})
        page.set_default_timeout(30000)
        errors = []
        page.on("pageerror", lambda _: errors.append("page error"))
        try:
            record["step"] = "guest entry"
            response = page.goto(origin, timeout=120000)
            if not response or not response.ok or page.url.rstrip("/") != origin:
                raise RuntimeError("unexpected landing page")
            field = page.get_by_label("Message Genie")
            field.wait_for()
            record["step"] = "preview one D0001"
            field.fill("add D0001")
            page.get_by_role("button", name="Send", exact=True).click()
            confirm = page.locator(".actions .primary")
            expect(confirm).to_have_text("Confirm ₹343", timeout=30000)
            if page.evaluate("document.documentElement.scrollWidth > innerWidth"):
                raise RuntimeError("horizontal overflow")
            page.screenshot(path=out / f"preview-{width}.png")
            record["step"] = "verify no premature order and exact cart"

            def read(path):
                result = page.request.get(origin + "/api/" + path)
                if not result.ok:
                    raise RuntimeError("state check failed")
                return result.json()

            cart = read("cart")
            if (
                read("orders")
                or cart["total"] != 343
                or [(i["dish_id"], i["quantity"]) for i in cart["items"]]
                != [("D0001", 1)]
            ):
                raise RuntimeError("unexpected pre-checkout state")
            record["step"] = "single confirmation"
            confirm.click()
            order = page.locator(".messages .order")
            expect(order).to_be_visible(timeout=20000)
            record["step"] = "cancel"
            order.locator("button").click()
            expect(order.locator("p")).to_have_text("cancelled", timeout=15000)
            record["step"] = "reload and check stored outcome"
            page.reload(timeout=60000)
            field.wait_for()
            orders = read("orders")
            if (
                len(orders) != 1
                or orders[0]["status"] != "CANCELLED"
                or orders[0]["total"] != 343
                or read("cart")["items"]
            ):
                raise RuntimeError("stored outcome mismatch")
            if errors:
                raise RuntimeError("uncaught browser error")
        except Exception:
            if page.url.startswith(origin + "/"):
                page.screenshot(path=out / f"failure-{width}.png", timeout=5000)
            raise
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=["all", "desktop", "mobile", "mcp"], default="all"
    )
    parser.add_argument(
        "--local", action="store_true", help="Use the local demo on port 8031"
    )
    args = parser.parse_args()
    origin = "http://127.0.0.1:8031" if args.local else PUBLIC
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("test-results") / stamp
    out.mkdir(parents=True)
    report = {"target": origin, "utc": stamp, "results": []}
    print(out, flush=True)
    for name, w, h in [("desktop", 1440, 900), ("mobile", 390, 844), ("mcp", 0, 0)]:
        if args.suite not in ("all", name):
            continue
        row = {"suite": name, "step": "launch", "status": "PASS"}
        start = time.monotonic()
        try:
            if name == "mcp":
                row["step"] = "MCP contract (see last console checkpoint)"
                asyncio.run(verify(origin))
            else:
                journey(origin, w, h, out, row)
        except Exception as error:  # noqa: BLE001 - isolate suites and omit sensitive exception bodies
            row.update(status="FAIL", error=type(error).__name__)
        row["seconds"] = round(time.monotonic() - start, 2)
        report["results"].append(row)
        print(row, flush=True)
        (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.exit(int(any(r["status"] == "FAIL" for r in report["results"])))


if __name__ == "__main__":
    main()
