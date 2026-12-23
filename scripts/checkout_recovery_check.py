"""Browser regressions for interrupted checkout receipts, local simulations only."""

from urllib.parse import urlparse

from playwright.sync_api import expect


def check_interrupted_checkout(browser, url):
    assert urlparse(url).hostname in {"127.0.0.1", "localhost", "::1"}, (
        "Receipt fault-injection tests require a local simulator."
    )
    for mode in ("postcommit", "unavailable", "precommit", "eof"):
        check_mode(browser, url, mode)


def check_mode(browser, url, mode):
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors = []
    confirmations = []
    # Histories are per disposable guest. Do not reuse or modify another session.
    page.on("pageerror", lambda e: errors.append(str(e)))

    try:
        page.goto(url)
        page.get_by_text("Bengaluru", exact=True).first.wait_for()
        field = page.get_by_role("textbox", name="Message Genie")
        field.fill("add D0001")
        page.get_by_role("button", name="Send", exact=True).click()
        confirm = page.locator(".actions .primary")
        expect(confirm).to_be_visible(timeout=45000)

        def fail_order_read(route):
            route.fulfill(
                status=503,
                content_type="application/json",
                body='{"message":"Synthetic history outage"}',
            )

        def lose_receipt(route):
            body = route.request.post_data_json
            assert body["text"].lower() == "yes"
            confirmations.append(body["request_id"])
            if mode in {"postcommit", "unavailable"}:
                # Wait for the *real local simulator* to finish the checkout
                # transaction and produce its receipt before losing that receipt.
                response = route.fetch(timeout=60000)
                assert response.ok and '"kind": "order"' in response.text()
                if mode == "unavailable":
                    page.route("**/api/orders", fail_order_read)
                route.abort("failed")
            elif mode == "eof":
                route.fulfill(
                    status=200,
                    content_type="application/x-ndjson",
                    body='{"delta":"Interrupted reply"}\n',
                )
            else:
                route.abort("failed")

        page.route("**/api/chat", lose_receipt)
        confirm.click()
        expect(page.get_by_text("The reply was interrupted.", exact=False)).to_be_visible(
            timeout=45000
        )
        if mode == "unavailable":
            expect(page.get_by_text("Could not verify the last action.", exact=False)).to_be_visible(
                timeout=45000
            )
            page.get_by_role("button", name="My orders", exact=True).click()
            dialog = page.get_by_role("dialog")
            expect(dialog.get_by_text("Order history unavailable.", exact=False)).to_be_visible()
            expect(dialog.get_by_text("No orders yet.", exact=False)).to_have_count(0)
            expect(field).to_be_disabled()
            page.unroute("**/api/orders", fail_order_read)
            dialog.get_by_role("button", name="Retry status check").click()
            expect(dialog.locator(".order")).to_have_count(1, timeout=45000)
        else:
            expect(page.get_by_text("Order history and cart refreshed.", exact=False)).to_be_visible(
                timeout=45000
            )
            page.get_by_role("button", name="My orders", exact=True).click()

        dialog = page.get_by_role("dialog")
        if mode in {"postcommit", "unavailable"}:
            expect(dialog.locator(".order")).to_have_count(1, timeout=45000)
            assert len(page.request.get(url + "/api/orders").json()) == 1
        else:
            expect(dialog.get_by_text("No orders yet.", exact=False)).to_be_visible()
            assert page.request.get(url + "/api/orders").json() == []
        assert len(confirmations) == 1, "Readback must not replay the confirmation"
        page.unroute("**/api/chat", lose_receipt)

        if mode in {"precommit", "eof"}:
            expect(field).to_be_disabled()
            dialog.get_by_role("button", name="Close", exact=True).click()
            page.get_by_role("button", name="Review order").click()
            expect(confirm).to_be_visible(timeout=45000)
            confirm.click()
            expect(page.locator(".messages .order")).to_be_visible(timeout=45000)
            page.get_by_role("button", name="My orders", exact=True).click()
            dialog = page.get_by_role("dialog")
            expect(dialog.locator(".order")).to_have_count(1, timeout=45000)
        else:
            expect(field).to_be_disabled()
            assert page.request.get(url + "/api/cart").json()["items"] == []

        # Cancel exactly the intended synthetic order and verify persistence.
        dialog.get_by_role("button", name="Cancel order").click()
        expect(dialog.locator(".order p")).to_have_text("cancelled")
        history = page.request.get(url + "/api/orders").json()
        assert len(history) == 1 and history[0]["status"] == "CANCELLED"
        assert not errors, errors
        print("PASS interrupted checkout:", mode, flush=True)
    finally:
        page.close()
