"""Browser regression for same-document invite navigation in a local test app."""

from urllib.parse import urlsplit

from playwright.sync_api import Error, expect


def check_group_invites(browser, url):
    # Use separate test-only private contexts, no checkout or real data.
    host = browser.new_context(viewport={"width": 1440, "height": 900})
    guest = browser.new_context(viewport={"width": 1440, "height": 900})
    fresh = browser.new_context(viewport={"width": 1440, "height": 900})
    try:
        host_page = host.new_page()
        guest_page = guest.new_page()
        for page in (host_page, guest_page):
            page.goto(url)
            page.get_by_text("Bengaluru", exact=True).first.wait_for()

        host_page.get_by_role("button", name="Group order", exact=True).click()
        dialog = host_page.locator("dialog[open]")
        dialog.get_by_role("button", name="Start a group", exact=True).click()
        invite = dialog.locator("input[readonly]").input_value(timeout=15000)
        expected = urlsplit(url)
        actual = urlsplit(invite)
        assert (actual.scheme, actual.netloc) == (expected.scheme, expected.netloc)
        dialog.get_by_role("button", name="Close", exact=True).click()

        for page in (guest_page, fresh.new_page()):
            joins = []

            def count_join(request, observed=joins):
                if (
                    request.method == "POST"
                    and urlsplit(request.url).path == "/api/groups/join"
                ):
                    observed.append(True)

            page.on("request", count_join)
            try:
                page.goto(invite, wait_until="domcontentloaded")
            except Error:
                # Never expose the private invite code in navigation errors.
                raise AssertionError("Test invite navigation failed.") from None
            expect(page.get_by_text("Group cart", exact=True)).to_be_visible(
                timeout=15000
            )
            assert page.evaluate("location.hash.length") == 0
            assert len(joins) == 1
            # A repeated hashchange without an invite must not submit again.
            page.evaluate("dispatchEvent(new Event('hashchange'))")
            page.wait_for_timeout(100)
            assert len(joins) == 1
            assert len(page.request.get(url.rstrip("/") + "/api/groups").json()) == 1
            assert page.request.get(url.rstrip("/") + "/api/orders").json() == []
            page.remove_listener("request", count_join)
        assert host_page.request.get(url.rstrip("/") + "/api/orders").json() == []
        print("PASS same-document and full-navigation group invites", flush=True)
    finally:
        fresh.close()
        guest.close()
        host.close()
