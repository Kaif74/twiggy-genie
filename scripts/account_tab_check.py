"""Local two-tab account-switch regression using disposable synthetic users."""

from uuid import uuid4

from playwright.sync_api import Error, expect


def check_account_tabs(browser, url):
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    context.set_default_timeout(30000)
    a, b = context.new_page(), context.new_page()
    passphrase = "synthetic browser password"
    email_a = f"tab-a-{uuid4().hex}@example.test"
    email_b = f"tab-b-{uuid4().hex}@example.test"
    errors = []
    for page in (a, b):
        page.on("pageerror", lambda e: errors.append(str(e)))

    def create(page, name, email):
        page.get_by_role("button", name="Sign in or join").click()
        dialog = page.locator("dialog[open]")
        dialog.locator('input[name="email"]').fill(email)
        dialog.locator('input[name="password"]').fill(passphrase)
        dialog.get_by_placeholder("Your name").fill(name)
        dialog.locator("button.primary").click()
        expect(page.locator(".userbottom .user").filter(has_text=name)).to_be_visible(
            timeout=30000
        )

    def profile(page):
        page.get_by_role("button", name="Preferences", exact=True).click()
        return page.locator("dialog[open]")

    try:
        a.goto(url)
        expect(a.locator(".userbottom .user")).to_contain_text("Guest", timeout=30000)
        create(a, "Synthetic A", email_a)
        b.goto(url)
        expect(b.locator(".userbottom .user")).to_contain_text(
            "Synthetic A", timeout=30000
        )
        pending = profile(b)
        pending.get_by_placeholder("Your name").fill("Unsaved A")
        pending.get_by_placeholder("Any").fill("Unsaved A cuisine")
        a.get_by_role("button", name="Log out", exact=True).click()
        for page in (a, b):
            expect(page.locator(".userbottom .user")).to_contain_text(
                "Guest", timeout=30000
            )
        expect(b.locator("dialog[open]")).to_have_count(0, timeout=30000)
        assert (
            a.request.get(url + "/api/me").json()["id"]
            == b.request.get(url + "/api/me").json()["id"]
        )
        create(a, "Synthetic B", email_b)
        expect(b.locator(".userbottom .user")).to_contain_text(
            "Synthetic B", timeout=30000
        )
        prefs = profile(b)
        expect(prefs.get_by_placeholder("Your name")).to_have_value("Synthetic B")
        expect(prefs.get_by_placeholder("Any")).not_to_have_value("Unsaved A cuisine")
        prefs.get_by_placeholder("Your name").fill("Synthetic B edited")
        prefs.get_by_placeholder("Any").fill("Synthetic B cuisine")
        prefs.get_by_role("button", name="Save preferences").click()
        expect(b.locator(".userbottom .user")).to_contain_text(
            "Synthetic B edited", timeout=30000
        )
        b.reload()
        expect(b.locator(".userbottom .user")).to_contain_text(
            "Synthetic B edited", timeout=30000
        )
        assert (
            b.request.get(url + "/api/me").json()["preferences"]["cuisine"]
            == "Synthetic B cuisine"
        )
        a.get_by_role("button", name="Log out", exact=True).click()
        expect(b.locator(".userbottom .user")).to_contain_text("Guest", timeout=30000)
        a.get_by_role("button", name="Sign in or join").click()
        dialog = a.locator("dialog[open]")
        dialog.get_by_role("button", name="Log in", exact=True).click()
        dialog.locator('input[name="email"]').fill(email_a)
        dialog.locator('input[name="password"]').fill("deliberately wrong")
        dialog.locator("button.primary").click()
        expect(dialog.get_by_role("alert")).to_contain_text(
            "Check your email and password", timeout=30000
        )
        dialog.locator('input[name="password"]').fill(passphrase)
        dialog.locator("button.primary").click()
        expect(b.locator(".userbottom .user")).to_contain_text(
            "Synthetic A", timeout=30000
        )
        assert (
            b.request.get(url + "/api/me").json()["preferences"].get("cuisine", "")
            == ""
        )
        assert b.request.get(url + "/api/orders").json() == []
        # An account switch wins over a pending reset from an old view.
        field = b.get_by_label("Message Genie")
        field.fill("Show dosa")
        with b.expect_response(lambda response: response.url.endswith("/api/chat")) as sent:
            b.get_by_role("button", name="Send", exact=True).click()
        assert sent.value.ok
        expect(field).to_be_enabled()
        held_reset = []
        b.route("**/api/chat/reset", lambda route: held_reset.append((route, route.fetch())))
        b.locator(".sidebar").get_by_role("button", name="New chat", exact=True).click()
        expect(field).to_be_disabled()
        expect(b.locator(".sidebar").get_by_role("button", name="Explore menus", exact=True)).to_be_disabled()
        for _ in range(100):
            if held_reset:
                break
            b.wait_for_timeout(50)
        assert len(held_reset) == 1 and held_reset[0][1].ok
        a.get_by_role("button", name="Log out", exact=True).click()
        expect(b.locator(".userbottom .user")).to_contain_text("Guest", timeout=30000)
        route, response = held_reset.pop()
        try:
            route.fulfill(response=response)
        except Error:
            # Account invalidation reload already canceled the old request.
            pass
        b.unroute("**/api/chat/reset")
        expect(field).to_be_enabled()
        browse = b.locator(".sidebar").get_by_role("button", name="Explore menus", exact=True)
        expect(browse).to_be_enabled()
        browse.click()
        current = b.get_by_role("dialog", name="Explore menus", exact=True)
        expect(current).to_be_visible()
        current.get_by_role("button", name="Close", exact=True).click()
        assert b.request.get(url + "/api/cart").json()["items"] == []
        assert b.request.get(url + "/api/orders").json() == []
        assert not errors, errors
        print("PASS account switch during held scoped reset", flush=True)
        print("PASS two-tab logout, signup, login, profile integrity", flush=True)
    finally:
        context.close()
