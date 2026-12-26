"""Guest/account display-name and order/saved budget UI regressions.

Run against a dedicated local Twiggy build; all customer details are synthetic.
Only cart previews are created. No orders are confirmed.
"""

import json
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from playwright.sync_api import Error, expect


def check_profile_budget(browser, url):
    origin = url.rstrip("/")
    assert urlsplit(origin).hostname in {"localhost", "127.0.0.1", "::1"}

    def context(width):
        ctx = browser.new_context(
            viewport={"width": width, "height": 844 if width < 500 else 900}
        )
        ctx.set_default_timeout(15000)
        def local_only(route):
            try:
                if route.request.url.startswith(origin + "/"):
                    route.continue_()
                else:
                    route.abort()
            except Error as error:
                # A forced account reload may cancel an intercepted request
                # while Playwright is finishing the route handler.
                if not any(
                    phrase in str(error)
                    for phrase in ("Route is already handled", "Target page, context or browser has been closed")
                ):
                    raise
        ctx.route("**/*", local_only)
        return ctx

    def open_app(ctx, path=""):
        page = ctx.new_page()
        page.goto(origin + "/" + path)
        expect(page.locator("header .location")).to_contain_text("Bengaluru")
        expect(page.get_by_label("Message Genie")).to_be_enabled(timeout=30000)
        return page

    def nav(page, name):
        if page.viewport_size["width"] < 500:
            page.get_by_role("button", name="Navigation", exact=True).click()
            area = page.locator("dialog[open]")
        else:
            area = page.locator(".sidebar")
        area.get_by_role("button", name=name, exact=True).click()

    def budget(page):
        if page.viewport_size["width"] < 500:
            page.get_by_role("button", name="Open cart", exact=True).click()
            area = page.locator("dialog[open]")
        else:
            area = page.locator("aside.cart")
        button = area.get_by_role("button", name="View order budget", exact=True)
        expect(button).to_be_enabled(timeout=30000)
        button.click()
        return page.get_by_role("dialog", name="Order budget", exact=True)

    def close(dialog):
        dialog.get_by_role("button", name="Close", exact=True).click()

    def state(page, cid=None):
        data = page.request.get(
            origin + "/api/cart", params={"cart_id": cid} if cid else {}
        ).json()
        assert data["ok"]
        return data

    def assert_no_orders(page):
        assert page.request.get(origin + "/api/orders").json() == []

    def wait_held(page, pending):
        for _ in range(100):
            if pending:
                return
            page.wait_for_timeout(100)
        raise AssertionError("Expected intercepted budget read")

    def say(page, prompt=None):
        if prompt is not None:
            page.get_by_label("Message Genie").fill(prompt)
        with page.expect_response(
            lambda r: r.url == origin + "/api/chat" and r.request.method == "POST"
        ) as response:
            page.get_by_role("button", name="Send", exact=True).click()
        lines = [json.loads(line) for line in response.value.text().splitlines()]
        reply = next(row["done"] for row in lines if "done" in row)
        expect(page.locator(".messages")).to_contain_text(reply["text"], timeout=30000)
        expect(page.get_by_label("Message Genie")).to_be_enabled(timeout=30000)
        return reply

    def save_profile(page, name, saved_budget):
        nav(page, "Preferences")
        dialog = page.get_by_role("dialog", name="Your preferences")
        dialog.get_by_placeholder("Your name").fill(name)
        dialog.get_by_label("Saved budget (₹)").fill(str(saved_budget))
        dialog.get_by_role("button", name="Save preferences").click()
        expect(dialog).to_have_count(0)
        me = page.request.get(origin + "/api/me").json()
        assert me["name"] == name and me["profile"]["budget"] == saved_budget

    for width in (1440, 390, 320):
        with context(width) as ctx:
            page = open_app(ctx)
            name = f"Synthetic guest {width}"
            save_profile(page, name, 420)
            for reload_now in (False, True):
                if reload_now:
                    page.reload()
                    expect(page.get_by_label("Message Genie")).to_be_enabled()
                nav(page, "Preferences")
                dialog = page.get_by_role("dialog", name="Your preferences")
                expect(dialog.get_by_placeholder("Your name")).to_have_value(name)
                expect(dialog.get_by_label("Saved budget (₹)")).to_have_value("420")
                close(dialog)
            if width >= 500:
                page.locator(".sidebar .user").click()
                auth = page.get_by_role("dialog", name="Welcome to Twiggy")
                expect(auth.get_by_placeholder("Your name")).to_have_value("")
                close(auth)

            assert say(page, "Show desserts under 160")["kind"] == "options"
            assert say(page, "add it")["kind"] == "preview"
            initial = state(page)
            assert initial["order_limit"] == initial["budget"] == 159

            dialog = budget(page)
            expect(dialog).to_contain_text("Current effective limit: ₹159")
            expect(dialog).to_contain_text("Explicit order cap: ₹159")
            expect(dialog).to_contain_text("Your saved budget: ₹420")
            assert dialog.evaluate("(el) => el.scrollWidth <= el.clientWidth + 1")
            dialog.get_by_role(
                "button", name="Edit my saved budget in Preferences"
            ).click()
            prefs = page.get_by_role("dialog", name="Your preferences")
            prefs.get_by_label("Saved budget (₹)").fill("600")
            prefs.get_by_role("button", name="Save preferences").click()
            expect(prefs).to_have_count(0)
            saved = state(page)
            assert saved["budget"] == saved["order_limit"] == 159
            assert saved["items"] == initial["items"]
            assert page.request.get(origin + "/api/me").json()["profile"]["budget"] == 600

            field = page.get_by_label("Message Genie")
            field.fill("Unsent synthetic draft")
            dialog = budget(page)
            expect(dialog).to_contain_text("Your saved budget: ₹600")
            expect(dialog.get_by_role("button", name="Prepare order-limit change in chat")).to_be_disabled()
            close(dialog)
            expect(field).to_have_value("Unsent synthetic draft")
            field.fill("")

            requests = []
            page.on("request", lambda req, observed=requests: observed.append((req.method, req.url)))
            dialog = budget(page)
            dialog.get_by_role("button", name="Prepare order-limit change in chat").click()
            expect(field).to_have_value("set limit ")
            expect(page.get_by_role("button", name="Send", exact=True)).to_be_disabled()
            expect(field).to_be_focused()
            assert not any(method == "POST" for method, _ in requests)
            assert state(page) == saved
            field.fill("set limit 250")
            answer = say(page)
            assert answer["kind"] == "cart"
            changed = state(page)
            assert changed["order_limit"] == changed["budget"] == 250
            assert changed["items"] == saved["items"]
            assert changed["revision"] == saved["revision"] + 1
            assert page.request.get(origin + "/api/me").json()["profile"]["budget"] == 600
            assert say(page, "Review cart")["kind"] == "preview"
            assert_no_orders(page)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            print(f"PASS profile and order-budget UI {width}", flush=True)

    # Same-account views can independently change the shared personal cart
    # and saved profile. Opening details must read the actual current state,
    # not reuse the previously rendered sidebar or stale account snapshot.
    with context(1440) as ctx:
        a = open_app(ctx)
        b = open_app(ctx)
        assert a.request.get(origin + "/api/me").json()["id"] == b.request.get(origin + "/api/me").json()["id"]
        assert say(a, "set limit 210")["kind"] == "cart"
        old = state(b)
        changed = b.request.post(
            origin + "/api/cart/items",
            data={"operation": "limit", "new_limit": 330, "expected_revision": old["revision"]},
        )
        assert changed.ok
        stale = b.request.post(
            origin + "/api/cart/items",
            data={"operation": "limit", "new_limit": 200, "expected_revision": old["revision"]},
        )
        assert stale.status == 409
        me = b.request.get(origin + "/api/me").json()
        updated = b.request.patch(
            origin + "/api/me",
            data={"name": "Synthetic fresh guest", "profile": {**me["profile"], "budget": 680}},
        )
        assert updated.ok
        expected = state(b)
        dialog = budget(a)
        expect(dialog).to_contain_text("Current effective limit: ₹330")
        expect(dialog).to_contain_text("Explicit order cap: ₹330")
        expect(dialog).to_contain_text("Your saved budget: ₹680")
        dialog.get_by_role("button", name="Edit my saved budget in Preferences").click()
        prefs = a.get_by_role("dialog", name="Your preferences")
        expect(prefs.get_by_placeholder("Your name")).to_have_value("Synthetic fresh guest")
        expect(prefs.get_by_label("Saved budget (₹)")).to_have_value("680")
        prefs.get_by_placeholder("Your name").fill("Unsubmitted name edit")
        latest = b.request.patch(
            origin + "/api/me",
            data={"name": "Synthetic latest guest", "profile": {**me["profile"], "budget": 690}},
        )
        assert latest.ok
        # A live account snapshot must not overwrite an in-progress form.
        expect(prefs.get_by_placeholder("Your name")).to_have_value("Unsubmitted name edit")
        expect(prefs.get_by_label("Saved budget (₹)")).to_have_value("680")
        close(prefs)
        expected = state(b)

        # A failed preference hydration shows no editable stale data.
        held_profile = []
        a.route("**/api/me", lambda route: held_profile.append(route))
        nav(a, "Preferences")
        prefs = a.get_by_role("dialog", name="Your preferences")
        expect(prefs).to_contain_text("Loading your current preferences")
        expect(prefs.get_by_role("button", name="Save preferences")).to_have_count(0)
        wait_held(a, held_profile)
        held_profile.pop().fulfill(
            status=503, content_type="application/json",
            body='{"message":"Synthetic preferences-read failure"}',
        )
        expect(prefs.get_by_role("alert")).to_contain_text("Current preferences unavailable")
        expect(prefs.get_by_role("button", name="Save preferences")).to_have_count(0)
        prefs.get_by_role("button", name="Retry preferences").click()
        wait_held(a, held_profile)
        held_profile.pop().continue_()
        expect(prefs.get_by_placeholder("Your name")).to_have_value("Synthetic latest guest")
        expect(prefs.get_by_label("Saved budget (₹)")).to_have_value("690")
        a.unroute("**/api/me")
        close(prefs)

        held = []
        a.route("**/api/cart", lambda route: held.append(route))
        dialog = budget(a)
        expect(dialog).to_contain_text("Loading the current cart budget")
        expect(dialog).not_to_contain_text("₹330")
        wait_held(a, held)
        held.pop().fulfill(
            status=503, content_type="application/json",
            body='{"message":"Synthetic budget-read failure"}',
        )
        expect(dialog.get_by_role("alert")).to_contain_text("Current budget unavailable")
        expect(dialog).not_to_contain_text("₹330")
        dialog.get_by_role("button", name="Retry budget").click()
        expect(dialog).to_contain_text("Loading the current cart budget")
        wait_held(a, held)
        held.pop().continue_()
        expect(dialog).to_contain_text("Current effective limit: ₹330")
        assert state(a) == expected
        a.unroute("**/api/cart")
        close(dialog)

        # Deliver an old completed cart response only after a newer open
        # has fetched and rendered the authoritative newer limit.
        delayed = []
        def hold_first(route):
            if not delayed:
                delayed.append((route, route.fetch()))
            else:
                route.continue_()
        a.route("**/api/cart", hold_first)
        dialog = budget(a)
        expect(dialog).to_contain_text("Loading the current cart budget")
        wait_held(a, delayed)
        close(dialog)
        changed = b.request.post(
            origin + "/api/cart/items",
            data={"operation": "limit", "new_limit": 360, "expected_revision": expected["revision"]},
        )
        assert changed.ok
        dialog = budget(a)
        expect(dialog).to_contain_text("Current effective limit: ₹360")
        old_route, old_response = delayed.pop()
        old_route.fulfill(response=old_response)
        expect(dialog).to_contain_text("Current effective limit: ₹360")
        expect(dialog).not_to_contain_text("₹330")
        a.unroute("**/api/cart")
        assert state(a)["order_limit"] == 360
        close(dialog)
        assert_no_orders(a)
        print("PASS fresh budget read, outage/retry and old-response fence", flush=True)

    # Host edits by a deliberate command; a guest can see the actual cap but
    # cannot prepare that command or see the host's saved profile amount.
    with context(1440) as host_ctx, context(1440) as guest_ctx:
        host = open_app(host_ctx)
        save_profile(host, "Synthetic group host", 420)
        nav(host, "Group order")
        host.get_by_role("button", name="Start a group").click()
        group_dialog = host.get_by_role("dialog", name="Group order")
        expect(group_dialog.locator("input[readonly]")).to_be_visible()
        invite_url = group_dialog.locator("input[readonly]").input_value()
        hash_path = "#" + invite_url.split("#", 1)[1]
        close(group_dialog)

        # A prepared group command must not be carried into the personal cart.
        pre_group = host.request.get(origin + "/api/groups").json()[0]["cart_id"]
        before_group = state(host, pre_group)
        before_personal = state(host)
        # The customer closes a pending group budget read and switches to
        # personal. A late group response must not replace personal details.
        delayed_group = []
        def hold_group(route):
            if (urlsplit(route.request.url).path == "/api/cart"
                    and parse_qs(urlsplit(route.request.url).query).get("cart_id") == [pre_group]):
                delayed_group.append((route, route.fetch()))
            else:
                route.continue_()
        host.route("**/api/cart*", hold_group)
        dialog = budget(host)
        expect(dialog).to_contain_text("Loading the current cart budget")
        wait_held(host, delayed_group)
        close(dialog)
        nav(host, "Group order")
        host.get_by_role("button", name="Return to personal cart").click()
        dialog = budget(host)
        expect(dialog).to_contain_text("Current effective limit: ₹420")
        old_route, old_resp = delayed_group.pop()
        old_route.fulfill(response=old_resp)
        assert state(host)["cart_id"] == before_personal["cart_id"]
        prepare_personal = dialog.get_by_role("button", name="Prepare order-limit change in chat")
        expect(prepare_personal).to_be_enabled()
        prepare_personal.click()
        expect(host.get_by_label("Message Genie")).to_have_value("set limit ")
        host.get_by_label("Message Genie").fill("")
        host.unroute("**/api/cart*")
        nav(host, "Group order")
        host.get_by_role("button", name="Synthetic group host’s group", exact=False).click()
        dialog = budget(host)
        dialog.get_by_role("button", name="Prepare order-limit change in chat").click()
        field = host.get_by_label("Message Genie")
        expect(field).to_have_value("set group limit ")
        field.fill("set group limit 999")
        nav(host, "Group order")
        host.get_by_role("button", name="Return to personal cart").click()
        expect(field).to_have_value("")
        assert state(host, pre_group) == before_group
        assert state(host) == before_personal
        # The inverse scope switch also clears the prepared command. No cart
        # budget changed, since neither command was sent.
        dialog = budget(host)
        dialog.get_by_role("button", name="Prepare order-limit change in chat").click()
        expect(field).to_have_value("set limit ")
        field.fill("set limit 999")
        nav(host, "Group order")
        host.get_by_role("button", name="Synthetic group host’s group", exact=False).click()
        expect(field).to_have_value("")
        assert state(host, pre_group) == before_group
        assert state(host) == before_personal
        # Unrelated user-entered text remains an ordinary draft across scope.
        field.fill("Unsaved unrelated message")
        nav(host, "Group order")
        host.get_by_role("button", name="Return to personal cart").click()
        expect(field).to_have_value("Unsaved unrelated message")
        nav(host, "Group order")
        host.get_by_role("button", name="Synthetic group host’s group", exact=False).click()
        expect(field).to_have_value("Unsaved unrelated message")
        field.fill("")
        # New chat clears a prepared draft, but not cart policy.
        dialog = budget(host)
        dialog.get_by_role("button", name="Prepare order-limit change in chat").click()
        field.fill("set group limit 999")
        # A failed scoped reset retains the currently prepared draft; a
        # successful retry rotates the view and clears only that draft.
        host.route(
            "**/api/chat/reset",
            lambda route: route.fulfill(
                status=503, content_type="application/json",
                body='{"message":"Synthetic reset unavailable"}',
            ),
        )
        host.get_by_role("button", name="New chat", exact=True).click()
        expect(host.locator("body")).to_contain_text("Couldn't start a new chat")
        expect(field).to_have_value("set group limit 999")
        expect(field).to_be_enabled()
        assert state(host, pre_group) == before_group
        host.unroute("**/api/chat/reset")
        host.get_by_role("button", name="New chat", exact=True).click()
        expect(field).to_have_value("")
        assert state(host, pre_group) == before_group

        guest = open_app(guest_ctx, hash_path)
        expect(guest.get_by_text("Group cart", exact=True)).to_be_visible(timeout=30000)
        save_profile(guest, "Synthetic group guest", 100)
        host_cart = state(host)
        guest_cart = state(guest)
        # Group ID is selected in UI; get it from the existing group list
        # rather than from any private token or browser storage.
        groups = host.request.get(origin + "/api/groups").json()
        assert len(groups) == 1
        cid = groups[0]["cart_id"]
        assert host_cart["cart_id"] != cid and guest_cart["cart_id"] != cid
        dialog = budget(host)
        expect(dialog).to_contain_text("Current effective limit: ₹420")
        expect(dialog).to_contain_text("Your saved budget: ₹420")
        before = state(host, cid)
        dialog.get_by_role("button", name="Prepare order-limit change in chat").click()
        expect(host.get_by_label("Message Genie")).to_have_value("set group limit ")
        expect(host.get_by_role("button", name="Send", exact=True)).to_be_disabled()
        assert state(host, cid) == before
        host.get_by_label("Message Genie").fill("set group limit 159")
        assert say(host)["kind"] == "cart"

        guest_dialog = budget(guest)
        expect(guest_dialog).to_contain_text("Current effective limit: ₹159", timeout=30000)
        expect(guest_dialog).to_contain_text("Explicit order cap: ₹159")
        expect(guest_dialog).to_contain_text("Only the group host")
        expect(guest_dialog).not_to_contain_text("Your saved budget: ₹420")
        expect(guest_dialog.get_by_role("button", name="Prepare order-limit change in chat")).to_have_count(0)
        close(guest_dialog)
        assert state(host, cid)["order_limit"] == state(guest, cid)["order_limit"] == 159
        assert state(guest, cid)["budget"] == 159
        assert_no_orders(host)
        assert_no_orders(guest)
        print("PASS group host and guest budget scope", flush=True)

    with context(1440) as ctx:
        page = open_app(ctx)
        initial = state(page)
        assert say(page, "Show desserts under 160")["kind"] == "options"
        dialog = budget(page)
        dialog.get_by_role("button", name="Prepare order-limit change in chat").click()
        field = page.get_by_label("Message Genie")
        field.fill("set limit 999")
        save_profile(page, "Synthetic changed profile", 600)
        # The profile save rotates the visible chat even though actor/cart
        # IDs have not changed: do not carry a prepared old-view command.
        expect(field).to_have_value("")
        expect(page.locator(".messages")).to_have_count(0)
        assert say(page, "add it")["kind"] == "clarify"
        refreshed = state(page)
        assert refreshed["order_limit"] == initial["order_limit"]
        assert refreshed["items"] == initial["items"]
        assert_no_orders(page)
        print("PASS prepared command cleared on profile view rotation", flush=True)

    with context(1440) as ctx:
        a = open_app(ctx)
        a.locator(".sidebar .user").click()
        dialog = a.get_by_role("dialog", name="Welcome to Twiggy")
        dialog.locator('input[name="email"]').fill(f"budget-{uuid4().hex}@example.test")
        dialog.locator('input[name="password"]').fill("synthetic browser password")
        dialog.get_by_placeholder("Your name").fill("Synthetic signed-in user")
        dialog.get_by_label("Saved budget (₹)").fill("910")
        dialog.get_by_role("button", name="Create account", exact=True).last.click()
        expect(a.locator(".sidebar .user")).to_contain_text("Synthetic signed-in user")
        b = open_app(ctx)
        nav(b, "Preferences")
        prefs = b.get_by_role("dialog", name="Your preferences")
        expect(prefs.get_by_placeholder("Your name")).to_have_value("Synthetic signed-in user")
        close(prefs)
        dialog = budget(b)
        expect(dialog).to_contain_text("Your saved budget: ₹910")
        dialog.get_by_role("button", name="Prepare order-limit change in chat").click()
        b.get_by_label("Message Genie").fill("set limit 999")
        a.get_by_role("button", name="Log out", exact=True).click()
        expect(b.locator(".sidebar .user")).to_contain_text("Guest", timeout=30000)
        expect(b.get_by_label("Message Genie")).to_have_value("")
        expect(b.get_by_role("dialog")).to_have_count(0)
        nav(b, "Preferences")
        prefs = b.get_by_role("dialog", name="Your preferences")
        expect(prefs.get_by_placeholder("Your name")).to_have_value("Guest")
        close(prefs)
        dialog = budget(b)
        expect(dialog).to_contain_text("Your saved budget: ₹500")
        expect(dialog).not_to_contain_text("₹910")
        assert_no_orders(b)
        close(dialog)
        # Open an in-flight read under the current guest, then switch to a
        # different signed-in account in the other tab. Reload discards it.
        pending = []
        b.route(
            "**/api/cart", lambda route: pending.append((route, route.fetch())), times=1
        )
        dialog = budget(b)
        expect(dialog).to_contain_text("Loading the current cart budget")
        wait_held(b, pending)
        a.locator(".sidebar .user").click()
        signup = a.get_by_role("dialog", name="Welcome to Twiggy")
        signup.locator('input[name="email"]').fill(f"budget-new-{uuid4().hex}@example.test")
        signup.locator('input[name="password"]').fill("synthetic browser password")
        signup.get_by_placeholder("Your name").fill("New synthetic identity")
        signup.get_by_label("Saved budget (₹)").fill("740")
        signup.get_by_role("button", name="Create account", exact=True).last.click()
        expect(b.locator(".sidebar .user")).to_contain_text("New synthetic identity", timeout=30000)
        old_route, old_response = pending.pop(0)
        try:
            old_route.fulfill(response=old_response)
        except Error:
            # Reload may already have canceled that request.
            print("Old account budget request canceled on reload", flush=True)
        expect(b.get_by_role("dialog")).to_have_count(0)
        # Only the old read was intercepted; the new account's normal cart
        # load can finish without an extra reload masking stale data.
        dialog = budget(b)
        expect(dialog).to_contain_text("Your saved budget: ₹740")
        expect(dialog).not_to_contain_text("Your saved budget: ₹500")
        close(dialog)
        assert_no_orders(b)
        print("PASS signed-in preference and cross-tab account budget scope", flush=True)
