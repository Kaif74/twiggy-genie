"""Keyboard and compact-layout regressions against a local demo build.

Each check starts a new guest context. No checkout is confirmed and no
off-origin requests are allowed. Invoked by browser_check.py after its smoke.
"""

from urllib.parse import urlsplit

from playwright.sync_api import Error, expect


def check_accessibility(browser, url):
    origin = url.rstrip("/")
    assert urlsplit(origin).hostname in {"localhost", "127.0.0.1", "::1"}, (
        "Accessibility checks require an isolated local demo"
    )
    failures = []

    def run(name, viewport, check):
        context = browser.new_context(viewport=viewport)
        context.route(
            "**/*",
            lambda route: route.continue_()
            if route.request.url.startswith(origin + "/")
            else route.abort(),
        )
        page = context.new_page()
        page.set_default_timeout(8000)
        try:
            page.goto(origin)
            expect(page.locator("header .location")).to_contain_text("Bengaluru")
            page.evaluate("document.fonts.ready")
            check(page)
            assert page.evaluate(
                "async () => (await (await fetch('/api/orders')).json()).length === 0"
            ), "Accessibility checks must not place an order"
            print("PASS accessibility:", name, flush=True)
        except (AssertionError, Error) as error:
            failures.append(f"{name}: {error}")
            print("FAIL accessibility:", name, flush=True)
        finally:
            context.close()

    desktop = {"width": 1440, "height": 900}
    mobile = {"width": 390, "height": 844}

    def open_with_keyboard(opener):
        opener.focus()
        opener.press("Enter")
        expect(opener.page.locator("dialog[open]")).to_be_visible()

    def expect_closed(page, opener):
        expect(page.locator("dialog[open]")).to_have_count(0)
        expect(opener).to_be_focused(timeout=2000)

    def focus_dialogs(page):
        for label in (
            "Explore menus",
            "My orders",
            "Group order",
            "Preferences",
        ):
            opener = page.locator(".sidebar").get_by_role(
                "button", name=label, exact=True
            )
            open_with_keyboard(opener)
            page.keyboard.press("Escape")
            expect_closed(page, opener)
        opener = page.locator(".sidebar .user")
        open_with_keyboard(opener)
        page.get_by_role("button", name="Close", exact=True).click()
        expect_closed(page, opener)
        opener = page.locator(".sidebar").get_by_role("button", name="Preferences")
        open_with_keyboard(opener)
        page.mouse.click(2, 2)  # Outside the centered native dialog.
        expect_closed(page, opener)

    def dialog_names(page):
        opener = page.locator(".sidebar").get_by_role("button", name="Explore menus")
        open_with_keyboard(opener)
        expect(page.get_by_role("dialog", name="Explore menus")).to_be_visible()
        page.keyboard.press("Escape")
        opener = page.locator(".sidebar").get_by_role("button", name="Preferences")
        open_with_keyboard(opener)
        expect(page.get_by_role("dialog", name="Your preferences")).to_be_visible()
        page.keyboard.press("Escape")

    def budget_name(page):
        opener = page.locator("aside.cart").get_by_role(
            "button", name="View order budget", exact=True
        )
        open_with_keyboard(opener)
        expect(page.get_by_role("dialog", name="Order budget")).to_be_visible()
        page.keyboard.press("Escape")
        expect_closed(page, opener)

    def search_name(page):
        open_with_keyboard(
            page.locator(".sidebar").get_by_role("button", name="Explore menus")
        )
        expect(
            page.locator("dialog[open]").get_by_label("Search dishes or restaurants")
        ).to_be_visible()
        page.keyboard.press("Escape")

    def mobile_focus(page):
        nav = page.get_by_role("button", name="Navigation", exact=True)
        cart = page.get_by_role("button", name="Open cart", exact=True)
        for opener in (nav, cart):
            open_with_keyboard(opener)
            page.keyboard.press("Escape")
            expect_closed(page, opener)

    def nested_mobile_focus(page):
        nav = page.get_by_role("button", name="Navigation", exact=True)
        open_with_keyboard(nav)
        page.locator("dialog[open]").get_by_role(
            "button", name="Preferences", exact=True
        ).click()
        expect(page.get_by_role("dialog", name="Your preferences")).to_be_visible()
        page.keyboard.press("Escape")
        expect_closed(page, nav)
        cart = page.get_by_role("button", name="Open cart", exact=True)
        open_with_keyboard(cart)
        page.locator("dialog[open]").get_by_role(
            "button", name="View order budget", exact=True
        ).click()
        expect(page.get_by_role("dialog", name="Order budget")).to_be_visible()
        page.get_by_role("button", name="Close", exact=True).click()
        expect_closed(page, cart)

    def hidden_opener_fallback(page):
        opener = page.locator(".sidebar").get_by_role("button", name="Preferences")
        open_with_keyboard(opener)
        page.set_viewport_size(mobile)
        expect(opener).to_be_hidden()
        page.keyboard.press("Escape")
        expect_closed(page, page.get_by_label("Message Genie"))

    def save_focus(page):
        opener = page.locator(".sidebar").get_by_role("button", name="Preferences")
        open_with_keyboard(opener)
        page.get_by_role("button", name="Save preferences", exact=True).click()
        expect_closed(page, opener)

    def header_fits(page):
        bounds = page.evaluate(
            """() => {
              const m=document.querySelector('main'), h=m.querySelector('header');
              const nodes=[...h.children];
              const badge=h.querySelector('.carttoggle em');
              if(badge) nodes.push(badge);
              return {
                main:[m.scrollWidth,m.clientWidth],
                header:[h.scrollWidth,h.clientWidth],
                viewport:innerWidth,
                controls:nodes.map(n=>{
                  const r=n.getBoundingClientRect();
                  return [Math.round(r.left*100)/100,Math.round(r.right*100)/100]
                })
              };
            }"""
        )
        assert bounds["main"][0] <= bounds["main"][1] + 1, bounds
        assert bounds["header"][0] <= bounds["header"][1] + 1, bounds
        assert all(
            left >= -0.5 and right <= bounds["viewport"] + 0.5
            for left, right in bounds["controls"]
        ), bounds

    def compact_badge(page):
        page.get_by_label("Message Genie").fill("add D0001")
        page.get_by_role("button", name="Send", exact=True).click()
        confirm = page.get_by_role("button", name="Confirm ₹343", exact=True)
        expect(confirm).to_be_visible(timeout=15000)
        expect(page.locator(".carttoggle em")).to_have_text("1")
        for width, height in ((320, 480), (320, 320), (390, 844)):
            page.set_viewport_size({"width": width, "height": height})
            header_fits(page)
            confirm.scroll_into_view_if_needed()
            confirm.click(trial=True)  # Reachability only, never confirm.
        page.get_by_role("button", name="No thanks", exact=True).click()

    def compact_city(page):
        page.locator("header .location").click()
        page.get_by_label("City").select_option("Hyderabad")
        page.get_by_role("button", name="Save preferences", exact=True).click()
        expect(page.locator("header .location")).to_contain_text("Hyderabad")
        page.set_viewport_size({"width": 320, "height": 480})
        header_fits(page)

    run("desktop modal Escape/Close/backdrop focus", desktop, focus_dialogs)
    run("named dialogs", desktop, dialog_names)
    run("named budget control", desktop, budget_name)
    run("explicit search label", desktop, search_name)
    run("mobile direct modal focus", mobile, mobile_focus)
    run("mobile nested modal return focus", mobile, nested_mobile_focus)
    run("hidden opener fallback after resize", desktop, hidden_opener_fallback)
    run("profile save return focus", desktop, save_focus)
    run("compact header/short viewport preview", mobile, compact_badge)
    run("compact header with Hyderabad", mobile, compact_city)

    assert not failures, "\n".join(failures)
