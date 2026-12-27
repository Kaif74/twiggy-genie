"""Desktop rail and panel-edge controls preserve cart, chat and mobile drawers."""

from urllib.parse import urlsplit

from playwright.sync_api import expect


def check_pane_collapse(browser, url):
    origin = urlsplit(url)
    assert origin.hostname in {"localhost", "127.0.0.1", "::1"}
    context = browser.new_context(viewport={"width": 1920, "height": 1080})
    page = context.new_page()
    faults = []
    external = []
    page.on("pageerror", lambda error: faults.append(str(error)))

    def local_only(route):
        target = urlsplit(route.request.url)
        if (target.scheme, target.netloc) == (origin.scheme, origin.netloc):
            route.continue_()
        else:
            external.append(target.netloc)
            route.abort()

    context.route("**/*", local_only)
    try:
        page.goto(url)
        page.get_by_text("Bengaluru", exact=True).first.wait_for()
        nav = page.locator("#workspace-navigation")
        cart = page.locator("#workspace-cart")
        main = page.locator(".shell > main")
        left = page.locator(".navigation-pane-toggle")
        right = page.locator(".cart-pane-toggle")
        drawer = page.get_by_role("button", name="Navigation", exact=True)
        cart_drawer = page.get_by_role("button", name="Open cart", exact=True)
        field = page.get_by_role("textbox", name="Message Genie")

        def width(loc):
            return loc.evaluate("(node) => node.getBoundingClientRect().width")

        def no_overflow():
            assert page.evaluate(
                """() => document.documentElement.scrollWidth <= innerWidth + 1
                && [...document.querySelectorAll('.shell > main, .shell > main > header, .shell > aside')]
                   .filter(el => el.getClientRects().length)
                   .every(el => el.scrollWidth <= el.clientWidth + 1)"""
            )

        def state(toggle, pane, expanded, label, pane_id):
            expect(toggle).to_have_attribute("aria-expanded", str(expanded).lower())
            expect(toggle).to_have_attribute("aria-controls", pane_id)
            expect(toggle).to_have_accessible_name(label)
            expect(pane).to_be_visible()
            expect(toggle).to_be_visible()
            if not expanded:
                rail_width = 76 if pane_id == "workspace-navigation" else 45
                assert abs(width(pane) - rail_width) <= 1
            no_overflow()

        rail_labels = ("New chat", "Genie chat", "Explore menus", "My orders",
                       "Group order", "Preferences", "Sign in or join")

        def rail_controls():
            expect(nav.locator(".brand > svg")).to_be_visible()
            expect(nav.locator(".brand b")).to_be_hidden()
            expect(nav.locator("section > small")).to_be_hidden()
            expect(nav.locator(".pane-label").first).to_be_hidden()
            expect(nav.locator(".user span")).to_be_hidden()
            expect(nav.locator(".user i")).to_be_visible()
            expect(nav.locator("section .nav")).to_have_count(4)
            for label in rail_labels:
                control = nav.get_by_role("button", name=label, exact=True)
                expect(control).to_be_visible()
                expect(control).to_have_attribute("title", label)
                if label != "Sign in or join":
                    expect(control.locator("svg")).to_be_visible()
                    expect(control.locator(".pane-label")).to_be_hidden()
            expect(nav.get_by_role("button", name="Genie chat", exact=True)).to_have_attribute("aria-current", "page")
            expect(nav.get_by_role("button", name="Genie chat", exact=True)).to_have_class("nav current")

        expect(nav.locator(".brand .navigation-pane-toggle")).to_have_count(1)
        expect(cart.locator(".carttitle .cart-pane-toggle")).to_have_count(1)
        expect(page.locator(".shell > main > header .pane-toggle")).to_have_count(0)

        state(left, nav, True, "Collapse navigation", "workspace-navigation")
        state(right, cart, True, "Collapse cart", "workspace-cart")
        initial = width(main)
        nav_width = width(nav)
        cart_width = width(cart)

        # The actual click/keyboard sequence must expand the canvas, not just
        # hide contents inside a still-occupied grid column.
        left.focus()
        page.keyboard.press("Enter")
        state(left, nav, False, "Expand navigation", "workspace-navigation")
        expect(left).to_be_focused()
        expect(cart).to_be_visible()
        assert width(main) >= initial + nav_width - 76 - 1
        rail_controls()
        # Every rail icon remains reachable and has its original action/name.
        for label in rail_labels:
            page.keyboard.press("Tab")
            expect(nav.get_by_role("button", name=label, exact=True)).to_be_focused()
        explore = nav.get_by_role("button", name="Explore menus", exact=True)
        explore.click()
        expect(page.get_by_role("dialog", name="Explore menus")).to_be_visible()
        page.keyboard.press("Escape")
        expect(explore).to_be_focused()
        rail_controls()

        # One local simulated cart preview only: no order placement.
        field.fill("add D0001")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.locator(".messages .actions .primary")).to_be_visible(timeout=15000)
        expect(cart.locator(".line b")).to_have_text("Mysore Masala Dosa")
        expect(cart.locator(".sum")).to_contain_text("₹343")
        conversation = page.locator(".messages").inner_text()
        field.fill("unsent draft")

        right.focus()
        page.keyboard.press("Space")
        state(right, cart, False, "Expand cart", "workspace-cart")
        expect(right).to_be_focused()
        expect(nav).to_be_visible()
        rail_controls()
        assert width(main) >= initial + nav_width + cart_width - 76 - 45 - 2
        expect(cart.locator(".carttitle h2")).to_be_hidden()
        expect(cart.locator(".lines")).to_be_hidden()
        expect(cart.locator(".budget")).to_be_hidden()
        expect(cart.get_by_role("button")).to_have_count(1)
        for _ in range(5):
            page.keyboard.press("Tab")
            focused_in_hidden_content = page.evaluate(
                "!!document.activeElement?.closest('#workspace-cart') && !document.activeElement?.matches('.cart-pane-toggle')"
            )
            assert not focused_in_hidden_content
        expect(field).to_have_value("unsent draft")
        assert page.locator(".messages").inner_text() == conversation

        # Reopen in either order; the two flags must not affect each other.
        left.click()
        state(left, nav, True, "Collapse navigation", "workspace-navigation")
        state(right, cart, False, "Expand cart", "workspace-cart")
        right.click()
        state(right, cart, True, "Collapse cart", "workspace-cart")
        expect(cart.locator(".line b")).to_have_text("Mysore Masala Dosa")
        expect(cart.locator(".sum")).to_contain_text("₹343")
        assert abs(width(main) - initial) <= 1
        expect(field).to_have_value("unsent draft")
        assert page.locator(".messages").inner_text() == conversation

        # Compact desktop widths must fit the moved controls before the
        # existing drawer breakpoint replaces the whole left pane.
        for desktop_width in (1600, 1500, 1499, 1241, 1240, 1041):
            page.set_viewport_size({"width": desktop_width, "height": 900})
            expect(left).to_be_visible()
            expect(right).to_be_visible()
            no_overflow()
        # When tablet replaces left pane with its existing dialog opener,
        # keyboard focus transfers instead of disappearing with the pane.
        page.set_viewport_size({"width": 1041, "height": 900})
        expect(nav).to_be_visible()
        expect(cart).to_be_visible()
        no_overflow()
        nav.get_by_role("button", name="Preferences").focus()
        page.set_viewport_size({"width": 1040, "height": 900})
        expect(nav).to_be_hidden()
        expect(left).to_be_hidden()
        expect(drawer).to_be_focused()
        expect(right).to_be_visible()
        expect(cart).to_be_visible()
        drawer.click()
        menu = page.get_by_role("dialog", name="Menu")
        expect(menu.get_by_role("button", name="Genie chat")).to_be_visible()
        expect(menu.locator(".pane-label").first).to_be_visible()
        expect(menu.locator(".pane-toggle")).to_have_count(0)
        page.keyboard.press("Escape")
        expect(menu).to_be_hidden()
        expect(drawer).to_be_focused()
        no_overflow()

        page.set_viewport_size({"width": 811, "height": 844})
        expect(cart).to_be_visible()
        expect(right).to_be_visible()
        no_overflow()
        cart.get_by_role("button", name="View order budget").focus()
        page.set_viewport_size({"width": 810, "height": 844})
        expect(cart).to_be_hidden()
        expect(right).to_be_hidden()
        expect(cart_drawer).to_be_focused()
        cart_drawer.click()
        basket = page.get_by_role("dialog", name="Cart")
        expect(basket.locator(".line b")).to_have_text("Mysore Masala Dosa")
        expect(basket.locator(".sum")).to_contain_text("₹343")
        expect(basket.locator(".pane-toggle")).to_have_count(0)
        page.keyboard.press("Escape")
        expect(basket).to_be_hidden()
        expect(cart_drawer).to_be_focused()
        for mobile_width in (390, 320):
            page.set_viewport_size({"width": mobile_width, "height": 844})
            expect(drawer).to_be_visible()
            expect(cart_drawer).to_be_visible()
            expect(left).to_be_hidden()
            expect(right).to_be_hidden()
            no_overflow()

        # A drawer can still close after resizing back to desktop and focus
        # its desktop counterpart, without losing the draft or preview.
        drawer.click()
        expect(menu).to_be_visible()
        page.set_viewport_size({"width": 1920, "height": 1080})
        page.keyboard.press("Escape")
        expect(menu).to_be_hidden()
        expect(left).to_be_focused()
        expect(nav).to_be_visible()
        expect(cart).to_be_visible()
        expect(field).to_have_value("unsent draft")
        assert page.locator(".messages").inner_text() == conversation
        no_overflow()

        # User collapse choices survive responsive changes; mobile drawers
        # remain an independent way to reach their content.
        left.click()
        right.click()
        page.set_viewport_size({"width": 390, "height": 844})
        expect(cart_drawer).to_be_focused()
        cart_drawer.click()
        expect(basket.locator(".sum")).to_contain_text("₹343")
        page.keyboard.press("Escape")
        page.set_viewport_size({"width": 1920, "height": 1080})
        expect(right).to_be_focused()
        state(left, nav, False, "Expand navigation", "workspace-navigation")
        state(right, cart, False, "Expand cart", "workspace-cart")
        rail_controls()
        # A modal opened from an icon rail can close after resizing to mobile.
        nav.get_by_role("button", name="Preferences", exact=True).click()
        expect(page.get_by_role("dialog", name="Your preferences")).to_be_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        page.keyboard.press("Escape")
        expect(drawer).to_be_focused()
        drawer.click()
        expect(menu.locator(".pane-label").first).to_be_visible()
        expect(menu.locator(".pane-toggle")).to_have_count(0)
        page.keyboard.press("Escape")
        page.set_viewport_size({"width": 1920, "height": 1080})
        expect(left).to_be_focused()
        rail_controls()
        right.click()
        left.click()
        expect(cart.locator(".sum")).to_contain_text("₹343")
        expect(field).to_have_value("unsent draft")
        nav.get_by_role("button", name="My orders").click()
        expect(page.get_by_role("dialog", name="My orders")).to_contain_text("No orders yet")
        assert not faults, faults
        assert not external, external
        print("PASS desktop pane collapse, focus, independent state and mobile drawers", flush=True)
    finally:
        context.close()
