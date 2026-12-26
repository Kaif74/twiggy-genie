"""Browser regressions for UI failures against a local synthetic simulator."""

import re
from urllib.parse import urlparse

from playwright.sync_api import expect


def unavailable(route):
    route.fulfill(
        status=503,
        content_type="application/json",
        body='{"message":"Synthetic service outage"}',
    )


def ready(page, url):
    page.goto(url)
    page.get_by_text("Bengaluru", exact=True).first.wait_for()


def open_modal(page, name):
    navigation = page.get_by_role("button", name="Navigation", exact=True)
    if navigation.is_visible():
        navigation.click()
        page.get_by_role("dialog").get_by_role("button", name=name, exact=True).click()
    else:
        page.locator(".sidebar").get_by_role("button", name=name, exact=True).click()
    dialog = page.get_by_role("dialog", name=name, exact=True)
    expect(dialog).to_be_visible()
    return dialog


def first_menu(page, url):
    ready(page, url)
    dialog = open_modal(page, "Explore menus")
    dialog.get_by_role("textbox", name="Search dishes or restaurants").fill("dosa")
    card = dialog.locator(".restaurant").first
    expect(card).to_be_visible(timeout=15000)
    return dialog, card


def check_menu_labels(page, url):
    _, card = first_menu(page, url)
    card.locator("summary").click()
    button = card.locator(".dish button").first
    expect(button).to_be_visible()
    name = card.locator(".dish b").first.inner_text()
    expect(button).to_have_accessible_name(
        re.compile(rf"^Add {re.escape(name)}, ₹\d+$")
    )
    # Recommendations use the same price-only control, so give it the same label.
    page.get_by_role("button", name="Close", exact=True).click()
    page.get_by_role("button", name=re.compile("Spice it up")).click()
    button = page.locator(".messages .dish button").first
    expect(button).to_be_visible(timeout=15000)
    name = page.locator(".messages .dish b").first.inner_text()
    expect(button).to_have_accessible_name(
        re.compile(rf"^Add {re.escape(name)}, ₹\d+$")
    )


def check_menu_recovery(page, url):
    _, card = first_menu(page, url)
    pattern = re.compile(r"/api/restaurants/[^/?]+/menu(?:\?|$)")
    page.route(pattern, unavailable)
    summary = card.locator("summary")
    summary.click()
    expect(card.get_by_text("Menu unavailable", exact=True)).to_be_visible()
    page.unroute(pattern, unavailable)
    # Closing and reopening should retry and replace the old failure.
    summary.click()
    summary.click()
    expect(card.locator(".dish").first).to_be_visible()
    expect(card.get_by_text("Menu unavailable", exact=True)).to_have_count(0)

    # The explicit retry path should also work without closing the menu.
    second = (
        page.get_by_role("dialog", name="Explore menus").locator(".restaurant").nth(1)
    )
    page.route(pattern, unavailable)
    second.locator("summary").click()
    expect(second.get_by_text("Menu unavailable", exact=True)).to_be_visible()
    page.unroute(pattern, unavailable)
    second.get_by_role("button", name="Retry menu").click()
    expect(second.locator(".dish").first).to_be_visible()
    expect(second.get_by_text("Menu unavailable", exact=True)).to_have_count(0)


def check_search_recovery(page, url):
    dialog, _ = first_menu(page, url)
    field = dialog.get_by_role("textbox", name="Search dishes or restaurants")
    query = "zzzzsyntheticnomatch"
    pattern = re.compile(r"/api/restaurants\?.*\bquery=" + re.escape(query) + r"(?:&|$)")
    page.route(pattern, unavailable)
    with page.expect_response(
        lambda res: res.url.endswith("query=" + query)
    ) as failure:
        field.fill(query)
    assert failure.value.status == 503
    expect(dialog.locator(".restaurant")).to_have_count(0)
    expect(dialog.get_by_text("Search unavailable.", exact=True)).to_be_visible()
    expect(dialog.get_by_text("No matching menus.", exact=False)).to_have_count(0)
    page.unroute(pattern, unavailable)
    dialog.get_by_role("button", name="Retry search").click()
    expect(dialog.get_by_text("No matching menus.", exact=False)).to_be_visible()
    expect(dialog.get_by_text("Search unavailable.", exact=True)).to_have_count(0)
    field.fill("dosa")
    expect(dialog.locator(".restaurant").first).to_be_visible()
    # An older request's error must not overwrite newer successful results.
    held = []
    old_pattern = re.compile(r"/api/restaurants\?.*\bquery=slowobsolete(?:&|$)")
    page.route(old_pattern, lambda route: held.append(route))
    field.fill("slowobsolete")
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(20)
    assert held, "The older query did not reach the test fault handler"
    field.fill("dosa")
    expect(dialog.locator(".restaurant").first).to_be_visible()
    with page.expect_response(lambda res: res.url.endswith("query=slowobsolete")):
        unavailable(held.pop())
    page.unroute(old_pattern)
    expect(dialog.locator(".restaurant").first).to_be_visible()
    expect(dialog.get_by_text("Search unavailable.", exact=True)).to_have_count(0)
    # A malformed proxy response is unavailable, not an empty successful result.
    pattern = re.compile(r"/api/restaurants\?.*\bquery=malformedsynthetic(?:&|$)")
    page.route(pattern, lambda route: route.fulfill(status=200, json={}))
    field.fill("malformedsynthetic")
    expect(dialog.get_by_text("Search unavailable.", exact=True)).to_be_visible()
    expect(dialog.locator(".restaurant")).to_have_count(0)
    page.unroute(pattern)


def check_group_feedback(page, url):
    ready(page, url)
    dialog = open_modal(page, "Group order")
    pattern = "**/api/groups"

    def reject_create(route):
        if route.request.method == "POST":
            unavailable(route)
        else:
            route.continue_()

    page.route(pattern, reject_create)
    dialog.get_by_role("button", name="Start a group").click()
    message = dialog.get_by_role("alert", name="")
    expect(message).to_have_text("Synthetic service outage")
    assert message.evaluate(
        """el => {
            const r = el.getBoundingClientRect();
            const hit = document.elementFromPoint(r.x + r.width/2, r.y + r.height/2);
            return hit === el || el.contains(hit);
        }"""
    ), "Dialog feedback is obscured by the native modal"
    page.unroute(pattern, reject_create)
    dialog.get_by_role("button", name="Start a group").click()
    expect(dialog.get_by_role("button", name="Create new invite")).to_be_visible()
    expect(dialog.get_by_text("Synthetic service outage", exact=True)).to_have_count(0)


def check_startup_retry(page, url):
    # Establish a disposable existing session, then simulate only its /me outage.
    ready(page, url)
    owner = page.evaluate("async () => (await (await fetch('/api/me')).json()).id")
    demo_posts = []
    page.on(
        "request",
        lambda req: (
            demo_posts.append(req.url)
            if req.url.endswith("/api/auth/demo") and req.method == "POST"
            else None
        ),
    )
    pattern = "**/api/me"
    page.route(pattern, unavailable)
    page.reload()
    expect(page.get_by_text("Could not connect to Twiggy.", exact=True)).to_be_visible(
        timeout=5000
    )
    expect(page.get_by_text("Online", exact=True)).to_have_count(0)
    expect(page.get_by_role("button", name="Navigation", exact=True)).to_have_count(0)
    expect(page.get_by_role("button", name="Explore menus", exact=True)).to_have_count(
        0
    )
    retry = page.get_by_role("button", name="Retry connection", exact=True)
    expect(retry).to_be_enabled()
    # A second failure must not leave the screen stuck in loading or create a guest.
    retry.click()
    expect(retry).to_be_enabled()
    assert not demo_posts
    page.unroute(pattern, unavailable)
    retry.click()
    page.get_by_text("Bengaluru", exact=True).first.wait_for(timeout=15000)
    assert not demo_posts, "A service outage must never replace an existing session"
    assert (
        page.evaluate("async () => (await (await fetch('/api/me')).json()).id") == owner
    )
    expect(page.get_by_text("Online", exact=True)).to_be_visible()
    open_modal(page, "Explore menus")


def check_cart_scoped_menus(page, url):
    """The browser's direct menu path uses actual persisted cart restrictions."""
    ready(page, url)
    field = page.get_by_label("Message Genie")
    field.fill("without dairy")
    with page.expect_response(
        lambda response: response.url.endswith("/api/chat") and response.request.method == "POST"
    ) as sent:
        page.get_by_role("button", name="Send", exact=True).click()
    assert sent.value.ok
    expect(page.locator(".messages")).to_contain_text("without dairy")
    expect(field).to_be_enabled(timeout=15000)
    # The actual cart restriction must be durable even across a new chat.
    navigation = page.get_by_role("button", name="Navigation", exact=True)
    if navigation.is_visible():
        navigation.click()
        nav = page.get_by_role("dialog")
    else:
        nav = page.locator(".sidebar")
    # Failure retains the current conversation and makes navigation usable again.
    page.route("**/api/chat/reset", unavailable)
    nav.get_by_role("button", name="New chat", exact=True).click()
    expect(page.locator("body")).to_contain_text("Couldn't start a new chat")
    expect(nav.get_by_role("button", name="Explore menus", exact=True)).to_be_enabled()
    expect(page.locator(".messages")).to_contain_text("without dairy")
    page.unroute("**/api/chat/reset", unavailable)
    # Delay the successful reset response after the real local API processes
    # it. Opening a modal while reset was pending used to lose that modal and
    # its search. Verify the controls are actually disabled until reset finishes.
    held = []
    def hold_reset(route):
        held.append((route, route.fetch()))
    page.route("**/api/chat/reset", hold_reset)
    nav.get_by_role("button", name="New chat", exact=True).click()
    expect(field).to_be_disabled()
    expect(nav.get_by_role("button", name="Explore menus", exact=True)).to_be_disabled()
    expect(nav.get_by_text("Starting a new chat…", exact=True)).to_be_visible()
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert len(held) == 1, "Expected a single scoped reset request"
    route, result = held.pop()
    assert result.ok
    route.fulfill(response=result)
    page.unroute("**/api/chat/reset", hold_reset)
    expect(field).to_be_enabled(timeout=15000)
    expect(page.locator(".messages")).to_have_count(0)
    if navigation.is_visible():
        expect(navigation).to_be_enabled()
    else:
        expect(nav.get_by_role("button", name="Explore menus", exact=True)).to_be_enabled()
    dialog = open_modal(page, "Explore menus")
    with page.expect_response(
        lambda res: "/api/restaurants?" in res.url and res.url.endswith("query=dosa")
    ) as search:
        dialog.get_by_role("textbox", name="Search dishes or restaurants").fill("dosa")
    assert search.value.ok and "cart_id=" in search.value.url
    assert search.value.json()["restaurants"]
    expect(dialog.locator(".restaurant").first).to_be_visible()
    for card in dialog.locator(".restaurant").all()[:2]:
        with page.expect_response(lambda res: "/menu?" in res.url) as menu:
            card.locator("summary").click()
        assert menu.value.ok and "cart_id=" in menu.value.url
        assert menu.value.json()["dishes"]
        assert all("dairy" not in x["allergens"] for x in menu.value.json()["dishes"])
        expect(card.locator(".dish").first).to_be_visible()
        for dish in card.locator(".dish small").all_text_contents():
            assert "dairy" not in dish.casefold()
    # None of these browse paths are allowed to edit or place an order.
    state = page.evaluate("""async () => ({
        cart: await (await fetch('/api/cart')).json(),
        orders: await (await fetch('/api/orders')).json()
    })""")
    assert state["cart"]["items"] == [] and state["orders"] == []


CASES = (
    check_menu_labels,
    check_menu_recovery,
    check_search_recovery,
    check_cart_scoped_menus,
    check_group_feedback,
    check_startup_retry,
)


def check_ui_recovery(browser, url):
    assert urlparse(url).hostname in {"127.0.0.1", "localhost", "::1"}, (
        "UI fault-injection checks require a local simulator."
    )
    for width, height in ((1440, 900), (390, 844), (320, 568)):
        for case in CASES:
            page = browser.new_page(viewport={"width": width, "height": height})
            errors = []
            page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
            try:
                case(page, url)
                assert not errors, errors
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                print(f"PASS UI recovery {case.__name__} at {width}px", flush=True)
            finally:
                page.close()
