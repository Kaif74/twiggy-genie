"""Local production-browser checks for bounded rating/ranking and compound budget wording."""
import json
from urllib.parse import urlparse

from playwright.sync_api import expect


def check_rating_ranking(browser, url, evidence=None):
    origin = url.rstrip("/")
    assert urlparse(origin).hostname in {"localhost", "127.0.0.1", "::1"}
    for width, height in ((1440, 900), (390, 844)):
        with browser.new_context(viewport={"width": width, "height": height}) as context:
            context.route("**/*", lambda route: route.continue_() if route.request.url.startswith(origin + "/") else route.abort())
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
            page.goto(origin)
            field = page.get_by_label("Message Genie")
            expect(field).to_be_enabled(timeout=30000)

            def ask(prompt, page=page, field=field):
                expect(field).to_be_enabled(timeout=30000)
                field.fill(prompt)
                with page.expect_response(
                    lambda response: response.url == origin + "/api/chat" and response.request.method == "POST"
                ) as sent:
                    page.get_by_role("button", name="Send", exact=True).click()
                assert sent.value.ok
                result = next(json.loads(line)["done"] for line in sent.value.text().splitlines() if "done" in json.loads(line))
                expect(page.locator(".messages")).to_contain_text(result["text"], timeout=30000)
                expect(field).to_be_enabled(timeout=30000)
                return result

            first = ask("Show desserts under ₹250 with at least 4.8 rating")
            assert first["kind"] == "options"
            assert all(x["cuisine"] == "Desserts" and x["rating"] >= 4.8 and x["price"] < 250 for x in first["options"])
            refined = ask("Anything below ₹160")
            assert refined["kind"] == "options"
            assert all(x["cuisine"] == "Desserts" and x["rating"] >= 4.8 and x["price"] < 160 for x in refined["options"])
            empty = ask("At least 5 stars")
            assert empty["kind"] == "no_match" and "rating" in empty["text"]
            assert ask("Under ₹250")["kind"] == "no_match"
            assert page.request.get(origin + "/api/cart").json()["items"] == []
            # Another explicit fresh topic must not keep the previous rating.
            def reset_chat(page=page, field=field):
                nav = page.get_by_role("button", name="Navigation", exact=True)
                if nav.is_visible():
                    nav.click()
                    new_chat = page.get_by_role("dialog").get_by_role("button", name="New chat", exact=True)
                else:
                    new_chat = page.locator(".sidebar").get_by_role("button", name="New chat", exact=True)
                with page.expect_response(lambda r: r.url == origin + "/api/chat/reset"):
                    new_chat.click()
                expect(field).to_be_enabled(timeout=30000)
                expect(page.locator(".messages")).to_have_count(0)

            # Unsupported maximum rating must keep the provisional topic
            # and ask for a minimum instead of discarding the user's filters.
            reset_chat()
            assert ask("Show desserts under ₹250 with at most 4.8 stars")["kind"] == "clarify"
            assert ask("Under ₹160")["kind"] == "clarify"
            clarified = ask("At least 4.8 stars")
            assert clarified["kind"] == "options"
            assert all(x["cuisine"] == "Desserts" and x["price"] < 160 and x["rating"] >= 4.8 for x in clarified["options"])
            reset_chat()
            other = ask("Show me cheap desserts, but not the cheapest")
            assert other["kind"] == "options" and "lowest eligible listed price" in other["text"]
            prices = [x["price"] for x in other["options"]]
            assert all(x > 100 for x in prices), prices
            if evidence:
                page.screenshot(path=str(evidence / f"rating-cheapest-{width}.png"))
            assert page.request.get(origin + "/api/cart").json()["items"] == []
            assert page.request.get(origin + "/api/orders").json() == []
            # Synthetic Delhi guest, explicit cart cap. Nothing is added
            # when the atomic quantity-two request cannot fit.
            actor = page.request.get(origin + "/api/me").json()
            profile = {**actor["profile"], "city": "Delhi", "budget": 1000, "allergens": []}
            edited = page.request.patch(origin + "/api/me", headers={"X-Twiggy-User": actor["id"]}, data={"profile": profile})
            assert edited.ok
            page.reload()
            expect(field).to_be_enabled(timeout=30000)
            assert ask("Set limit 119")["kind"] == "cart"
            blocked = ask("Add one vada pav aur isko 2 kardena")
            assert blocked["kind"] in ("blocked", "no_match") and all(x in blocked["text"] for x in ("184", "119"))
            cart = page.request.get(origin + "/api/cart").json()
            assert cart["items"] == [] and cart["budget"] == 119
            if evidence:
                page.screenshot(path=str(evidence / f"rating-budget-compound-{width}.png"))
            assert page.request.get(origin + "/api/orders").json() == []
            assert not errors, errors
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            print(f"PASS rating/refinement/cheapest/compound budget browser {width}", flush=True)
