"""Opt-in browser test of a locally running demo. Uses fresh guest sessions.

Set TEST_URL to the running app. Leave BROWSER_CHANNEL unset for Playwright's
bundled Chromium (CI), or set it to an installed channel such as "chrome".
Voice checks use controlled browser API mocks, not a physical microphone.
"""

import os
from pathlib import Path

from accessibility_check import check_accessibility
from playwright.sync_api import expect, sync_playwright

url = os.environ.get("TEST_URL", "http://127.0.0.1:8031")
channel = os.environ.get("BROWSER_CHANNEL") or None
out = Path("test-results")
out.mkdir(exist_ok=True)

VOICE_SCRIPT = """
window.__spoken = [];
window.__voiceError = __VOICE_ERROR__;
window.__voiceTranscript = "add d0004";
try {
  Object.defineProperty(window, "speechSynthesis", {
    configurable: true,
    value: {
      speak: (u) => window.__spoken.push(u.text),
      cancel: () => {},
      getVoices: () => [],
    },
  });
} catch (e) {
  if (window.speechSynthesis) {
    window.speechSynthesis.speak = (u) => window.__spoken.push(u.text);
    window.speechSynthesis.cancel = () => {};
  }
}
if (!window.SpeechSynthesisUtterance) {
  window.SpeechSynthesisUtterance = class {
    constructor(text) { this.text = text; }
  };
}
class FakeRecognition {
  start() {
    setTimeout(() => {
      if (window.__voiceError) {
        if (this.onerror) this.onerror(new Event("error"));
        if (this.onend) this.onend();
      } else {
        if (this.onresult) {
          this.onresult({
            results: [[{ transcript: window.__voiceTranscript }]],
          });
        }
        if (this.onend) this.onend();
      }
    }, 30);
  }
  stop() {
    if (this.onend) this.onend();
  }
}
window.webkitSpeechRecognition = FakeRecognition;
window.SpeechRecognition = FakeRecognition;
try { localStorage.voiceNotice = "yes"; } catch (e) {}
"""

with sync_playwright() as p:
    from group_invite_check import check_group_invites

    browser = p.chromium.launch(channel=channel, headless=True)
    check_group_invites(browser, url)
    from account_tab_check import check_account_tabs

    check_account_tabs(browser, url.rstrip("/"))
    from profile_budget_check import check_profile_budget

    check_profile_budget(browser, url)
    from rating_ranking_check import check_rating_ranking

    check_rating_ranking(browser, url, out)
    for w, h in [(1440, 900), (390, 844)]:
        page = browser.new_page(viewport={"width": w, "height": h})
        errors = []
        page.on("pageerror", lambda e, errs=errors: errs.append(str(e)))
        page.goto(url)
        page.get_by_text("Bengaluru", exact=True).first.wait_for()
        page.evaluate("document.fonts.ready")
        page.screenshot(path=str(out / f"home{w}.png"))
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.get_by_text("Spice it up").click()
        page.locator(".dish button").first.click(timeout=20000)
        expect(page.locator(".actions .primary")).to_be_visible(timeout=15000)
        page.screenshot(path=str(out / f"quote{w}.png"))
        page.locator(".actions .primary").click()
        expect(page.locator(".messages .order")).to_be_visible(timeout=15000)
        page.locator(".messages .order button").click()
        expect(page.locator(".messages .order p")).to_have_text("cancelled")
        assert not errors, errors
        page.close()
        print("PASS", w, flush=True)

    from composer_layout_check import check_composer_layout

    check_composer_layout(browser, url)

    from pane_collapse_check import check_pane_collapse

    check_pane_collapse(browser, url)

    from checkout_recovery_check import check_interrupted_checkout

    check_interrupted_checkout(browser, url)

    from ui_recovery_check import check_ui_recovery

    check_ui_recovery(browser, url)

    # F04: controlled voice transcript, human correction, and spoken reply.
    voice = browser.new_page(viewport={"width": 1280, "height": 800})
    voice_errors = []
    voice.on("pageerror", lambda e: voice_errors.append(str(e)))
    voice.add_init_script(VOICE_SCRIPT.replace("__VOICE_ERROR__", "false"))
    voice.goto(url)
    voice.get_by_text("Bengaluru", exact=True).first.wait_for()
    voice.locator('button[title="Read replies aloud"]').click()
    voice.locator('button[title="Dictate a message"]').click()
    message = voice.locator('input[aria-label="Message Genie"]')
    expect(message).to_have_value("add d0004", timeout=5000)
    message.fill("add D0001")
    voice.locator('button[aria-label="Send"]').click()
    expect(voice.locator(".actions .primary")).to_be_visible(timeout=15000)
    assert voice.evaluate(
        "window.__spoken.some((text) => text.includes('343'))"
    ), voice.evaluate("window.__spoken")
    voice.screenshot(path=str(out / "voice.png"))
    assert not voice_errors, voice_errors
    voice.close()
    print("PASS voice transcript/correction/spoken", flush=True)

    # F05: denied microphone shows a fallback and typed chat still works.
    denied = browser.new_page(viewport={"width": 1280, "height": 800})
    denied_errors = []
    denied.on("pageerror", lambda e: denied_errors.append(str(e)))
    denied.add_init_script(VOICE_SCRIPT.replace("__VOICE_ERROR__", "true"))
    denied.goto(url)
    denied.get_by_text("Bengaluru", exact=True).first.wait_for()
    denied.locator('button[title="Dictate a message"]').click()
    expect(denied.locator(".toast")).to_contain_text("type instead", timeout=5000)
    field = denied.locator('input[aria-label="Message Genie"]')
    field.fill("view cart")
    denied.locator('button[aria-label="Send"]').click()
    expect(denied.locator(".messages")).to_contain_text(
        "Your cart totals", timeout=15000
    )
    assert not denied_errors, denied_errors
    denied.close()
    print("PASS voice denied mic/text fallback", flush=True)
    check_accessibility(browser, url)
    browser.close()
