"""Keep each composer prompt readable without changing the controls or text size."""

from urllib.parse import urlparse

from playwright.sync_api import expect

VIEWPORTS = ((320, 680), (360, 800), (390, 844), (1440, 900))
VOICE_MOCK = """
window.SpeechRecognition = window.webkitSpeechRecognition = class {
  start() {}
  stop() { this.onend?.(); }
};
try { localStorage.voiceNotice = "yes"; } catch {}
"""
MEASURE = """
el => {
  const style = getComputedStyle(el);
  const placeholder = getComputedStyle(el, '::placeholder');
  const ctx = document.createElement('canvas').getContext('2d');
  ctx.font = placeholder.font || style.font;
  const spacing = parseFloat(placeholder.letterSpacing) || 0;
  const available = el.clientWidth - parseFloat(style.paddingLeft)
                    - parseFloat(style.paddingRight);
  const required = ctx.measureText(el.placeholder).width
                   + spacing * Math.max(0, el.placeholder.length - 1);
  return {available, required, fontSize: parseFloat(style.fontSize)};
}
"""


def check_composer_layout(browser, url):
    assert urlparse(url).hostname in {"127.0.0.1", "localhost", "::1"}
    for width, height in VIEWPORTS:
        page = browser.new_page(
            viewport={"width": width, "height": height},
            is_mobile=width < 600,
            has_touch=width < 600,
        )
        try:
            check_viewport(page, url, width)
        finally:
            page.close()


def check_viewport(page, url, width):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.add_init_script(VOICE_MOCK)
    page.goto(url)
    page.get_by_text("Bengaluru", exact=True).first.wait_for(timeout=30000)
    page.evaluate("document.fonts.ready")
    field = page.get_by_role("textbox", name="Message Genie")
    sound = page.get_by_role("button", name="Read replies aloud")
    voice = page.get_by_role("button", name="Dictate a message")
    send = page.get_by_role("button", name="Send", exact=True)
    original = [button.bounding_box() for button in (sound, voice, send)]
    assert all(
        box and box["width"] >= 28 and box["height"] >= 30 for box in original
    ), original

    def assert_placeholder(text):
        expect(field).to_have_attribute("placeholder", text)
        measure = field.evaluate(MEASURE)
        assert measure["required"] <= measure["available"], (width, text, measure)
        if width < 600:
            assert measure["fontSize"] >= 16, measure
        current = [button.bounding_box() for button in (sound, voice, send)]
        # The labels vary, but the sound/mic/send targets remain in place.
        for before, after in zip(original, current, strict=True):
            assert before is not None and after is not None
            assert abs(before["x"] - after["x"]) <= 2
            assert all(abs(before[k] - after[k]) < 1 for k in ("width", "height"))

    expect(field).to_be_enabled()
    expect(send).to_be_disabled()
    assert_placeholder("Ask Genie…")
    sound.click()
    expect(sound).to_have_attribute("aria-pressed", "true")
    sound.click()
    expect(sound).to_have_attribute("aria-pressed", "false")
    voice.click()
    assert_placeholder("Listening…")
    voice.click()
    assert_placeholder("Ask Genie…")

    # Long typed text remains intact, with the usual native one-line caret.
    field.fill("A" * 180)
    field.press("End")
    assert field.input_value() == "A" * 180
    assert field.evaluate("(el)=>el.selectionStart===el.value.length && el.scrollLeft>0")
    field.press("Home")
    assert field.evaluate("(el)=>el.selectionStart===0")
    expect(send).to_be_enabled()

    # Hold one read-only synthetic turn to inspect the genuine in-flight UI.
    # No request is forwarded to the chat engine or any speech provider.
    pending = []
    page.route("**/api/chat", lambda route: pending.append(route))
    field.fill("view cart")
    with page.expect_request("**/api/chat"):
        send.click()
    expect(field).to_be_disabled()
    expect(send).to_be_disabled()
    assert_placeholder("Checking…")
    for _ in range(40):
        if pending:
            break
        page.wait_for_timeout(25)
    assert len(pending) == 1
    pending[0].fulfill(
        status=200,
        content_type="application/x-ndjson",
        body='{"done":{"text":"Synthetic read-only test reply","kind":"clarify"}}\n',
    )
    expect(field).to_be_enabled(timeout=10000)
    assert_placeholder("Ask Genie…")
    assert not errors, errors
    print("PASS composer viewport", width, flush=True)
