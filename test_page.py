"""Open the real page in a browser and check that it agrees with the code.

Needs `pip install playwright` and `playwright install chromium`. Skipped without them.
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from experiments import RATES, SCALES, train
from lab import BREAKS, HEALTHY

browsers = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def page():
    files = partial(SimpleHTTPRequestHandler, directory=Path(__file__).parent)
    server = ThreadingHTTPServer(("127.0.0.1", 0), files)
    Thread(target=server.serve_forever, daemon=True).start()
    with browsers.sync_playwright() as playwright:
        page = playwright.chromium.launch().new_page()
        page.goto(f"http://127.0.0.1:{server.server_port}")
        page.wait_for_selector("#loading", state="detached", timeout=120_000)
        yield page
    server.shutdown()


@pytest.mark.parametrize("button, change", {"Fix it": {}, **BREAKS}.items())
def test_every_button_gives_the_verdict_the_code_gives(page, button, change):
    page.get_by_role("button", name=button).click()
    headline = browsers.expect(page.locator("#title"))
    headline.to_have_text(train(**HEALTHY | change).verdict(), timeout=60_000)


def test_the_map_is_the_right_way_up(page):
    """Its one bright square is the healthy setting, and a click there must pick it."""
    page.get_by_role("button", name="Sigmoid neurons").click()
    page.get_by_role("radio", name="ReLU, 8 layers").check()
    column = RATES.index(HEALTHY["learning_rate"])
    row_from_top = len(SCALES) - 1 - SCALES.index(HEALTHY["weight_scale"])

    colours = page.locator(".cells i").evaluate_all(
        "squares => squares.map(square => square.style.background)"
    )
    bright = [i for i, colour in enumerate(colours) if colour == "rgb(255, 205, 0)"]
    assert bright == [row_from_top * len(RATES) + column]

    page.get_by_role("button", name="Learning rate too high").click()
    page.locator(".cells i").nth(bright[0]).click()
    setting = "8 ReLU layers, learning rate 0.05, starting weights ×1"
    browsers.expect(page.locator("#setup")).to_have_text(setting)


def test_a_faster_screen_does_not_rush_the_run(page):
    """The picture is only known to be free of strobing up to 60 frames a second."""
    page.evaluate("""() => {
        window.clock = 0;
        window.requestAnimationFrame = (draw) =>
            setTimeout(() => draw((window.clock += 1000 / 144)));
    }""")
    page.get_by_role("button", name="Learning rate too low").click()
    headline = browsers.expect(page.locator("#title"))
    headline.to_have_text("Too slow", timeout=60_000)
    assert page.evaluate("clock") > 200 / 60 * 1000  # a run is 200 frames
