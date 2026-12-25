"""Open the real page in a browser and check that it agrees with the code.

Needs `pip install playwright` and `playwright install chromium`. Skipped without them.
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from experiments import train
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
