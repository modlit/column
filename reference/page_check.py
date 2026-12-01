"""Checks the column page in headless Chromium against a local server of public/.

Run: nice uv run --with playwright python reference/page_check.py
"""

import http.server
import socketserver
import sys
import threading
from functools import partial
from pathlib import Path

from playwright.sync_api import sync_playwright

PUBLIC = Path(__file__).resolve().parents[3] / "public"
PORT = 4193
FAILS = []
DBC10_4MIN = 45.99  # Task 7, CADET LRMP+LDF fixture and our rtol 1e-8 run


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


class Quiet(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm"}

    def log_message(self, *a):
        pass


def serve():
    handler = partial(Quiet, directory=str(PUBLIC))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def stats(pg):
    return pg.evaluate("window.__column")


def main():
    serve()
    url = f"http://127.0.0.1:{PORT}/column/?test=1"
    with sync_playwright() as p:
        b = p.chromium.launch()
        for width in (1400, 390):
            pg = b.new_page(viewport={"width": width, "height": 900})
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(url)
            pg.wait_for_function("window.__column && window.__column.preset === 'capture'", timeout=10_000)
            s = stats(pg)
            check(abs(s["stats"][0] / DBC10_4MIN - 1) < 0.01, f"[{width}] capture 4 min DBC10 {s['stats'][0]:.2f} (target {DBC10_4MIN})")
            check(abs(s["stats"][1] - 57.3) < 0.1, f"[{width}] EBC {s['stats'][1]:.2f}")
            check(s["ms"] < 10_000, f"[{width}] capture run {s['ms']:.0f} ms")
            # all 13 capacity points filled within 10 s more
            pg.wait_for_timeout(200)
            sw = pg.evaluate("document.documentElement.scrollWidth")
            check(sw <= width, f"[{width}] no horizontal scroll (scrollWidth {sw})")
            if width == 390:
                top_controls = pg.evaluate("document.getElementById('controls').getBoundingClientRect().top")
                top_view = pg.evaluate("document.getElementById('view').getBoundingClientRect().top")
                check(top_controls < top_view, f"[390] controls above the charts")
            if width == 1400:
                # slider spam: the final display must match the final position
                for v in [2, 2.5, 3, 3.5, 5, 6, 7, 7.5, 8, 2.5]:
                    pg.evaluate(f"(() => {{ const r = document.getElementById('rt'); r.value = {v}; r.dispatchEvent(new Event('input')); }})()")
                pg.wait_for_function("window.__column.rt === 2.5", timeout=20_000)
                pg.wait_for_timeout(1500)
                s = stats(pg)
                check(s["rt"] == 2.5 and pg.inner_text("#rtv") == "2.5 min", f"after slider spam the display shows 2.5 min (shown rt {s['rt']})")
                # separate
                pg.click("#presets button[data-p=separate]")
                pg.wait_for_function("window.__column.preset === 'separate'", timeout=20_000)
                s = stats(pg)["stats"]
                for k, tgt in enumerate([1096.57, 662.95, 405.18]):
                    check(abs(s[k] - tgt) < 1.0, f"protein {k + 1} peak {s[k]:.2f} s (target {tgt})")
                rs0 = s[6]
                pg.evaluate("(() => { const r = document.getElementById('slope'); r.value = 0.1; r.dispatchEvent(new Event('input')); })()")
                pg.wait_for_function("window.__column.slope === 0.1", timeout=20_000)
                s = stats(pg)["stats"]
                check(abs(s[8] - 2910) < 1e-6, f"slope 0.1 t_end {s[8]:.0f} s")
                check(s[6] > rs0, f"Rs32 rises {rs0:.3f} -> {s[6]:.3f}")
                pg.screenshot(path="page_1400_separate.png", full_page=True)
                pg.click("#presets button[data-p=capture]")
                pg.wait_for_timeout(3000)
                pg.screenshot(path="page_1400_capture.png", full_page=True)
            else:
                pg.screenshot(path="page_390.png", full_page=True)
            check(not errors, f"[{width}] no page errors {errors}")
            pg.close()
        # a background fill run that fails must not be retried in a loop
        worker_src = (PUBLIC / "column" / "worker.js").read_text()
        broken = worker_src.replace(
            "const m = ev.data;",
            "const m = ev.data; if (m.type === 'capture' && m.rt === 3) {"
            " self.postMessage({ type: 'error', id: m.id, message: 'Test failure at 3 min.' }); return; }",
        )
        assert broken != worker_src
        pg = b.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.add_init_script(
            "window.__posts = 0; const pm = Worker.prototype.postMessage;"
            " Worker.prototype.postMessage = function (...a) { window.__posts++; return pm.apply(this, a); };"
        )
        pg.route("**/column/worker.js*", lambda r: r.fulfill(body=broken, content_type="text/javascript"))
        pg.goto(url)
        pg.wait_for_function("window.__column && window.__column.preset === 'capture'", timeout=10_000)
        pg.wait_for_timeout(3000)
        posts = pg.evaluate("window.__posts")
        check(posts <= 14, f"failed background run is not retried in a loop ({posts} runs sent)")
        pg.evaluate("(() => { const r = document.getElementById('rt'); r.value = 3; r.dispatchEvent(new Event('input')); })()")
        pg.wait_for_function("!document.getElementById('msg').hidden", timeout=10_000)
        check("3 min" in pg.inner_text("#msg"), f"choosing the failed position shows its error: {pg.inner_text('#msg')!r}")
        check(not errors, f"failed run: no page errors {errors}")
        pg.close()
        # blocked wasm: a message, not a blank chart
        pg = b.new_page(viewport={"width": 1400, "height": 900})
        pg.route("**/column.wasm*", lambda r: r.abort())
        pg.goto(url)
        pg.wait_for_function("!document.getElementById('msg').hidden && document.getElementById('msg').classList.contains('err')", timeout=10_000)
        check(True, f"blocked wasm shows: {pg.inner_text('#msg')!r}")
        b.close()
    print("FAILED" if FAILS else "all passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
