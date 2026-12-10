"""End-to-end browser check (Playwright + Chromium). Not part of pytest.

Run from the project folder:
    python -m pip install -r requirements-dev.txt
    python -m playwright install chromium
    python tests/run_browser_check.py
(To use a Chrome/Chromium you already have, set PFD_CHROME=/path/to/chrome.)

It runs the same steps in three ways:
  offline  - index.html opened straight from disk (in-browser model)
  api      - served by FastAPI (scores come from POST /api/predict)
  pages    - a plain static server under /equipment-inspection/, the way
             GitHub Pages serves the site (no API, so in-browser model)
Writes tests/browser_results.json and screenshots in tests/screenshots/.
"""
import functools
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "tests" / "screenshots"
REF = json.loads((ROOT / "tests" / "sklearn_reference.json").read_text())


def read(pg):
    return dict(prob=pg.inner_text("#ml-prob"), flag=pg.inner_text("#ml-flag-text"),
                src=pg.inner_text("#ml-source"), power=pg.inner_text(".vb-power"),
                status=pg.inner_text(".vb-chip"),
                top_mover=pg.inner_text("#why-list li:first-child") if pg.query_selector("#why-list li") else "",
                sweep_text=pg.inner_text("#sweep-text"),
                compare=pg.inner_text("#cmp-a-name") + " " + pg.inner_text("#cmp-a-val") + " | Now " + pg.inner_text("#cmp-b-val") + " | " + pg.inner_text("#cmp-text"))


def open_page(browser, url, allow_404=()):
    """Open a page with error listeners attached before it loads."""
    pg = browser.new_page(viewport={"width": 1360, "height": 900})
    pg._errs = []
    pg.on("pageerror", lambda e: pg._errs.append(str(e)))
    pg.on("requestfailed", lambda r: pg._errs.append("failed: " + r.url) if "fonts.g" not in r.url else None)
    pg.on("response", lambda r: pg._errs.append(f"{r.status}: {r.url}")
          if r.status >= 400 and not any(r.url.endswith(a) for a in allow_404) else None)
    pg.goto(url)
    return pg


def run(pg, tag):
    out, errs = {}, pg._errs
    pg.wait_for_timeout(800)
    out["threshold_label"] = pg.inner_text("#ml-thr-label")
    out["initial"] = read(pg)
    for name in ("low", "baseline", "high"):
        pg.click(f'button[data-sample="{name}"]'); pg.wait_for_timeout(900)
        out["preset_" + name] = read(pg)
        if name == "low":
            pg.screenshot(path=SHOTS / f"{tag}_low_full.png", full_page=True)
    for k, v in dict(air="302.0", proc="310.5", speed="1400", torque="60.0", wear="220").items():
        pg.fill(f"#b-{k}", v)
    pg.click('button[data-type="L"]'); pg.wait_for_timeout(900)
    out["manual"] = read(pg)
    pg.click("#pin-btn"); pg.fill("#b-wear", "100"); pg.wait_for_timeout(700)
    out["pinned_then_wear_100"] = read(pg)
    pg.fill("#b-wear", "220"); pg.wait_for_timeout(500)
    pg.screenshot(path=SHOTS / f"{tag}_manual_check.png", full_page=True)
    pg.click('[data-tab="why"]'); pg.wait_for_load_state(); pg.wait_for_timeout(700)
    out["why_url"] = pg.url.split("/")[-1].split("?")[0]
    out["why_page_visible"] = pg.is_visible("#why-list") and not pg.is_visible("#vb-grid")
    out["why_carries_readings"] = pg.inner_text('div[data-page="why"] .vb-lede')
    out["why_score"] = pg.inner_text("#ml-prob")
    pg.click('button[data-sweep="wear"]'); pg.wait_for_timeout(300)
    out["manual_sweep_wear"] = pg.inner_text("#sweep-text")
    pg.screenshot(path=SHOTS / f"{tag}_manual_why.png", full_page=True)
    pg.click('[data-tab="about"]'); pg.wait_for_load_state(); pg.wait_for_timeout(500)
    out["about_url"] = pg.url.split("/")[-1].split("?")[0]
    out["about_page"] = dict(visible=pg.is_visible("#about-title") and not pg.is_visible("#ml-card"),
                             recall=pg.inner_text("#ml-recall"), precision=pg.inner_text("#ml-precision"))
    pg.screenshot(path=SHOTS / f"{tag}_about.png", full_page=True)
    pg.click('[data-tab="check"]'); pg.wait_for_load_state(); pg.wait_for_timeout(700)
    out["back_on_check"] = read(pg)
    pg.fill("#b-torque", "120"); pg.wait_for_timeout(700)
    out["invalid_torque"] = read(pg); out["invalid_torque_err"] = pg.inner_text("#err-torque")
    pg.screenshot(path=SHOTS / f"{tag}_invalid_full.png", full_page=True)
    pg.fill("#b-torque", "60.0"); pg.fill("#b-air", ""); pg.wait_for_timeout(700)
    out["empty_air"] = read(pg); out["empty_air_err"] = pg.inner_text("#err-air")
    pg.fill("#b-air", "abc" if False else "302.0"); pg.wait_for_timeout(700)
    out["recovered"] = read(pg)
    # Edges of the allowed ranges must be accepted.
    for k, v in dict(air="295", proc="315", speed="2900", torque="3", wear="260").items():
        pg.fill(f"#b-{k}", v)
    pg.wait_for_timeout(700)
    out["range_edges"] = read(pg)
    # Same scores as scikit-learn on all 2,000 test rows, in this browser.
    js = pg.evaluate("X => X.map(x => window.__pfd.scoreLocal({air:x[0],proc:x[1],speed:x[2],torque:x[3],wear:x[4],type:x[5]?'L':x[6]?'M':'H'}))", REF["X"])
    t = pg.evaluate("window.__pfd.threshold")
    out["browser_parity_maxdiff"] = max(abs(a - b) for a, b in zip(js, REF["p"]))
    out["browser_parity_flips"] = sum((a >= t) != (b >= t) for a, b in zip(js, REF["p"]))
    out["page_errors"] = errs
    return out


def static_server(port):
    # GitHub Pages serves the repo at https://<user>.github.io/<repo>/ ; copy the site under that path.
    tmp = Path(tempfile.mkdtemp())
    site = tmp / "equipment-inspection"
    shutil.copytree(ROOT, site, ignore=shutil.ignore_patterns(".git", "__pycache__", "data", "training", "tests", "api"))
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp))
    handler.log_message = lambda *a: None
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.TCPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, tmp


def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    res = {}
    with sync_playwright() as p:
        exe = os.environ.get("PFD_CHROME")
        b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        pg = open_page(b, (ROOT / "index.html").as_uri()); res["offline"] = run(pg, "offline")

        api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", "8765"], cwd=ROOT,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(3)
        try:
            pg = open_page(b, "http://127.0.0.1:8765/"); res["api"] = run(pg, "api")
        finally:
            api.terminate()

        srv, tmp = static_server(8766)
        try:
            # A local static server is not github.io, so the page probes api/health once and gets a 404
            # (expected: there is no API). On github.io the page skips that probe.
            pg = open_page(b, "http://127.0.0.1:8766/equipment-inspection/", allow_404=("/api/health",))
            res["pages"] = run(pg, "pages")
            pg = open_page(b, "http://127.0.0.1:8766/equipment-inspection/checkpoint/")
            res["pages"]["checkpoint_title"] = pg.title()
            # Phone width
            m = b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
            m.goto("http://127.0.0.1:8766/equipment-inspection/"); m.wait_for_timeout(900)
            res["mobile"] = {"scroll_width": m.evaluate("document.documentElement.scrollWidth"),
                             "viewport_width": 390, "result": read(m)}
            m.screenshot(path=SHOTS / "mobile_full.png", full_page=True)
        finally:
            srv.shutdown(); shutil.rmtree(tmp, ignore_errors=True)
        b.close()

    print(json.dumps(res, indent=1, ensure_ascii=False))
    (ROOT / "tests" / "browser_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    # Pass/fail summary
    problems = []
    for mode in ("offline", "api", "pages"):
        r = res[mode]
        if r["page_errors"]: problems.append(f"{mode}: page errors {r['page_errors']}")
        if r["browser_parity_flips"] or r["browser_parity_maxdiff"] > 1e-5: problems.append(f"{mode}: browser scorer differs from scikit-learn")
        if "no estimate" not in r["invalid_torque"]["prob"]: problems.append(f"{mode}: invalid torque still scored")
        if "no estimate" in r["range_edges"]["prob"]: problems.append(f"{mode}: range edges rejected")
        for k in ("preset_low", "preset_baseline", "preset_high", "manual", "recovered"):
            if r[k]["prob"] != res["offline"][k]["prob"]: problems.append(f"{mode}: {k} differs from offline")
    if "FastAPI" not in res["api"]["preset_low"]["src"]: problems.append("api: page did not use the API")
    if "In-browser" not in res["pages"]["preset_low"]["src"]: problems.append("pages: expected the in-browser model")
    for mode in ("offline", "api", "pages"):
        if not res[mode]["why_page_visible"] or res[mode]["why_url"] != "why.html": problems.append(f"{mode}: Why link did not open why.html")
        if res[mode]["about_url"] != "about.html": problems.append(f"{mode}: About link did not open about.html")
        if "220" not in res[mode]["why_carries_readings"] or res[mode]["why_score"] != res[mode]["manual"]["prob"]: problems.append(f"{mode}: readings did not carry to why.html")
        if res[mode]["back_on_check"]["prob"] != res[mode]["manual"]["prob"]: problems.append(f"{mode}: readings did not carry back to index.html")
        if not res[mode]["about_page"]["visible"] or res[mode]["about_page"]["recall"] != "85%": problems.append(f"{mode}: About tab wrong")
    if res["mobile"]["scroll_width"] > 390: problems.append("mobile: page scrolls sideways")
    print("\nPROBLEMS:" if problems else "\nALL BROWSER CHECKS PASSED", *problems, sep="\n  ")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
