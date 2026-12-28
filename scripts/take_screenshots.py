"""Capture README/presentation screenshots of the running app.

    python -m uvicorn app.main:app --port 8000      # in another terminal
    pip install playwright
    python scripts/take_screenshots.py

Uses the locally installed Chrome (channel="chrome"), so no browser download is needed."""
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
BASE = "http://127.0.0.1:8000"
API = BASE + "/api"
PAPERS = ["paper_a_robust_fakenews.pdf", "paper_b_multilingual.pdf", "paper_c_early_detection.pdf"]


def make_workspace():
    for w in httpx.get(API + "/workspaces").json():
        if w["name"] == "Fake-news detection review":
            httpx.delete(f"{API}/workspaces/{w['id']}")
    wid = httpx.post(API + "/workspaces", json={"name": "Fake-news detection review"}).json()["id"]
    files = [("files", (n, (ROOT / "sample_papers" / n).read_bytes(), "application/pdf")) for n in PAPERS]
    httpx.post(f"{API}/workspaces/{wid}/papers", files=files, timeout=60)
    for _ in range(120):
        if all(p["status"] == "ready" for p in httpx.get(f"{API}/workspaces/{wid}/papers").json()):
            return wid
        time.sleep(1)
    raise SystemExit("papers did not finish processing")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    wid = make_workspace()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5,
                                color_scheme="light")
        page.add_init_script(f"localStorage.setItem('ws', '{wid}')")
        page.goto(BASE)
        page.wait_for_selector("#papers .badge.ready")
        page.screenshot(path=OUT / "01_home.png")

        def ask(q, name):
            page.fill("#question", q)
            page.click("#ask-btn")
            page.wait_for_function("document.querySelector('#answers .card') && "
                                   "!document.querySelector('#answers .card .spinner')", timeout=300_000)
            page.screenshot(path=OUT / name)

        ask("What are the limitations of TrustNet?", "02_answer.png")
        page.click("#answers .cite")
        page.wait_for_function("document.querySelector('#ev-body img')?.complete && "
                               "document.querySelector('#ev-body img').naturalWidth > 0")
        page.screenshot(path=OUT / "03_evidence.png")
        page.click("#ev-close")

        ask("What is the capital of France?", "04_not_found.png")
        ask("EarlyBird uses a transformer with 1 billion parameters; how is it so fast?", "05_false_premise.png")

        page.click("[data-tab=summaries]")
        page.wait_for_function("document.querySelectorAll('#summaries .kv').length >= 15", timeout=600_000)
        page.screenshot(path=OUT / "06_summaries.png")

        page.click("[data-tab=compare]")
        page.click("#compare-btn")
        page.wait_for_selector("table.cmp", timeout=600_000)
        page.screenshot(path=OUT / "07_compare.png")

        page.click("[data-tab=gaps]")
        page.click("#gaps-btn")
        page.wait_for_function("!document.querySelector('#gaps .spinner')", timeout=600_000)
        page.screenshot(path=OUT / "08_gaps.png")

        page.click("[data-tab=export]")
        page.click("#export-btn")
        page.wait_for_function("document.querySelector('#export-text').value.startsWith('#')", timeout=600_000)
        page.screenshot(path=OUT / "09_export.png")
        browser.close()
    print("saved to", OUT)


if __name__ == "__main__":
    main()
