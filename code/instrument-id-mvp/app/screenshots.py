"""Знімки екрана застосунку для розділу 3 дисертації (застосунок має бути запущений)."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent.parent / "thesis" / "Images" / "app"
EXAMPLE = ROOT / "app" / "examples" / "piano_sax.wav"
URL = "http://127.0.0.1:7860"

OUT.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=3, locale="uk-UA")
    page.goto(URL, wait_until="networkidle")
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / "app_01_start.png"), full_page=True)

    page.locator("input[type=file]").first.set_input_files(str(EXAMPLE))
    page.wait_for_timeout(2500)
    page.get_by_role("button", name="Розпізнати").click()
    page.get_by_text("Тривалість запису").wait_for(timeout=60000)
    page.wait_for_timeout(2500)
    page.screenshot(path=str(OUT / "app_02_result.png"), full_page=True)
    browser.close()
print("saved to", OUT)
