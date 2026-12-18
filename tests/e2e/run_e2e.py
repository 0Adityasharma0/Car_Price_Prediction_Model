"""Browser end-to-end check + screenshots (frontend -> FastAPI -> trained model).

Prerequisites (two terminals, from the repo root):
    uvicorn backend.app.main:app --port 8000
    cd frontend && VITE_API_URL=http://localhost:8000 npm run build && npx vite preview --port 4173
Then:
    python tests/e2e/run_e2e.py [--chrome /path/to/chrome] [--shots docs/screenshots]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:4173")
    ap.add_argument("--chrome", default=None)
    ap.add_argument("--shots", default=str(ROOT / "docs" / "screenshots"))
    args = ap.parse_args()
    shots = Path(args.shots)
    shots.mkdir(parents=True, exist_ok=True)
    results = []

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome, args=["--no-sandbox"])
        for label, vp in [("desktop", {"width": 1440, "height": 900}), ("mobile", {"width": 390, "height": 844})]:
            ctx = browser.new_context(viewport=vp, device_scale_factor=2 if label == "mobile" else 1)
            page = ctx.new_page()
            # sticky header would be painted mid-page in full-page screenshots
            pin_nav = lambda: page.add_style_tag(content=".nav{position:relative!important}")
            console_errors = []
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

            # Landing
            page.goto(args.url + "/", wait_until="networkidle")
            expect(page.get_by_role("heading", name="Know what a used car is really worth.")).to_be_visible()
            page.wait_for_timeout(600)
            pin_nav()
            page.screenshot(path=str(shots / f"{label}-home.png"), full_page=label == "desktop")

            # Estimator: Hyundai Creta, 3 yrs, 30k km, diesel automatic, dealer
            page.goto(args.url + "/estimate", wait_until="networkidle")
            page.get_by_label("Brand").select_option("Hyundai")
            page.get_by_label("Model").select_option("Creta")
            page.get_by_role("group", name="Fuel type").get_by_role("button", name="Diesel").click()
            page.get_by_role("group", name="Transmission").get_by_role("button", name="Automatic").click()
            page.get_by_label("Seller").select_option("Dealer")
            page.locator("#age").fill("3")
            page.locator("#km").fill("30000")
            with page.expect_response(lambda r: r.url.endswith("/predict")) as resp_info:
                page.get_by_role("button", name="Estimate price").click()
            resp = resp_info.value
            assert resp.status == 200, resp.status
            body = resp.json()
            sent = json.loads(resp.request.post_data)
            assert sent["brand"] == "Hyundai" and sent["model"] == "Creta" and sent["fuel_type"] == "Diesel"
            expect(page.get_by_test_id("price")).to_contain_text("₹")
            shown = page.get_by_test_id("price").inner_text()
            page.wait_for_timeout(500)
            pin_nav()
            if label == "desktop":
                page.screenshot(path=str(shots / f"{label}-estimate.png"), full_page=True)
            else:
                page.get_by_test_id("price").scroll_into_view_if_needed()
                page.screenshot(path=str(shots / f"{label}-estimate.png"), full_page=True)
            results.append({"viewport": label, "request": sent, "api_price": body["price"], "shown": shown,
                            "interval": [body["interval"]["low"], body["interval"]["high"]],
                            "factors": [f["label"] for f in body["factors"]], "api_url": resp.url})

            # Client-side validation blocks a bad request
            page.locator("#age").fill("45")
            page.get_by_role("button", name="Estimate price").click()
            expect(page.get_by_text("0 - 30")).to_be_visible()

            # Analytics tabs
            page.goto(args.url + "/analytics", wait_until="networkidle")
            expect(page.get_by_text("Median price by brand")).to_be_visible()
            page.wait_for_timeout(900)
            pin_nav()
            page.screenshot(path=str(shots / f"{label}-analytics-market.png"), full_page=label == "desktop")
            page.get_by_role("tab", name="Model performance").click()
            expect(page.get_by_text("Full comparison table")).to_be_visible()
            page.wait_for_timeout(900)
            page.screenshot(path=str(shots / f"{label}-analytics-model.png"), full_page=label == "desktop")

            page.goto(args.url + "/methodology", wait_until="networkidle")
            expect(page.get_by_role("heading", name="Methodology", exact=True)).to_be_visible()
            page.wait_for_timeout(400)
            page.screenshot(path=str(shots / f"{label}-methodology.png"))

            # mobile menu
            if label == "mobile":
                page.get_by_label("Toggle menu").click()
                expect(page.get_by_role("link", name="Analytics")).to_be_visible()

            assert not console_errors, console_errors
            ctx.close()
        browser.close()
    print(json.dumps(results, indent=2))
    print("E2E OK")


if __name__ == "__main__":
    sys.exit(main())
