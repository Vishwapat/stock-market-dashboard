"""Visit the live app so Streamlit Community Cloud does not put it to sleep.

Run on a schedule by .github/workflows/keep-awake.yml. If the app is already
asleep, it clicks the wake up button.
"""

from playwright.sync_api import sync_playwright

URL = "https://stock-market-dashboard-b8yxfqbmw8yjd3gmcyiah6.streamlit.app/"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_timeout(5_000)
    wake = page.get_by_role("button", name="Yes, get this app back up!")
    if wake.count():
        wake.click()
        print("app was asleep, woke it up")
        page.wait_for_timeout(60_000)
    else:
        print("app is awake")
    browser.close()
