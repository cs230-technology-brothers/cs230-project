import { test, type Page } from "@playwright/test";
import { capture } from "./capture";

// Opt-in screenshot pass (`just web-shots`) against the running stack: every screen, dark and light, wide and narrow.
const email = process.env["ROGUE_E2E_EMAIL"] ?? "";
const password = process.env["ROGUE_E2E_PASSWORD"] ?? "";
const OUT = "test-results/ui-shots";
const WIDTHS = [
  ["1440", { width: 1440, height: 900 }],
  ["390", { width: 390, height: 844 }],
] as const;

async function shoot(page: Page, name: string, path: string) {
  for (const [w, size] of WIDTHS) {
    await page.setViewportSize(size);
    for (const theme of ["dark", "light"]) {
      await page.evaluate((t) => {
        localStorage.setItem("rogue-theme", t);
      }, theme);
      await page.goto(path);
      await page.waitForLoadState("networkidle");
      await page.waitForTimeout(300);
      await capture(page, `${OUT}/${name}-${w}-${theme}`);
    }
  }
}

async function firstHref(page: Page, path: string, selector: string) {
  await page.goto(path);
  await page.waitForLoadState("networkidle");
  return page.locator(selector).first().getAttribute("href");
}

test("live screens", async ({ page }) => {
  test.skip(!email || !password, "no credentials");
  test.setTimeout(300_000);
  await page.goto("/login");
  await shoot(page, "00-login", "/login");
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await page.waitForURL(/\/overview$/);

  const alert = await firstHref(page, "/alerts?status=all", "table a.row-link");
  const ai = await firstHref(page, "/sessions?alert=yes", "table a.row-link");
  const human = await firstHref(page, "/sessions?alert=no", "table a.row-link");
  for (const [name, path] of [
    ["10-alerts", "/alerts"],
    ["20-alert-detail", alert],
    ["30-sessions", "/sessions"],
    ["40-session-ai", ai],
    ["41-session-human", human],
    ["50-hosts", "/hosts"],
    ["60-model", "/settings/model"],
  ] as const) {
    if (path) await shoot(page, name, path);
  }
});
