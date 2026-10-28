import { expect, test } from "@playwright/test";

// Smoke test of the built SPA behind the proxy: the login page loads under the CSP without a violation.
test("login page loads under the CSP", async ({ page }) => {
  const violations: string[] = [];
  await page.addInitScript(() => {
    document.addEventListener("securitypolicyviolation", (event) => {
      const w = window as unknown as { __csp: string[] };
      (w.__csp ??= []).push(`${event.violatedDirective} ${event.blockedURI}`);
    });
  });

  const response = await page.goto("/alerts");
  expect(response?.status()).toBe(200);
  const csp = response?.headers()["content-security-policy"] ?? "";
  expect(csp).toContain("default-src 'none'");
  expect(csp).toContain("script-src 'self' 'sha256-");

  // Signed out: the guard moves /alerts to /login.
  await expect(page).toHaveURL(/\/login$/);
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
  await expect(page.getByLabel("Email")).toBeVisible();

  // The theme script ran under the CSP, and the self-hosted fonts loaded.
  await expect(page.locator("html")).toHaveAttribute("data-theme", /^(dark|light)$/);
  await expect
    .poll(() => page.evaluate(() => document.fonts.check('600 1em "Source Serif 4 Wordmark"')))
    .toBe(true);

  violations.push(
    ...(await page.evaluate(() => (window as unknown as { __csp?: string[] }).__csp ?? [])),
  );
  expect(violations).toEqual([]);
});

// Needs the bootstrap admin of the dev stack; skipped without credentials in the environment.
const email = process.env["ROGUE_E2E_EMAIL"];
const password = process.env["ROGUE_E2E_PASSWORD"];

test("the bootstrap admin signs in, and a wrong password is refused", async ({ page }) => {
  test.skip(!email || !password, "ROGUE_E2E_EMAIL and ROGUE_E2E_PASSWORD are not set");

  await page.goto("/login");
  await page.getByLabel("Email").fill(email ?? "");
  await page.getByLabel("Password").fill("not-the-password-0000");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert")).toContainText("The email or password is wrong.");

  await page.getByLabel("Password").fill(password ?? "");
  await page.getByRole("button", { name: "Sign in" }).click();
  // A fresh bootstrap admin must change the password first; after that the alerts screen shows.
  await expect(page).toHaveURL(/\/(password|overview)$/);
  // Sign out sits in the closed account menu, so it is attached but hidden.
  await expect(
    page.getByRole("button", { name: /Sign out|Change password/, includeHidden: true }).first(),
  ).toBeAttached();
});
