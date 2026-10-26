import type { Page } from "@playwright/test";

// Viewport-sized shots only (full-page captures of long sessions run past 15000 px): the first
// screen, then up to `extra` more screens scrolled down for long pages, as `<base>-s1.png`, ...
export async function capture(page: Page, base: string, extra = 2) {
  await page.evaluate(() => {
    window.scrollTo(0, 0);
  });
  await page.screenshot({ path: `${base}.png` });
  const { inner, total } = await page.evaluate(() => ({
    inner: window.innerHeight,
    total: document.documentElement.scrollHeight,
  }));
  for (let i = 1; i <= extra && i * inner < total; i++) {
    await page.evaluate((y) => {
      window.scrollTo(0, y);
    }, i * inner);
    await page.waitForTimeout(100);
    await page.screenshot({ path: `${base}-s${i}.png` });
  }
}
