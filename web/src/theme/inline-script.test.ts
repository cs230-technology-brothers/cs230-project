// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeEach, describe, expect, it } from "vitest";

// vitest runs from web/.
const html = readFileSync(resolve(process.cwd(), "index.html"), "utf8");
const script = /<script>([\s\S]*?)<\/script>/.exec(html)?.[1] ?? "";

function run(stored: string | null, systemLight: boolean) {
  localStorage.clear();
  if (stored !== null) localStorage.setItem("rogue-theme", stored);
  window.matchMedia = (() => ({
    matches: systemLight,
    addEventListener: () => undefined,
  })) as unknown as typeof window.matchMedia;
  // eslint-disable-next-line @typescript-eslint/no-implied-eval
  (new Function(script) as () => void)();
  return [
    document.documentElement.getAttribute("data-theme"),
    document.documentElement.getAttribute("data-theme-pref"),
  ];
}

describe("inline theme script of index.html", () => {
  beforeEach(() => {
    document.documentElement.removeAttribute("data-theme");
  });

  it("is the only inline script and is not empty", () => {
    expect(script.length).toBeGreaterThan(50);
    expect(html.match(/<script(?![^>]*\bsrc=)[^>]*>/g)).toHaveLength(1);
  });

  it.each([
    [null, false, ["dark", "system"]],
    [null, true, ["light", "system"]],
    ["light", false, ["light", "light"]],
    ["dark", true, ["dark", "dark"]],
    ["garbage", true, ["light", "system"]],
  ] as const)("stored %s, system light %s -> %j", (stored, systemLight, expected) => {
    expect(run(stored, systemLight)).toEqual(expected);
  });
});
