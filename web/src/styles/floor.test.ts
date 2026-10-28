import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
const read = (f: string) => readFileSync(new URL(f, import.meta.url), "utf8");
const base = read("./base.css");
const overview = read("./overview.css");
const screens = read("./screens.css");
const settings = read("./settings.css");
const shell = read("./shell.css");
const tokens = read("./tokens.css");

const FLOOR_PX = 13;

function px(value: string, unit: string): number {
  return unit === "px" ? Number(value) : Number(value) * 16;
}

describe("type size floor", () => {
  it("has no font-size or size token below 13 px", () => {
    expect(screens.length).toBeGreaterThan(1000);
    const small: string[] = [];
    for (const [name, css] of Object.entries({
      base,
      overview,
      screens,
      settings,
      shell,
      tokens,
    })) {
      for (const m of css.matchAll(/(font-size|--fs-[\w-]+)\s*:\s*([\d.]+)(rem|px)\b/g)) {
        if (px(m[2]!, m[3]!) < FLOOR_PX) small.push(`${name}: ${m[0]}`);
      }
      // A bare em below 1 shrinks below the floor from any parent; only max()/clamp() may use one.
      for (const m of css.matchAll(/font-size\s*:\s*(0?\.\d+)em\b/g))
        small.push(`${name}: ${m[0]}`);
    }
    expect(small).toEqual([]);
  });

  it("keeps a still tint on fresh rows when motion is reduced", () => {
    const block = /prefers-reduced-motion:\s*reduce\)\s*\{\s*tr\.is-fresh td\s*\{([^}]*)\}/.exec(
      screens,
    );
    expect(block?.[1]).toContain("background-color: var(--fresh)");
  });
});
