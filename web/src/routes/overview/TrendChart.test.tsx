import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { TrendChart } from "./TrendChart";

const DAYS = [
  { date: "2026-10-26", ai_like: 3, unclear: 2, human_like: 4, too_short: 0, alerts_opened: 1 },
  { date: "2026-10-27", ai_like: 1, unclear: 0, human_like: 6, too_short: 1, alerts_opened: 0 },
];

/** The chart uses the session strip's encoding: solid = AI-like, hatched = unclear, solid blue = human-like. */
describe("trend chart encoding", () => {
  it("draws AI-like and human-like solid, and only unclear with a hatch pattern", () => {
    const { container } = render(<TrendChart days={DAYS} />);
    const plot = container.querySelector(".trend__plot svg")!;

    const patterns = [...container.querySelectorAll("pattern")];
    expect(patterns).toHaveLength(1);
    const hatch = patterns[0]!;
    expect(hatch.querySelector("line.trend__unc-line")).not.toBeNull();
    expect(hatch.getAttribute("patternTransform")).toBe("rotate(45)");

    const fill = (kind: string) =>
      [...plot.querySelectorAll(`rect.trend__seg--${kind}`)].map((r) => r.getAttribute("fill"));
    expect(fill("ai")).toEqual([null, null]); // solid: the colour comes from the stylesheet
    expect(fill("human")).toEqual([null, null]);
    expect(fill("unc")).toEqual([`url(#${hatch.id})`]); // only the day that has unclear sessions

    const legend = container.querySelector(".trend__legend")!;
    const swatch = (i: number) => legend.querySelectorAll("li")[i]!.querySelector("rect")!;
    expect(swatch(0).getAttribute("fill")).toBeNull(); // AI-like
    expect(swatch(1).getAttribute("fill")).toBe(`url(#${hatch.id})`); // Unclear
    expect(swatch(2).getAttribute("fill")).toBeNull(); // Human-like
  });
});
