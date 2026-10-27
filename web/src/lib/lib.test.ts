import { describe, expect, it } from "vitest";
import { crossings, cusumX, rollingX, RULE, traceScale } from "../components/Trace";
import { CALIBRATION } from "../test/fixtures";
import { modelVersion, prob } from "./format";
import { splitRedactions } from "./redact";

describe("splitRedactions", () => {
  it("splits on placeholders and keeps everything else literal", () => {
    expect(splitRedactions("a <REDACTED:aws_key> b <b>x</b>")).toEqual([
      { text: "a " },
      { redacted: "aws_key", text: "<REDACTED:aws_key>" },
      { text: " b <b>x</b>" },
    ]);
    expect(splitRedactions("<REDACTED:bad kind>")).toEqual([{ text: "<REDACTED:bad kind>" }]);
  });
});

describe("prob", () => {
  it("never rounds a score onto the other side of a 0.9964 threshold", () => {
    expect(prob(0.9963)).toBe("0.9963");
    expect(prob(0.99999)).toBe("> 0.9999");
    expect(prob(0.42)).toBe("0.42");
    expect(prob(0.00001)).toBe("< 0.0001");
  });
});

describe("modelVersion", () => {
  it("turns a timestamped release tag into a dated version and leaves other tags alone", () => {
    expect(modelVersion("authorship-20261024-131347")).toBe("v2026-10-24");
    expect(modelVersion("custom-tag")).toBe("custom-tag");
  });
});

describe("threshold-normalised trace axis", () => {
  const s = traceScale(CALIBRATION);
  it("puts each statistic's own alert level on the rule", () => {
    expect(rollingX(CALIBRATION.rolling_threshold!, s)).toBe(RULE);
    expect(cusumX(CALIBRATION.cusum_threshold!, s)).toBe(RULE);
    expect(rollingX(0, s)).toBeLessThan(RULE);
    expect(rollingX(3, s)).toBeGreaterThan(RULE);
  });
  it("finds crossings in both directions", () => {
    const pts = [0, 2, 0.5].map((r, i) => ({
      seq: i + 1,
      trace: { rolling: r, cusum: null, n_kept: 6 },
    }));
    expect(crossings(pts, s)).toEqual([
      { seq: 2, stat: "rolling", up: true },
      { seq: 3, stat: "rolling", up: false },
    ]);
  });
});
