import { describe, expect, it } from "vitest";
import { crossings, cusumX, rollingX, RULE, traceScale } from "../components/Trace";
import { CALIBRATION } from "../test/fixtures";
import { age, coarse, modelVersion, prob } from "./format";
import { aiLikeCounts, commandBand, sessionLikelihood } from "./likelihood";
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
  it("never rounds a score onto the other side of a 0.9964 or 0.9992 threshold", () => {
    expect(prob(0.9991)).toBe("0.9991");
    expect(prob(0.9993)).toBe("0.9993");
    expect(prob(0.9963)).toBe("0.9963");
    expect(prob(0.99999)).toBe("> 0.9999");
    expect(prob(0.42)).toBe("0.42");
    expect(prob(0.00001)).toBe("< 0.0001");
  });
});

describe("modelVersion", () => {
  it("turns a timestamped release tag into a dated version and leaves other tags alone", () => {
    expect(modelVersion("authorship-20261024-131347")).toBe("v2026-10-24");
    expect(modelVersion("authorship-20261114-153013")).toBe("v2026-11-14");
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
  it("takes the levels of the policy the session was judged under, not the calibration's", () => {
    const conservative = traceScale(CALIBRATION, {
      rolling_threshold: 0,
      cusum_threshold: 30,
      a_ref: 6,
      n_min: 8,
      k: 20,
    });
    expect(conservative).toMatchObject({ tr: 0, h: 30, aRef: 6, nMin: 8, k: 20 });
    expect(conservative.clip).toBe(CALIBRATION.clip);
    expect(rollingX(0, conservative)).toBe(RULE);
    expect(traceScale(CALIBRATION, { rolling_threshold: null }).tr).toBe(
      CALIBRATION.rolling_threshold,
    );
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

describe("sessionLikelihood (DESIGN.md bands)", () => {
  // T_R 1, A_ref 3: margin = (R_max - 1) / 2.
  const base = { n_kept: 10, n_min: 5, rolling_threshold: 1, cusum_threshold: 8, cusum_max: 0 };
  const opts = { aRef: 3, ended: true, nEvents: 10 };
  const band = (rollingMax: number, extra = {}) =>
    sessionLikelihood({ ...base, rolling_max: rollingMax, ...extra }, opts);

  it("maps the severity margin onto the band cut-offs 0.5 / 0.25 / 0", () => {
    expect(band(3)).toMatchObject({ band: "very_likely", margin: 1 });
    expect(band(2)).toMatchObject({ band: "very_likely", margin: 0.5 });
    expect(band(1.9)).toMatchObject({ band: "likely" });
    expect(band(1.5)).toMatchObject({ band: "likely", margin: 0.25 });
    expect(band(1.4)).toMatchObject({ band: "unclear" });
    expect(band(1)).toMatchObject({ band: "unclear", margin: 0 });
    expect(band(0.5)).toMatchObject({ band: "unlikely" });
  });
  it("calls a CUSUM-only crossing unclear", () => {
    expect(band(0.5, { cusum_max: 9 })).toMatchObject({ band: "unclear", by: "cusum" });
  });
  it("prefers the server's own margin when the snapshot has one", () => {
    expect(band(1.1, { margin: 0.3 })).toMatchObject({ band: "likely", margin: 0.3 });
  });
  it("gives no band below the minimum count, and says why", () => {
    const few = { ...base, rolling_max: 3, n_kept: 2 };
    expect(sessionLikelihood(few, opts)).toEqual({ none: "too_short" });
    // A score row with nothing kept on an ended session is "too short" as the server files it, not "scoring" for ever.
    expect(sessionLikelihood({ ...base, n_kept: 0 }, { ...opts, nEvents: 12 })).toEqual({
      none: "too_short",
    });
    expect(
      sessionLikelihood({ ...base, n_kept: 0 }, { ...opts, nEvents: 12, ended: false }),
    ).toEqual({
      none: "scoring",
    });
    expect(sessionLikelihood(null, { ...opts, nMin: 5, nEvents: 12 })).toEqual({
      none: "scoring",
    });
    expect(sessionLikelihood(few, { ...opts, ended: false })).toEqual({ none: "not_enough_yet" });
    expect(sessionLikelihood(null, { ...opts, nMin: 5, nEvents: 1 })).toEqual({
      none: "too_short",
    });
    expect(sessionLikelihood(null, { ...opts, ended: false, nEvents: 3 })).toEqual({
      none: "scoring",
    });
    expect(sessionLikelihood({ ...base, rolling_max: 3 }, { ...opts, aRef: null })).toEqual({
      none: "uncalibrated",
    });
  });
  it("trusts an alert's stats even when the snapshot omits the count", () => {
    const snap = { rolling_threshold: 1, rolling_max: 3 };
    expect(sessionLikelihood(snap, { ...opts, alerted: true })).toMatchObject({
      band: "very_likely",
    });
  });
});

describe("commandBand", () => {
  const thr = { alert: 0.9964, balanced: 0.5 };
  it("follows the API verdict, and never calls one command merely Likely", () => {
    expect(commandBand(0.999, "ai", thr)).toBe("very_likely");
    expect(commandBand(0.7, "lean_ai", thr)).toBe("unclear");
    expect(commandBand(0.1, "human", thr)).toBe("unlikely");
  });
  it("falls back to the release thresholds without a verdict", () => {
    expect(commandBand(0.9964, null, thr)).toBe("very_likely");
    expect(commandBand(0.5, null, thr)).toBe("unclear");
    expect(commandBand(0.49, null, thr)).toBe("unlikely");
    expect(commandBand(0.9, null, null)).toBeNull();
  });
});

describe("aiLikeCounts", () => {
  const thr = { alert: 0.9964, balanced: 0.5 };
  const ev = (
    kind: string,
    scoring: string,
    p_ai: number | null,
    verdict: "ai" | "human" | null,
  ) => ({
    kind,
    scoring,
    p_ai,
    verdict,
  });
  it("counts only scored typed and sh -c commands that are very likely AI", () => {
    const events = [
      ev("typed_line", "scored", 0.1, "human"),
      ev("shell_c", "scored", 0.999, "ai"),
      ev("typed_line", "scored", 0.9965, null),
      ev("typed_line", "masked", null, null),
      ev("exec", "scored", 0.999, "ai"),
    ];
    expect(aiLikeCounts(events, thr)).toEqual({ scored: 3, aiLike: 2 });
  });
});

describe("relative time", () => {
  it("uses one coarse unit", () => {
    expect(coarse(45)).toBe("45 s");
    expect(coarse(566 * 60)).toBe("9 h");
    expect(coarse(50 * 3600)).toBe("2 d");
    expect(age("2026-10-25T00:00:00Z", Date.parse("2026-10-25T00:17:30Z"))).toBe("17 min ago");
  });
});
