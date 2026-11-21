import type { ReactNode } from "react";
import type { S } from "../api/queries";
import { stat } from "../lib/format";
import { Icon } from "./Icon";

/**
 * The trace strip scale (DESIGN.md "Trace strip", architecture.md Q9). The server's session statistic is a rolling mean R
 * of clipped log-odds over the last k scored commands, alerting at R ≥ T_R, plus a CUSUM S alerting at S ≥ h. The
 * two live on different scales, so the axis is threshold-normalised: the dashed rule is each statistic's own alert
 * level. Left of it, R runs from −clip up to T_R and S from 0 up to h; right of it, R runs from T_R to A_ref (so the
 * distance past the rule is the severity margin) and S from h to 2h.
 */
export const RULE = 60;
const LEFT = 8;
const RIGHT = 92;

export type TraceScale = {
  tr: number | null;
  h: number | null;
  aRef: number;
  clip: number;
  k: number;
  nMin: number;
};

/** The levels a session was judged against: the policy snapshot of an alert or the score row of a session. */
export type Judged = {
  rolling_threshold?: number | null;
  cusum_threshold?: number | null;
  a_ref?: number | null;
  n_min?: number | null;
  k?: number | null;
};

/** The axis scale: the active calibration's clip, with the levels of the policy the session was judged under. */
export function traceScale(
  cal: S["CalibrationSummary"] | null | undefined,
  judged?: Judged | null,
): TraceScale {
  const clip = cal?.clip ?? 10;
  return {
    tr: judged?.rolling_threshold ?? cal?.rolling_threshold ?? null,
    h: judged?.cusum_threshold ?? cal?.cusum_threshold ?? null,
    aRef: judged?.a_ref ?? cal?.a_ref ?? clip,
    clip,
    k: judged?.k ?? cal?.k ?? 10,
    nMin: judged?.n_min ?? cal?.n_min ?? 5,
  };
}

function lerp(v: number, lo: number, hi: number, x0: number, x1: number): number {
  const t = hi === lo ? 1 : (v - lo) / (hi - lo);
  return x0 + Math.min(1, Math.max(0, t)) * (x1 - x0);
}

export function rollingX(r: number, s: TraceScale): number {
  // Uncalibrated: a plain −clip..clip axis with the rule at 0 log-odds (P = 0.5); the header says so.
  const tr = s.tr ?? 0;
  return r < tr
    ? lerp(r, -s.clip, tr, LEFT, RULE)
    : lerp(r, tr, Math.max(s.aRef, tr + 1e-6), RULE, RIGHT);
}

export function cusumX(c: number, s: TraceScale): number | null {
  if (s.h === null) return null;
  return c < s.h ? lerp(c, 0, s.h, LEFT, RULE) : lerp(c, s.h, 2 * s.h, RULE, RIGHT);
}

export type Crossing = { seq: number; stat: "rolling" | "cusum"; up: boolean };

/** Where R or S crosses its alert level between consecutive loaded events. */
export function crossings(
  points: { seq: number; trace: S["TracePoint"] }[],
  s: TraceScale,
): Crossing[] {
  const out: Crossing[] = [];
  let prevR: number | null = null;
  let prevC: number | null = null;
  for (const { seq, trace } of points) {
    if (s.tr !== null && trace.rolling !== null) {
      const above = trace.rolling >= s.tr;
      if (prevR !== null && above !== prevR >= s.tr) out.push({ seq, stat: "rolling", up: above });
      prevR = trace.rolling;
    }
    if (s.h !== null && trace.cusum !== null) {
      const above = trace.cusum >= s.h;
      if (prevC !== null && above !== prevC >= s.h) out.push({ seq, stat: "cusum", up: above });
      prevC = trace.cusum;
    }
  }
  return out;
}

export function crossingText(c: Crossing): string {
  const what = c.stat === "rolling" ? "Sustained AI-like commands" : "AI-like activity building up";
  return `${what}: crosses its alert level ${c.up ? "upward" : "downward"} at command ${c.seq}`;
}

/** Short visible label of a crossing, e.g. "AI-like from #4". */
export function crossingLabel(c: Crossing): string {
  return c.up ? `AI-like from #${c.seq}` : `Back below at #${c.seq}`;
}

const CHART_W = 320;
const CHART_H = 96;

/**
 * The session trace as one chart: R (solid) and S (dotted) over the command sequence on the threshold-normalised axis,
 * so the dashed rule is each statistic's own alert level. Text alternatives are the label and the crossings list.
 */
export function TraceChart({
  points,
  scale,
}: {
  points: { seq: number; trace: S["TracePoint"] }[];
  scale: TraceScale;
}) {
  const n = points.length;
  const x = (i: number) => (n <= 1 ? CHART_W / 2 : 4 + (i / (n - 1)) * (CHART_W - 8));
  const y = (axis: number) => CHART_H - (axis / 100) * CHART_H;
  const line = (axis: (p: S["TracePoint"]) => number | null) =>
    points
      .flatMap((p, i) => {
        const v = axis(p.trace);
        return v === null ? [] : [`${x(i).toFixed(1)},${y(v).toFixed(1)}`];
      })
      .join(" ");
  const r = line((p) => (p.rolling === null ? null : rollingX(p.rolling, scale)));
  const s = line((p) => (p.cusum === null ? null : cusumX(p.cusum, scale)));
  return (
    <svg
      className="trace-chart"
      viewBox={`0 0 ${CHART_W} ${CHART_H}`}
      role="img"
      aria-label={`Trace of ${n} commands: rolling mean R and CUSUM S against their alert levels`}
    >
      <line className="trace__thr" x1="0" x2={CHART_W} y1={y(RULE)} y2={y(RULE)} />
      {s && <polyline className="trace__cusum" points={s} fill="none" />}
      {r && <polyline className="trace__line" points={r} fill="none" />}
    </svg>
  );
}

/** The trace legend, collapsed under "About this chart": says plainly what the pen, the dotted line and the rule are. */
export function TraceLegend({ scale }: { scale: TraceScale }) {
  let body: ReactNode;
  if (scale.tr === null) {
    body = (
      <p>
        <span className="lg-pen" aria-hidden="true" /> The line is the average AI evidence
        (log-odds) of the last {scale.k} scored commands; the dashed rule is P(AI) = 0.5. This model
        has no tuning yet, so no session alert level exists and no alert can open.
      </p>
    );
  } else {
    body = (
      <p>
        <span className="lg-pen" aria-hidden="true" /> <strong>Sustained AI-like commands</strong>{" "}
        (rolling mean): average AI evidence (log-odds) of the last {scale.k} scored commands; alert
        level {stat(scale.tr)} (T<sub>R</sub>).{" "}
        {scale.h !== null && (
          <>
            <span className="lg-cusum" aria-hidden="true" />{" "}
            <strong>AI-like activity building up</strong> (CUSUM): evidence that keeps adding up;
            alert level {stat(scale.h)} (h).{" "}
          </>
        )}
        <span className="lg-rule" aria-hidden="true" /> The dashed rule is each line's own alert
        level; right of it, the distance is the severity margin. Neither alerts before {scale.nMin}{" "}
        scored commands.
      </p>
    );
  }
  return (
    <details className="trace-legend">
      <summary>
        About this chart <Icon name="info" />
      </summary>
      {body}
    </details>
  );
}

export function CalibrationNote({ cal }: { cal: S["CalibrationSummary"] | null | undefined }) {
  if (!cal) return <p className="meta">No calibration: the worker scores but opens no alerts.</p>;
  const bound =
    cal.fa_upper95 === null
      ? "no false-alarm bound"
      : `false alarms ≤ ${(cal.fa_upper95 * 100).toFixed(1)}% of human sessions (95% upper bound${
          cal.fa_count !== null && cal.fa_n !== null
            ? `, ${cal.fa_count} of ${cal.fa_n} held-out`
            : ""
        })`;
  return (
    <p className="meta">
      {cal.provisional ? (
        <span className="tag tag--prov">Provisional</span>
      ) : (
        <span className="tag">Calibrated</span>
      )}{" "}
      {bound}
    </p>
  );
}
