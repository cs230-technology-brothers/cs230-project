import type { ReactNode } from "react";
import type { S } from "../api/queries";
import { stat } from "../lib/format";
import { Icon } from "./Icon";

/**
 * The trace gutter (DESIGN.md "Trace strip", architecture.md Q9). The server's session statistic is a rolling mean R
 * of clipped log-odds over the last k scored commands, alerting at R ≥ T_R, plus a CUSUM S alerting at S ≥ h. The
 * two live on different scales, so the axis is threshold-normalised: the dashed rule is each statistic's own alert
 * level. Left of it, R runs from −clip up to T_R and S from 0 up to h; right of it, R runs from T_R to A_ref (so the
 * distance past the rule is the severity margin) and S from h to 2h.
 */
export const RULE = 60;
const LEFT = 8;
const RIGHT = 92;
const DOT_Y = 13;

export type TraceScale = {
  tr: number | null;
  h: number | null;
  aRef: number;
  clip: number;
  k: number;
  nMin: number;
};

export function traceScale(cal: S["CalibrationSummary"] | null | undefined): TraceScale {
  const clip = cal?.clip ?? 10;
  return {
    tr: cal?.rolling_threshold ?? null,
    h: cal?.cusum_threshold ?? null,
    aRef: cal?.a_ref ?? clip,
    clip,
    k: cal?.k ?? 10,
    nMin: cal?.n_min ?? 5,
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

const mid = (a: number | null, b: number) => (a === null ? b : (a + b) / 2);

function Pen({
  prev,
  cur,
  next,
  className,
}: {
  prev: number | null;
  cur: number;
  next: number | null;
  className: string;
}) {
  return (
    <>
      {prev !== null && (
        <line className={className} x1={`${mid(prev, cur)}%`} y1="0" x2={`${cur}%`} y2={DOT_Y} />
      )}
      {next !== null && (
        <line className={className} x1={`${cur}%`} y1={DOT_Y} x2={`${mid(next, cur)}%`} y2="100%" />
      )}
    </>
  );
}

/** One row's slice of the trace. `prev`/`next` are the neighbours' points, so the pen is continuous across rows. */
export function TraceCell({
  prev,
  cur,
  next,
  scale,
  notches,
}: {
  prev: S["TracePoint"] | null;
  cur: S["TracePoint"];
  next: S["TracePoint"] | null;
  scale: TraceScale;
  notches: Crossing[];
}) {
  const rx = (p: S["TracePoint"] | null) =>
    p === null || p.rolling === null ? null : rollingX(p.rolling, scale);
  const cx = (p: S["TracePoint"] | null) =>
    p === null || p.cusum === null ? null : cusumX(p.cusum, scale);
  const r = rx(cur);
  const c = cx(cur);
  const above = cur.rolling !== null && scale.tr !== null && cur.rolling >= scale.tr;
  const warming = cur.n_kept > 0 && cur.n_kept < scale.nMin;
  return (
    <td className="trace">
      <svg className="trace__svg" aria-hidden="true" focusable="false">
        <line className="trace__thr" x1={`${RULE}%`} x2={`${RULE}%`} y1="0" y2="100%" />
        {c !== null && <Pen prev={cx(prev)} cur={c} next={cx(next)} className="trace__cusum" />}
        {r !== null && <Pen prev={rx(prev)} cur={r} next={rx(next)} className="trace__line" />}
        {r !== null && (
          <svg x={`${r}%`} y={DOT_Y} overflow="visible">
            {above ? (
              <polygon
                className={`trace__dot trace__dot--ai${warming ? " is-warming" : ""}`}
                points="0,-3.5 3.5,2.5 -3.5,2.5"
              />
            ) : (
              <circle
                className={`trace__dot trace__dot--human${warming ? " is-warming" : ""}`}
                r="2.5"
              />
            )}
          </svg>
        )}
      </svg>
      {notches.map((n) => (
        <a
          key={n.stat}
          className={`notch ${n.up ? "notch--up" : "notch--down"}`}
          href={`#cmd-${n.seq}`}
          style={{ left: `${RULE}%` }}
        >
          <span className="sr-only">{crossingText(n)}</span>
        </a>
      ))}
    </td>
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
        scored commands (hollow dot).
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
