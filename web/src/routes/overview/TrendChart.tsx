import { useEffect, useId, useRef, useState, type RefObject } from "react";
import type { S } from "../../api/queries";
import { count, shortDate } from "../../lib/format";

type Day = S["TrendDay"];

const H = 200;
const TOP = 24;
const BOTTOM = 26;
const LEFT = 34;
const RIGHT = 4;
const FALLBACK_W = 640;

/** The element's width in px, so SVG text keeps its real size at any screen width. */
function useWidth(ref: RefObject<HTMLElement | null>): number {
  const [width, setWidth] = useState(FALLBACK_W);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([entry]) => {
      if (entry && entry.contentRect.width > 0)
        setWidth(Math.max(280, Math.round(entry.contentRect.width)));
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
    };
  }, [ref]);
  return width;
}

/** Fills that differ in pattern as well as hue: hatch = AI-like, dots = unclear, solid = human-like. */
function Defs({ uid }: { uid: string }) {
  return (
    <defs>
      <pattern
        id={`${uid}-ai`}
        width="6"
        height="6"
        patternUnits="userSpaceOnUse"
        patternTransform="rotate(45)"
      >
        <rect width="6" height="6" className="trend__ai-bg" />
        <line x1="0" y1="0" x2="0" y2="6" className="trend__ai-line" />
      </pattern>
      <pattern id={`${uid}-unc`} width="5" height="5" patternUnits="userSpaceOnUse">
        <rect width="5" height="5" className="trend__unc-bg" />
        <circle cx="2.5" cy="2.5" r="1.1" className="trend__unc-dot" />
      </pattern>
    </defs>
  );
}

function Swatch({ uid, kind }: { uid: string; kind: "ai" | "unc" | "human" | "alert" }) {
  return (
    <svg className="trend__swatch" viewBox="0 0 14 14" aria-hidden="true" focusable="false">
      {kind === "alert" ? (
        <rect x="3" y="3" width="8" height="8" className="trend__alert" />
      ) : (
        <rect
          x="0.5"
          y="0.5"
          width="13"
          height="13"
          className={`trend__seg trend__seg--${kind}`}
          fill={kind === "human" ? undefined : `url(#${uid}-${kind})`}
        />
      )}
    </svg>
  );
}

export function trendSummary(days: Day[]): string {
  const sum = (f: (d: Day) => number) => days.reduce((n, d) => n + f(d), 0);
  const ai = sum((d) => d.ai_like);
  const alerts = sum((d) => d.alerts_opened);
  let text =
    `Last ${days.length} days: ${count(ai, "session")} AI-like, ` +
    `${count(
      sum((d) => d.unclear),
      "session",
    )} unclear and ` +
    `${count(
      sum((d) => d.human_like),
      "session",
    )} human-like; ` +
    `${count(alerts, "alert")} opened.`;
  const busiest = days.reduce<Day | null>((b, d) => (d.ai_like > (b?.ai_like ?? 0) ? d : b), null);
  if (busiest) text += ` Most AI-like sessions: ${shortDate(busiest.date)} (${busiest.ai_like}).`;
  return text;
}

/** Stacked bars per UTC day with an alerts-opened lane; the table under it carries the same numbers. */
export function TrendChart({ days }: { days: Day[] }) {
  const wrap = useRef<HTMLDivElement>(null);
  const width = useWidth(wrap);
  const uid = `trend${useId().replace(/\W/g, "")}`;
  const n = days.length;
  const max = Math.max(1, ...days.map((d) => d.ai_like + d.unclear + d.human_like));
  const plotW = width - LEFT - RIGHT;
  const plotH = H - TOP - BOTTOM;
  const slot = plotW / Math.max(n, 1);
  const bw = Math.max(4, slot * 0.66);
  const y = (v: number) => TOP + plotH - (v / max) * plotH;
  const step = n <= 14 ? 2 : 5;

  return (
    <div className="trend">
      <p className="trend__summary">{trendSummary(days)}</p>
      <div ref={wrap} className="trend__plot">
        <svg
          width={width}
          height={H}
          viewBox={`0 0 ${width} ${H}`}
          role="img"
          aria-label="Chart of sessions per day: AI-like, unclear and human-like, with alerts opened. The summary above and the table below give the numbers."
        >
          <Defs uid={uid} />
          <line x1={LEFT} x2={width - RIGHT} y1={y(max)} y2={y(max)} className="trend__grid" />
          <line x1={LEFT} x2={width - RIGHT} y1={y(0)} y2={y(0)} className="trend__axis" />
          <text x={LEFT - 6} y={y(0) + 4} textAnchor="end" className="trend__tick">
            0
          </text>
          <text x={LEFT - 6} y={y(max) + 4} textAnchor="end" className="trend__tick">
            {max}
          </text>
          {days.map((d, i) => {
            const x = LEFT + i * slot + (slot - bw) / 2;
            const mid = LEFT + i * slot + slot / 2;
            let base = 0;
            const segs = (
              [
                ["ai", d.ai_like],
                ["unc", d.unclear],
                ["human", d.human_like],
              ] as const
            ).flatMap(([kind, v]) => {
              if (v <= 0) return [];
              const top = base + v;
              const rect = (
                <rect
                  key={kind}
                  x={x}
                  y={y(top)}
                  width={bw}
                  height={y(base) - y(top)}
                  className={`trend__seg trend__seg--${kind}`}
                  fill={kind === "human" ? undefined : `url(#${uid}-${kind})`}
                />
              );
              base = top;
              return [rect];
            });
            return (
              <g key={d.date}>
                <title>
                  {`${shortDate(d.date)}: ${d.ai_like} AI-like, ${d.unclear} unclear, ${d.human_like} human-like, ${count(d.alerts_opened, "alert")} opened`}
                </title>
                {segs}
                {d.alerts_opened > 0 && (
                  <rect x={mid - 4} y={TOP - 18} width={8} height={8} className="trend__alert" />
                )}
                {i % step === 0 && (
                  <text x={mid} y={H - 8} textAnchor="middle" className="trend__tick">
                    {shortDate(d.date)}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>
      <ul className="trend__legend" aria-label="Chart key">
        <li>
          <Swatch uid={uid} kind="ai" /> AI-like (hatched)
        </li>
        <li>
          <Swatch uid={uid} kind="unc" /> Unclear (dotted)
        </li>
        <li>
          <Swatch uid={uid} kind="human" /> Human-like (solid)
        </li>
        <li>
          <Swatch uid={uid} kind="alert" /> Alert opened
        </li>
      </ul>
      <details className="trend__table">
        <summary>Show as a table</summary>
        <div className="table-scroll" role="region" aria-label="Daily sessions table" tabIndex={0}>
          <table>
            <caption className="sr-only">Sessions per UTC day by how the model judged them</caption>
            <thead>
              <tr>
                <th scope="col">Date</th>
                <th scope="col">AI-like</th>
                <th scope="col">Unclear</th>
                <th scope="col">Human-like</th>
                <th scope="col">Too short to judge</th>
                <th scope="col">Alerts opened</th>
              </tr>
            </thead>
            <tbody>
              {days.map((d) => (
                <tr key={d.date}>
                  <th scope="row">{shortDate(d.date)}</th>
                  <td>{d.ai_like}</td>
                  <td>{d.unclear}</td>
                  <td>{d.human_like}</td>
                  <td>{d.too_short}</td>
                  <td>{d.alerts_opened}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
