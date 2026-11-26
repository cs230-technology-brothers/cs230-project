import { useMemo, useRef, useState, type KeyboardEvent } from "react";
import type { S } from "../api/queries";

type Band = S["StripItem"]["band"];

// Height and fill carry the class as well as colour: tall solid ▲ AI-like, mid hatched ◆ unclear, short ● human-like,
// a hairline for lines that were not scored.
const BAND_WORD: Record<Band, string> = {
  very_likely: "AI likely",
  unclear: "unclear",
  unlikely: "human likely",
  not_scored: "not scored",
};
const BAND_CLS: Record<Band, string> = {
  very_likely: "ai",
  unclear: "unc",
  unlikely: "human",
  not_scored: "none",
};

const MAX_CELLS = 120;
const RANK: Record<Band, number> = { very_likely: 3, unclear: 2, unlikely: 1, not_scored: 0 };

export type Cell = {
  from: number;
  to: number;
  band: Band;
  onset: boolean;
  alert: boolean;
  driving: boolean;
  /** The command a click or Enter goes to. */
  jump: number;
};

/** One cell per command, or per bucket of consecutive commands past `MAX_CELLS`; a bucket shows its strongest band. */
export function buildCells(
  items: S["StripItem"][],
  marks: { onset: number | null; alert: number | null; driving: ReadonlySet<number> },
): Cell[] {
  const size = Math.max(1, Math.ceil(items.length / MAX_CELLS));
  const cells: Cell[] = [];
  for (let i = 0; i < items.length; i += size) {
    const group = items.slice(i, i + size);
    const first = group[0];
    const last = group[group.length - 1];
    if (!first || !last) continue;
    let top = first;
    for (const it of group) if (RANK[it.band] > RANK[top.band]) top = it;
    cells.push({
      from: first.seq,
      to: last.seq,
      band: top.band,
      onset: group.some((it) => it.seq === marks.onset),
      alert: group.some((it) => it.seq === marks.alert),
      driving: group.some((it) => marks.driving.has(it.seq)),
      jump: top.seq,
    });
  }
  return cells;
}

export function cellLabel(c: Cell): string {
  const extra = [
    c.onset && "AI-like activity starts here",
    c.alert && "alert opened here",
    c.driving && "triggered the alert",
  ].filter(Boolean);
  const single = c.from === c.to;
  const what = single ? `Command ${c.from}` : `Commands ${c.from}–${c.to}`;
  const band = single ? BAND_WORD[c.band] : `${BAND_WORD[c.band]} (strongest)`;
  return `${what}: ${band}${extra.length ? `, ${extra.join(", ")}` : ""}`;
}

/**
 * A mini-map of the session: one cell per command, by band, with the onset, the alert and the commands that triggered
 * it marked. The cells are one toolbar stop with arrow-key movement; Enter or click jumps to the command.
 */
export function SessionStrip({
  strip,
  onset,
  alertSeq,
  driving,
  onJump,
}: {
  strip: S["Strip"];
  onset: number | null;
  alertSeq: number | null;
  driving: ReadonlySet<number>;
  onJump: (seq: number) => void;
}) {
  const [active, setActive] = useState(0);
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  const cells = useMemo(
    () => buildCells(strip.items, { onset, alert: alertSeq, driving }),
    [strip.items, onset, alertSeq, driving],
  );
  if (cells.length === 0) return null;
  const at = Math.min(active, cells.length - 1);

  const move = (to: number) => {
    const next = Math.max(0, Math.min(cells.length - 1, to));
    setActive(next);
    refs.current[next]?.focus();
  };
  const onKeyDown = (e: KeyboardEvent) => {
    const keys: Record<string, number> = {
      ArrowRight: at + 1,
      ArrowLeft: at - 1,
      Home: 0,
      End: cells.length - 1,
    };
    const to = keys[e.key];
    if (to === undefined) return;
    e.preventDefault();
    move(to);
  };

  return (
    <div className="strip">
      <div
        className="strip__cells"
        role="toolbar"
        aria-label={`Session strip: ${strip.items.length} commands. Arrow keys move, Enter jumps to the command.`}
        onKeyDown={onKeyDown}
      >
        {cells.map((c, i) => (
          <button
            key={c.from}
            type="button"
            ref={(el) => {
              refs.current[i] = el;
            }}
            tabIndex={i === at ? 0 : -1}
            className={`strip__cell strip__cell--${BAND_CLS[c.band]}${c.driving ? " is-driving" : ""}${c.onset ? " is-onset" : ""}${c.alert ? " is-alert" : ""}`}
            aria-label={cellLabel(c)}
            onFocus={() => {
              setActive(i);
            }}
            onClick={() => {
              onJump(c.jump);
            }}
          >
            <span className="strip__bar" aria-hidden="true" />
          </button>
        ))}
      </div>
      <ul className="strip__key" aria-label="Strip key">
        <li>
          <span className="strip__sw strip__sw--ai" aria-hidden="true" /> AI likely
        </li>
        <li>
          <span className="strip__sw strip__sw--unc" aria-hidden="true" /> Unclear
        </li>
        <li>
          <span className="strip__sw strip__sw--human" aria-hidden="true" /> Human likely
        </li>
        <li>
          <span className="strip__sw strip__sw--none" aria-hidden="true" /> Not scored
        </li>
        {onset !== null && (
          <li>
            <span className="strip__sw strip__sw--onset" aria-hidden="true" /> AI-like activity
            starts
          </li>
        )}
        {alertSeq !== null && (
          <li>
            <span className="strip__sw strip__sw--alert" aria-hidden="true" /> Alert opened
          </li>
        )}
        {driving.size > 0 && (
          <li>
            <span className="strip__sw strip__sw--driving" aria-hidden="true" /> Triggered the alert
          </li>
        )}
      </ul>
      {strip.truncated && (
        <p className="meta">
          Showing the first {strip.items.length.toLocaleString("en-US")} commands.
        </p>
      )}
    </div>
  );
}
