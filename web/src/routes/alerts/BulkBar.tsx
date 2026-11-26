import { AssigneeItems } from "../../components/Assignee";
import { Icon } from "../../components/Icon";
import { Menu } from "../../components/Menu";
import type { Verdict } from "../../api/queries";
import { BULK_MAX } from "./bulk";

const RESOLUTIONS: { v: Verdict; label: string }[] = [
  { v: "agent", label: "AI agent" },
  { v: "human", label: "Human (false alarm)" },
  { v: "mixed", label: "Both" },
];

/** Sticky bar under the queue: "N selected · Start review · Close as ▾ · Assign ▾ · Clear". */
export function BulkBar({
  n,
  busy,
  onReview,
  onClose,
  onAssign,
  onClear,
}: {
  n: number;
  busy: boolean;
  onReview: () => void;
  onClose: (v: Verdict) => void;
  onAssign: (userId: string | null) => void;
  onClear: () => void;
}) {
  return (
    <div className="bulk-bar" role="region" aria-label="Bulk actions">
      <p className="bulk-bar__n">
        <strong>{n} selected</strong>
        {n >= BULK_MAX && <span className="meta"> (the most one action takes)</span>}
      </p>
      <div className="bulk-bar__actions">
        <button type="button" className="btn" disabled={busy} onClick={onReview}>
          Start review
        </button>
        <Menu
          up
          start
          label="Close as"
          disabled={busy}
          summary={
            <>
              Close as
              <Icon name="chevron-down" />
            </>
          }
        >
          {RESOLUTIONS.map((r) => (
            <button
              key={r.v}
              type="button"
              className="menu-item"
              onClick={() => {
                onClose(r.v);
              }}
            >
              {r.label}
            </button>
          ))}
        </Menu>
        <Menu
          up
          start
          label="Assign"
          disabled={busy}
          summary={
            <>
              Assign
              <Icon name="chevron-down" />
            </>
          }
        >
          <AssigneeItems onPick={onAssign} />
        </Menu>
        <button type="button" className="btn btn--ghost" disabled={busy} onClick={onClear}>
          Clear
        </button>
      </div>
    </div>
  );
}
