import { useEffect, useId, useRef, type RefObject } from "react";
import { createPortal } from "react-dom";
import { useDialogFocus } from "../../components/useDialogFocus";

// Typing targets keep their keys; checkboxes, radios and buttons do not.
const TYPING =
  'textarea, select, [contenteditable=""], [contenteditable="true"], input:not([type="checkbox"], [type="radio"], [type="button"], [type="submit"])';
const DIALOG = '[role="dialog"], [role="alertdialog"]';

export const SHORTCUTS: { keys: string; does: string }[] = [
  { keys: "j", does: "Next alert" },
  { keys: "k", does: "Previous alert" },
  { keys: "x", does: "Select or deselect the focused alert" },
  { keys: "Enter", does: "Open the focused alert" },
  { keys: "?", does: "Show this list" },
];

/**
 * Queue keys. They do nothing while typing in a field, with a modifier held, or while a dialog is open. j and k move
 * focus between rows (so a screen reader announces the row); Enter opens a row only when the row itself has focus.
 */
export function useQueueKeys(
  rows: RefObject<HTMLElement | null>,
  on: { toggle: (id: string) => void; open: (id: string) => void; help: () => void },
) {
  const handlers = useRef(on);
  useEffect(() => {
    handlers.current = on;
  });
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
      const t = e.target;
      if (t instanceof Element && t.closest(TYPING)) return;
      if (document.querySelector(DIALOG)) return;
      const list = [...(rows.current?.querySelectorAll<HTMLElement>("tr[data-alert-id]") ?? [])];
      const at = list.findIndex((r) => r.contains(document.activeElement));
      const here = at >= 0 ? list[at] : undefined;
      switch (e.key) {
        case "j":
        case "k": {
          const next = at < 0 ? 0 : at + (e.key === "j" ? 1 : -1);
          const row = list[Math.min(Math.max(next, 0), list.length - 1)];
          if (!row) return;
          e.preventDefault();
          row.focus();
          row.scrollIntoView?.({ block: "nearest" });
          return;
        }
        case "x":
          if (here?.dataset["alertId"]) {
            e.preventDefault();
            handlers.current.toggle(here.dataset["alertId"]);
          }
          return;
        case "Enter":
          if (here && t === here && here.dataset["alertId"]) {
            e.preventDefault();
            handlers.current.open(here.dataset["alertId"]);
          }
          return;
        case "?":
          e.preventDefault();
          handlers.current.help();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
    };
  }, [rows]);
}

/** The keyboard shortcuts, in a modal. Mount it only while open. */
export function ShortcutsDialog({ onClose }: { onClose: () => void }) {
  const titleId = useId();
  const panel = useRef<HTMLDivElement>(null);
  useDialogFocus(panel, onClose);
  return createPortal(
    <div className="dialog-scrim">
      <div
        ref={panel}
        className="dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
      >
        <h2 id={titleId}>Keyboard shortcuts</h2>
        <div className="dialog__body">
          <dl className="shortcuts">
            {SHORTCUTS.map((s) => (
              <div key={s.keys}>
                <dt>
                  <kbd>{s.keys}</kbd>
                </dt>
                <dd>{s.does}</dd>
              </div>
            ))}
          </dl>
          <p className="meta">They work on the alert list, and not while you type in a field.</p>
        </div>
        <div className="dialog__actions">
          <button type="button" className="btn btn--primary" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
