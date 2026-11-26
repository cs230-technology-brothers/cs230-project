import { useId, useRef, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { useDialogFocus } from "./useDialogFocus";

/**
 * A right-side modal drawer: focus moves in on open, Tab stays inside, Esc and the close button close it, and focus
 * returns to whatever opened it. Mount it only while open.
 */
export function Drawer({
  title,
  onClose,
  closeLabel = "Close technical details",
  children,
}: {
  title: string;
  onClose: () => void;
  closeLabel?: string;
  children: ReactNode;
}) {
  const titleId = useId();
  const panel = useRef<HTMLDivElement>(null);
  useDialogFocus(panel, onClose);

  return createPortal(
    <div className="drawer-scrim">
      <button
        type="button"
        className="drawer-backdrop"
        tabIndex={-1}
        aria-label={closeLabel}
        onClick={onClose}
      />
      <div
        ref={panel}
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
      >
        <div className="drawer__head">
          <h2 id={titleId}>{title}</h2>
          <button type="button" className="btn btn--sm" onClick={onClose}>
            Close
          </button>
        </div>
        <div className="drawer__body">{children}</div>
      </div>
    </div>,
    document.body,
  );
}
