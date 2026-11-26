import { useEffect, useRef, type ReactNode } from "react";

/**
 * A native-disclosure menu button. The panel closes on Escape (focus returns to the button), on an outside click and when
 * an item is clicked. `up` opens it above the button (for a bar at the bottom of the page), `start` aligns it left.
 */
export function Menu({
  summary,
  summaryClass = "btn",
  label,
  className,
  up = false,
  start = false,
  disabled = false,
  children,
}: {
  summary: ReactNode;
  summaryClass?: string;
  /** Accessible name of the button and the group. */
  label: string;
  className?: string;
  up?: boolean;
  start?: boolean;
  disabled?: boolean;
  children: ReactNode;
}) {
  const menu = useRef<HTMLDetailsElement>(null);
  const button = useRef<HTMLElement>(null);
  const close = () => {
    if (menu.current) menu.current.open = false;
  };
  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      const el = menu.current;
      if (el?.open && e.target instanceof Node && !el.contains(e.target)) el.open = false;
    };
    document.addEventListener("mousedown", onDown);
    return () => {
      document.removeEventListener("mousedown", onDown);
    };
  }, []);
  const panel = ["menu-btn__panel", up && "menu-btn__panel--up", start && "menu-btn__panel--start"]
    .filter(Boolean)
    .join(" ");
  return (
    // eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- Escape closes the native disclosure
    <details
      className={className ? `menu-btn ${className}` : "menu-btn"}
      ref={menu}
      onKeyDown={(e) => {
        if (e.key === "Escape" && menu.current?.open) {
          e.stopPropagation();
          close();
          button.current?.focus();
        }
      }}
    >
      <summary
        className={summaryClass}
        ref={button}
        aria-label={label}
        aria-disabled={disabled || undefined}
        onClick={(e) => {
          if (disabled) e.preventDefault();
        }}
      >
        {summary}
      </summary>
      <div
        className={panel}
        role="group"
        aria-label={label}
        // Capture phase: focus is back on the button before the item's own handler runs, so a dialog it opens
        // remembers the button (not the item, which is hidden by then) as the place to return focus to.
        onClickCapture={(e) => {
          if (e.target instanceof Element && e.target.closest("button")) {
            button.current?.focus();
            close();
          }
        }}
      >
        {children}
      </div>
    </details>
  );
}
