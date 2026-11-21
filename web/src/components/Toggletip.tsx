import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Icon } from "./Icon";

const GAP = 6;
const MAX_W = 288;

/**
 * A toggletip: a button that shows extra detail on click, tap, Enter or Space, and closes on Escape, outside press or
 * scroll. The popover is fixed-positioned so table scroll regions never clip it, and it follows the button in the DOM
 * so screen readers reach it next.
 */
export function Toggletip({
  label,
  name,
  children,
  className,
}: {
  label: ReactNode;
  /** Accessible name of the button when the visible label alone is not enough. */
  name?: string;
  children: ReactNode;
  className?: string;
}) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState({ top: 0, left: 0 });
  const wrap = useRef<HTMLSpanElement>(null);
  const btn = useRef<HTMLButtonElement>(null);
  const id = useId();

  useEffect(() => {
    if (!open) return;
    const close = () => {
      setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        btn.current?.focus();
      }
    };
    const onDown = (e: PointerEvent) => {
      if (!(e.target instanceof Node) || !wrap.current?.contains(e.target)) setOpen(false);
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onDown);
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onDown);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
    };
  }, [open]);

  return (
    <span className="tt" ref={wrap}>
      <button
        type="button"
        ref={btn}
        className={className ? `tt__btn ${className}` : "tt__btn"}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        aria-label={name}
        onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          setPos({
            top: r.bottom + GAP,
            left: Math.max(GAP, Math.min(r.left, window.innerWidth - MAX_W - GAP)),
          });
          setOpen((o) => !o);
        }}
      >
        {label}
        <Icon name="info" className="tt__i" />
      </button>
      {open && (
        <span id={id} className="tip tip--fixed" style={{ top: pos.top, left: pos.left }}>
          {children}
        </span>
      )}
    </span>
  );
}
