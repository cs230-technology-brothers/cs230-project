export function Wordmark() {
  return (
    <>
      <span className="wm-text">rogue</span>
      <svg className="wm-trace" viewBox="0 0 40 20" aria-hidden="true" focusable="false">
        <line className="wm-rule" x1="0" y1="9" x2="40" y2="9" />
        <path
          className="wm-pen"
          d="M1 15 C6 15 7 13 10 13 S14 16 17 12 S21 3 24 4 S28 13 31 11 S36 6 39 7"
        />
      </svg>
    </>
  );
}
