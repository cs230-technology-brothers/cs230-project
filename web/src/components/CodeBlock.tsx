import { useState } from "react";

/** A shell snippet with a copy button. `label` names it for assistive tech; the text is rendered as a text node only. */
export function CodeBlock({ label, text }: { label: string; text: string }) {
  const [said, setSaid] = useState("");
  return (
    <div className="code-block">
      <div className="code-block__text" role="region" aria-label={label} tabIndex={0}>
        <pre>
          <code>{text}</code>
        </pre>
      </div>
      <div className="code-block__act">
        <button
          type="button"
          className="btn btn--sm"
          aria-label={`Copy ${label}`}
          onClick={() => {
            navigator.clipboard.writeText(text).then(
              () => {
                setSaid("Copied");
              },
              () => {
                setSaid("Couldn't copy: select the text and copy it by hand.");
              },
            );
          }}
        >
          Copy
        </button>
        <span className="code-block__said" role="status">
          {said}
        </span>
      </div>
    </div>
  );
}
