// Splits command text on the scrubber's placeholders so the UI can style them without ever parsing markup.
const PLACEHOLDER = /<REDACTED:([A-Za-z0-9_]+)>/g;

export type Piece = { text: string } | { redacted: string; text: string };

export function splitRedactions(text: string): Piece[] {
  const out: Piece[] = [];
  let last = 0;
  for (const m of text.matchAll(PLACEHOLDER)) {
    const at = m.index;
    if (at > last) out.push({ text: text.slice(last, at) });
    out.push({ redacted: m[1] ?? "", text: m[0] });
    last = at + m[0].length;
  }
  if (last < text.length) out.push({ text: text.slice(last) });
  return out;
}
