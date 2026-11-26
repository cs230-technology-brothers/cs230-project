// Splits command text on the scrubber's placeholders so the UI can style them without ever parsing markup.
const PLACEHOLDER = /<REDACTED:([A-Za-z0-9_]+)>/g;

export type Piece = { text: string } | { redacted: string; text: string };

// Control characters and the invisible format characters that reorder or hide text (bidi marks, embeddings and
// isolates, zero-width spaces, the byte order mark). A command containing U+202E would otherwise be read backwards.
const INVISIBLE = /[\p{Cc}\u200B-\u200F\u2028\u2029\u202A-\u202E\u2060-\u2069\uFEFF]/gu;

/** The text with each of those characters shown as `<U+202E>`; tab stays, newlines are split by the caller. */
export function showInvisible(text: string): string {
  return text.replace(INVISIBLE, (ch) =>
    ch === "\t"
      ? ch
      : `<U+${(ch.codePointAt(0) ?? 0).toString(16).toUpperCase().padStart(4, "0")}>`,
  );
}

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
