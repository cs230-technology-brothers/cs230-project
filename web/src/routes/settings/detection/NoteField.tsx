import { useId } from "react";

export const NOTE_MAX = 500;

/** The server trims the note and needs 1–500 characters. */
export function noteOk(text: string): boolean {
  const n = text.trim().length;
  return n >= 1 && n <= NOTE_MAX;
}

export function NoteField({
  label,
  help,
  value,
  onChange,
}: {
  label: string;
  help: string;
  value: string;
  onChange: (text: string) => void;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <textarea
        id={id}
        rows={2}
        maxLength={NOTE_MAX}
        required
        autoComplete="off"
        aria-describedby={`${id}-d`}
        value={value}
        onChange={(e) => {
          onChange(e.target.value);
        }}
      />
      <span className="field__hint" id={`${id}-d`}>
        {help} {value.length} of {NOTE_MAX} characters.
      </span>
    </div>
  );
}
