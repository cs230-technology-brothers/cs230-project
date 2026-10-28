import { useId, useState } from "react";
import { PolicyRejectedError, useSavePolicy, type S } from "../../../api/queries";
import { ConfirmDialog } from "../../../components/ConfirmDialog";
import { describeError } from "../../../components/bits";
import { PRESET_LABEL } from "./copy";
import { outstanding, type DetectionForm } from "./form";
import { NoteField, noteOk } from "./NoteField";
import { ImpactHeadline } from "./PreviewPanel";

function why(form: DetectionForm, note: string): string | null {
  if (Object.keys(form.localErrors).length > 0) return "Fix the marked values in Advanced first.";
  if (form.choice === null) return "Pick a preset or change a value to save it.";
  if (form.unchanged) return "This is already in force. Pick another preset or change a value.";
  if (!noteOk(note)) return "Write a short note about why you are changing it.";
  return null;
}

function rejectedText(error: unknown): string {
  if (error instanceof PolicyRejectedError) {
    const reasons = error.rejected.errors.map((i) => i.message);
    if (reasons.length > 0) return reasons.join(" ");
    if (error.rejected.error === "acknowledgement_required")
      return "Some warnings still need to be accepted in Advanced.";
  }
  return `Couldn't save: ${describeError(error)}.`;
}

function Confirm({
  form,
  result,
  active,
  note,
  onDone,
  onCancel,
}: {
  form: DetectionForm;
  result: S["PreviewResult"];
  active: S["ActivePolicy"];
  note: string;
  onDone: (saved: S["ActivePolicy"]) => void;
  onCancel: () => void;
}) {
  const save = useSavePolicy(form.groupId);
  const choice = form.choice;
  if (!choice) return null;
  const required = result.acknowledgements_required;
  const target = "preset" in choice ? PRESET_LABEL[choice.preset] : "your advanced values";
  const now = active.version === null ? active.name : `${active.name} v${String(active.version)}`;
  return (
    <ConfirmDialog
      title="Save this detection setting?"
      confirmLabel="Save and apply"
      busy={save.isPending}
      onCancel={onCancel}
      onConfirm={() => {
        save.mutate(
          {
            choice,
            note: note.trim(),
            acknowledged: form.acked.filter((c) => required.includes(c)),
            confirmation: required.includes("detection_off_confirmation")
              ? form.confirmation
              : undefined,
          },
          { onSuccess: onDone },
        );
      }}
    >
      <p>
        {form.inherited && form.group ? (
          <>
            Give <strong>{form.group.name}</strong> its own setting, <strong>{target}</strong>,
            instead of the global <strong>{now}</strong>.
          </>
        ) : (
          <>
            Replace <strong>{now}</strong> with <strong>{target}</strong>
            {form.group && (
              <>
                {" "}
                for hosts in <strong>{form.group.name}</strong>
              </>
            )}
            .
          </>
        )}{" "}
        New sessions are judged by it right away; alerts already raised keep the setting they fired
        under.
      </p>
      {result.impact ? (
        <ImpactHeadline impact={result.impact} />
      ) : (
        <p className="notice">No preview numbers are available for this change.</p>
      )}
      {result.impact_warnings.map((w) => (
        <p className="notice" key={w.code}>
          {w.message}
        </p>
      ))}
      {result.warnings.length > 0 && (
        <>
          <p>Warnings on this setting:</p>
          <ul>
            {result.warnings.map((w) => (
              <li key={w.code}>{w.message}</li>
            ))}
          </ul>
        </>
      )}
      <p className="meta">Note: {note.trim()}</p>
      {save.error && (
        <p className="notice" role="alert">
          {rejectedText(save.error)}
        </p>
      )}
    </ConfirmDialog>
  );
}

export function SavePanel({ form, active }: { form: DetectionForm; active: S["ActivePolicy"] }) {
  const id = useId();
  const [note, setNote] = useState("");
  const [confirming, setConfirming] = useState<S["PreviewResult"] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const blocked = why(form, note);

  async function start() {
    setProblem(null);
    setSaved(null);
    setChecking(true);
    try {
      const result = form.current ?? (await form.check());
      if (!result) return;
      if (!result.valid) {
        setProblem("Fix the marked values in Advanced first.");
        return;
      }
      const left = outstanding(result, form.acked, form.confirmation);
      if (left.codes.length > 0 || left.phrase) {
        setProblem(
          "Accept every warning in Advanced first" +
            (left.phrase ? ", and type the confirmation phrase." : "."),
        );
        return;
      }
      setConfirming(result);
    } catch (e) {
      setProblem(`Couldn't run the preview: ${describeError(e)}.`);
    } finally {
      setChecking(false);
    }
  }

  return (
    <section className="save" aria-labelledby={`${id}-h`}>
      <h2 className="detection-h" id={`${id}-h`}>
        Save this setting
      </h2>
      <div role="status">
        {saved && (
          <p className="notice" key={saved}>
            {saved}
          </p>
        )}
      </div>
      <NoteField
        label="Why are you changing it?"
        help="Kept in the history below."
        value={note}
        onChange={setNote}
      />
      {blocked && (
        <p className="meta" id={`${id}-why`}>
          {blocked}
        </p>
      )}
      {problem && (
        <p className="notice" role="alert">
          {problem}
        </p>
      )}
      <div>
        <button
          type="button"
          className="btn btn--primary"
          disabled={blocked !== null || checking || form.running}
          aria-describedby={blocked ? `${id}-why` : undefined}
          onClick={() => void start()}
        >
          {checking ? "Checking…" : "Save setting…"}
        </button>
      </div>
      {confirming && (
        <Confirm
          form={form}
          result={confirming}
          active={active}
          note={note}
          onCancel={() => {
            setConfirming(null);
          }}
          onDone={(done) => {
            setConfirming(null);
            setNote("");
            form.clear();
            setSaved(
              `Saved: ${done.name}${done.version === null ? "" : ` v${String(done.version)}`} is now in force${form.group ? ` for ${form.group.name}` : ""}. Alerts already raised keep the setting they fired under.`,
            );
          }}
        />
      )}
    </section>
  );
}
