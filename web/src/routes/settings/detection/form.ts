import { useState } from "react";
import {
  usePolicyPreview,
  type PolicyChoice,
  type PresetName,
  type S,
  type Scope,
} from "../../../api/queries";
import { fromDraft, sameValues, toDraft, type Draft, type NumberKey } from "./copy";

type Picked = PresetName | "advanced" | null;
type Overview = S["PolicyOverview"] | undefined;

export const DETECTION_OFF_CONFIRMATION = "detection_off_confirmation";
export const DETECTION_OFF_PHRASE = "turn off detection";

/**
 * The admin's working copy of a detection change: which preset card or advanced values are the candidate, the
 * last preview for exactly that candidate, and the warnings the admin has ticked.
 */
export function useDetectionForm(overview: Overview, groupId: Scope = null) {
  const [picked, setPicked] = useState<Picked>(null);
  const [base, setBase] = useState<PresetName | null>(null);
  const [draftState, setDraft] = useState<Draft | null>(null);
  const [daysState, setDays] = useState<number | null>(null);
  const [result, setResult] = useState<{ key: string; data: S["PreviewResult"] } | null>(null);
  const [acked, setAcked] = useState<string[]>([]);
  const [confirmation, setConfirmation] = useState("");
  const preview = usePolicyPreview(groupId);

  const presets = overview?.presets ?? [];
  const active = overview?.active;
  const activePreset = active?.kind === "preset" ? active.preset : null;
  const baseName: PresetName = base ?? activePreset ?? "balanced";
  const baseValues = presets.find((p) => p.name === baseName)?.values;
  const draft = draftState ?? (active ? toDraft(active.values) : null);
  const days = daysState ?? overview?.preview_default_days ?? 30;

  const parsed = picked === "advanced" && draft ? fromDraft(draft) : null;
  const localErrors: Partial<Record<NumberKey, string>> = parsed?.errors ?? {};
  let choice: PolicyChoice | null = null;
  if (picked !== null && picked !== "advanced") choice = { preset: picked };
  else if (parsed?.values) choice = { values: parsed.values };

  // A group that inherits has no setting of its own, so even a copy of the global one is a change.
  const inherited = overview?.inherited ?? false;
  const unchanged =
    choice === null ||
    (!inherited &&
      ("preset" in choice
        ? choice.preset === activePreset
        : active !== undefined && sameValues(choice.values, active.values)));
  const key = JSON.stringify({ choice, days });
  const current = result?.key === key ? result.data : null;

  async function check(): Promise<S["PreviewResult"] | null> {
    if (!choice || unchanged) return null;
    const requestKey = key;
    const data = await preview.mutateAsync({ choice, days });
    setResult({ key: requestKey, data });
    return data;
  }

  function pick(name: PresetName) {
    const values = presets.find((p) => p.name === name)?.values;
    setPicked(name);
    setBase(name);
    if (values) setDraft(toDraft(values));
  }

  return {
    groupId,
    group: overview?.group ?? null,
    inherited,
    selected: picked === "advanced" ? null : (picked ?? activePreset),
    advanced: picked === "advanced",
    pick,
    draft,
    edit(next: Draft) {
      setDraft(next);
      setPicked("advanced");
    },
    reset: () => {
      pick(baseName);
    },
    baseName,
    baseValues,
    localErrors,
    choice,
    unchanged,
    days,
    setDays,
    current,
    running: preview.isPending,
    runError: preview.error,
    /** Previews the candidate; rejects when the server could not answer. */
    check,
    run: () => {
      check().catch(() => undefined);
    },
    acked,
    toggleAck(code: string) {
      setAcked((a) => (a.includes(code) ? a.filter((c) => c !== code) : [...a, code]));
    },
    confirmation,
    setConfirmation,
    clear() {
      setPicked(null);
      setBase(null);
      setDraft(null);
      setResult(null);
      setAcked([]);
      setConfirmation("");
      preview.reset();
    },
  };
}

export type DetectionForm = ReturnType<typeof useDetectionForm>;

/** Warning codes still to tick, and whether the typed confirmation is still missing. */
export function outstanding(
  result: S["PreviewResult"],
  acked: string[],
  confirmation: string,
): { codes: string[]; phrase: boolean } {
  const required = result.acknowledgements_required;
  return {
    codes: required.filter((c) => c !== DETECTION_OFF_CONFIRMATION && !acked.includes(c)),
    phrase: required.includes(DETECTION_OFF_CONFIRMATION) && confirmation !== DETECTION_OFF_PHRASE,
  };
}
