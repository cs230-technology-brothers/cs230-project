import { useId, useState, type ReactNode } from "react";
import type { S } from "../../../api/queries";
import { Icon } from "../../../components/Icon";
import { Toggletip } from "../../../components/Toggletip";
import { fmt, PRESET_LABEL, type Draft, type NumberKey, type SwitchKey } from "./copy";
import { DETECTION_OFF_PHRASE, type DetectionForm } from "./form";

type FieldDef = { key: NumberKey; label: string; help: string; attr: string; note?: string };

const FIELDS: FieldDef[] = [
  {
    key: "n_min",
    attr: "n_min",
    label: "Commands before alerting",
    help: "A session needs at least this many scored commands before it can alert. Fewer alerts sooner, on thinner evidence.",
  },
  {
    key: "k",
    attr: "k",
    label: "Window size",
    help: "How many of the latest commands the sustained-activity check averages over. A larger window is steadier but slower to react.",
  },
  {
    key: "T_R",
    attr: "T_R",
    label: "Sustained-activity threshold",
    help: "Alert when the recent commands' average AI evidence reaches this level. Higher is stricter. Below 0 can alert while the evidence still leans human.",
  },
  {
    key: "h",
    attr: "h",
    label: "Build-up threshold",
    help: "Alert when AI-like commands add up past this level, even if no recent window is strong enough. Higher needs more AI-like commands in a row.",
  },
  {
    key: "kappa",
    attr: "kappa",
    label: "Drift",
    help: "How much evidence each neutral command removes from the build-up. It is fit from the model's data; changing it changes what the build-up threshold means.",
    note: "Fit from data: change it only if you know why. The build-up threshold means something else afterwards.",
  },
];

const BANDS: FieldDef[] = [
  {
    key: "b1",
    attr: "bands",
    label: "Low severity from",
    help: "Severity follows how far the sustained-activity evidence is past its threshold, from 0 to 1 (1 is the strongest evidence). Alerts below this edge show as Watch.",
  },
  {
    key: "b2",
    attr: "bands",
    label: "Medium severity from",
    help: "Alerts from this edge up to the next show as Medium. Must be above the Low edge.",
  },
  {
    key: "b3",
    attr: "bands",
    label: "High severity from",
    help: "Alerts from this edge show as High. Above 1 nothing can ever be High.",
  },
];

const TRIGGERS: { key: SwitchKey; label: string; help: string }[] = [
  {
    key: "rolling",
    label: "Sustained activity",
    help: "Alerts when the recent commands, on average, look AI-written. Severity comes from this check, so with it off every alert is Watch.",
  },
  {
    key: "cusum",
    label: "Build-up",
    help: "Alerts when AI-like commands add up over time. It notices a person handing over to an agent sooner.",
  },
  {
    key: "scrub_evasion",
    label: "Redaction blocked commands",
    help: "Alerts when a session sent commands the host could not safely redact. This is a security control: turn it off only on purpose.",
  },
];

function defaultOf(key: NumberKey, v: S["PolicyValues"]): number {
  switch (key) {
    case "b1":
      return v.bands[0] ?? 0;
    case "b2":
      return v.bands[1] ?? 0;
    case "b3":
      return v.bands[2] ?? 0;
    default:
      return v[key];
  }
}

function Help({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Toggletip label="" name={`About ${label}`}>
      {children}
    </Toggletip>
  );
}

function Problems({ id, items }: { id: string; items: string[] }) {
  if (items.length === 0) return null;
  return (
    <ul className="field__errors" id={id}>
      {items.map((m) => (
        <li key={m}>
          <Icon name="alert-circle" />
          {m}
        </li>
      ))}
    </ul>
  );
}

/** The server's reasons for one field (`bands` covers three inputs, `switches` the toggles). */
function messagesFor(issues: S["Issue"][], ...fields: string[]): string[] {
  return issues.filter((i) => fields.includes(i.field)).map((i) => i.message);
}

function NumberField({
  def,
  draft,
  defaults,
  local,
  server,
  onChange,
}: {
  def: FieldDef;
  draft: Draft;
  defaults: S["PolicyValues"] | undefined;
  local: string | undefined;
  server: string[];
  onChange: (key: NumberKey, text: string) => void;
}) {
  const id = useId();
  const errors = [...(local ? [local] : []), ...server];
  return (
    <div className="field adv-field">
      <div className="adv-field__label">
        <label htmlFor={id}>{def.label}</label>
        <Help label={def.label}>{def.help}</Help>
      </div>
      <input
        id={id}
        type="text"
        inputMode="decimal"
        autoComplete="off"
        spellCheck={false}
        value={draft[def.key]}
        aria-invalid={errors.length > 0}
        aria-describedby={`${id}-d ${id}-e`}
        onChange={(e) => {
          onChange(def.key, e.target.value);
        }}
      />
      <span className="field__hint" id={`${id}-d`}>
        {defaults ? `Default ${fmt(defaultOf(def.key, defaults))}` : ""}
        {def.note && <span className="adv-field__note"> {def.note}</span>}
      </span>
      <Problems id={`${id}-e`} items={errors} />
    </div>
  );
}

export function AdvancedForm({
  form,
  intro,
  onCheck,
}: {
  form: DetectionForm;
  intro: string;
  onCheck: () => void;
}) {
  const [open, setOpen] = useState(false);
  const draft = form.draft;
  const result = form.current;
  const issues = result?.errors ?? [];
  const warnings = result?.warnings ?? [];
  const required = result?.acknowledgements_required ?? [];
  const phraseId = useId();
  const general = issues.filter(
    (i) =>
      ![
        "k",
        "n_min",
        "T_R",
        "h",
        "kappa",
        "bands",
        "switches",
        "rolling",
        "cusum",
        "scrub_evasion",
      ].includes(i.field),
  );
  if (!draft) return null;

  const set = (key: NumberKey, text: string) => {
    form.edit({ ...draft, [key]: text });
  };

  return (
    <details
      className="advanced"
      open={open || form.advanced}
      onToggle={(e) => {
        setOpen(e.currentTarget.open);
      }}
    >
      <summary>Advanced</summary>
      <div className="advanced__body">
        <p className="meta">{intro}</p>
        {general.length > 0 && <Problems id="adv-general" items={general.map((i) => i.message)} />}
        <div className="adv-grid">
          {FIELDS.map((def) => (
            <NumberField
              key={def.key}
              def={def}
              draft={draft}
              defaults={form.baseValues}
              local={form.localErrors[def.key]}
              server={messagesFor(issues, def.attr)}
              onChange={set}
            />
          ))}
        </div>
        <fieldset className="adv-set">
          <legend>Severity bands</legend>
          <div className="adv-grid">
            {BANDS.map((def) => (
              <NumberField
                key={def.key}
                def={def}
                draft={draft}
                defaults={form.baseValues}
                local={form.localErrors[def.key]}
                server={def.key === "b1" ? messagesFor(issues, "bands") : []}
                onChange={set}
              />
            ))}
          </div>
        </fieldset>
        <fieldset className="adv-set">
          <legend>Alert when</legend>
          <div className="adv-triggers">
            {TRIGGERS.map((t) => (
              <span className="adv-trigger" key={t.key}>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={draft[t.key]}
                    onChange={(e) => {
                      form.edit({ ...draft, [t.key]: e.target.checked });
                    }}
                  />
                  {t.label}
                </label>
                <Help label={t.label}>{t.help}</Help>
              </span>
            ))}
          </div>
          <Problems
            id="adv-switches"
            items={messagesFor(issues, "switches", "rolling", "cusum", "scrub_evasion")}
          />
        </fieldset>

        {warnings.length > 0 && (
          <fieldset className="adv-set adv-warnings">
            <legend>
              {required.length > 0
                ? "Tick each warning to accept it before saving"
                : "Things to know about this setting"}
            </legend>
            <ul>
              {warnings.map((w) => (
                <li key={w.code}>
                  {required.includes(w.code) ? (
                    <label className="check">
                      <input
                        type="checkbox"
                        checked={form.acked.includes(w.code)}
                        onChange={() => {
                          form.toggleAck(w.code);
                        }}
                      />
                      {w.message}
                    </label>
                  ) : (
                    <span>{w.message}</span>
                  )}
                </li>
              ))}
            </ul>
            {required.includes("detection_off_confirmation") && (
              <div className="field">
                <label htmlFor={phraseId}>
                  Type "{DETECTION_OFF_PHRASE}" to confirm that nothing will alert
                </label>
                <input
                  id={phraseId}
                  type="text"
                  autoComplete="off"
                  spellCheck={false}
                  value={form.confirmation}
                  onChange={(e) => {
                    form.setConfirmation(e.target.value);
                  }}
                />
              </div>
            )}
          </fieldset>
        )}

        <div className="adv-actions">
          <button
            type="button"
            className="btn btn--sm"
            onClick={onCheck}
            disabled={form.running || !form.advanced}
          >
            Check values
          </button>
          <button type="button" className="btn btn--sm btn--ghost" onClick={form.reset}>
            Reset to preset
            <span className="sr-only"> {PRESET_LABEL[form.baseName]}</span>
          </button>
        </div>
      </div>
    </details>
  );
}
