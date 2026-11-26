import { useId } from "react";
import type { PresetName, S } from "../../../api/queries";
import { Toggletip } from "../../../components/Toggletip";
import { tuningText } from "../../../components/Evidence";
import { shortUtc } from "../../../lib/format";
import { alertsAfter, BASIS_LABEL } from "./copy";

/** "Balanced · v1 · changed by X on DATE · note", with the preliminary-tuning caveat. */
export function ActiveSummary({
  active,
  calibration,
}: {
  active: S["ActivePolicy"];
  calibration: S["CalibrationSummary"] | null | undefined;
}) {
  const parts: string[] = [active.name];
  if (active.version !== null) parts.push(`v${active.version}`);
  else parts.push("default");
  if (active.activated_by && active.activated_at) {
    parts.push(`changed by ${active.activated_by} on ${shortUtc(active.activated_at)} UTC`);
  }
  if (active.note) parts.push(active.note);
  return (
    <div className="panel pad detection-now">
      <h2>In force now</h2>
      <p className="detection-now__line">
        <span>{parts.join(" · ")}</span>
        {calibration?.provisional && (
          <Toggletip label="Preliminary tuning" className="detection-now__prelim">
            {tuningText(calibration)}
          </Toggletip>
        )}
      </p>
      {active.state === "refused" && (
        <p className="notice" role="alert">
          The saved setting cannot be applied to this model, so the default Balanced setting is in
          force.
        </p>
      )}
      {active.state === "implicit" && (
        <p className="meta">
          Nothing has been saved yet, so the default Balanced setting is in force.
        </p>
      )}
    </div>
  );
}

function CardBody({ p, current }: { p: S["PresetInfo"]; current: boolean }) {
  return (
    <>
      <span className="preset__head">
        <span className="preset__name">{p.label}</span>
        {current && <span className="tag tag--current">Current</span>}
        <span className={`tag${p.basis === "estimated" ? " tag--prov" : ""}`}>
          {BASIS_LABEL[p.basis]}
        </span>
      </span>
      <span className="preset__line">{p.one_liner}</span>
      <span className="preset__after">Alerts after about {alertsAfter(p)} commands</span>
    </>
  );
}

/** The presets as one radio group. Analysts get the same cards without the radios. */
export function PresetCards({
  presets,
  currentPreset,
  selected,
  onSelect,
  canEdit,
}: {
  presets: S["PresetInfo"][];
  currentPreset: PresetName | null;
  selected: PresetName | null;
  onSelect: (name: PresetName) => void;
  canEdit: boolean;
}) {
  const group = useId();
  if (!canEdit) {
    return (
      <div>
        <h2 className="detection-h">Presets</h2>
        <p className="meta">Only admins can change detection settings.</p>
        <ul className="presets presets--readonly">
          {presets.map((p) => (
            <li key={p.name} className="preset">
              <CardBody p={p} current={p.name === currentPreset} />
            </li>
          ))}
        </ul>
      </div>
    );
  }
  return (
    <fieldset className="presets-set">
      <legend className="detection-h">Presets</legend>
      <div className="presets">
        {presets.map((p) => (
          <label key={p.name} className="preset preset--pick">
            <input
              type="radio"
              name={group}
              value={p.name}
              checked={selected === p.name}
              onChange={() => {
                onSelect(p.name);
              }}
            />
            <CardBody p={p} current={p.name === currentPreset} />
          </label>
        ))}
      </div>
    </fieldset>
  );
}
