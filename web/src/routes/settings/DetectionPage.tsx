import { useState } from "react";
import { useModel, usePolicy, type PresetName } from "../../api/queries";
import { useSession } from "../../auth/session";
import { ErrorNotice } from "../../components/bits";
import { usePageTitle } from "../../lib/title";
import { ActiveSummary, PresetCards } from "./detection/PresetCards";

export function DetectionPage() {
  usePageTitle("Detection settings");
  const policy = usePolicy();
  const model = useModel();
  const { session } = useSession();
  const canEdit = session?.user.role === "admin";
  const [picked, setPicked] = useState<PresetName | null>(null);

  const overview = policy.data;
  const selected = picked ?? overview?.active.preset ?? null;

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Detection</h1>
      </div>
      {policy.isError && (
        <ErrorNotice
          what="the detection settings"
          error={policy.error}
          retry={() => void policy.refetch()}
        />
      )}
      {overview && (
        <div className="detection">
          <ActiveSummary active={overview.active} calibration={model.data?.release?.calibration} />
          <PresetCards
            presets={overview.presets}
            currentPreset={overview.active.preset}
            selected={selected}
            onSelect={setPicked}
            canEdit={canEdit}
          />
          <p className="meta">{overview.footnote}</p>
        </div>
      )}
    </section>
  );
}
