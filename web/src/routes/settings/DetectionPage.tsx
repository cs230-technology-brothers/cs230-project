import { useModel, usePolicy } from "../../api/queries";
import { useSession } from "../../auth/session";
import { ErrorNotice } from "../../components/bits";
import { usePageTitle } from "../../lib/title";
import { AdvancedForm } from "./detection/AdvancedForm";
import { useDetectionForm } from "./detection/form";
import { PolicyHistory } from "./detection/PolicyHistory";
import { PreviewPanel } from "./detection/PreviewPanel";
import { ActiveSummary, PresetCards } from "./detection/PresetCards";
import { SavePanel } from "./detection/SavePanel";

export function DetectionPage() {
  usePageTitle("Detection settings");
  const policy = usePolicy();
  const model = useModel();
  const { session } = useSession();
  const canEdit = session?.user.role === "admin";
  const overview = policy.data;
  const form = useDetectionForm(overview);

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
            currentPreset={overview.active.kind === "preset" ? overview.active.preset : null}
            selected={form.selected}
            onSelect={form.pick}
            canEdit={canEdit}
          />
          {canEdit && <PreviewPanel form={form} />}
          {canEdit && (
            <AdvancedForm form={form} intro={overview.advanced_one_liner} onCheck={form.run} />
          )}
          {canEdit && <SavePanel form={form} active={overview.active} />}
          <PolicyHistory canEdit={canEdit} />
          <p className="meta">{overview.footnote}</p>
        </div>
      )}
    </section>
  );
}
