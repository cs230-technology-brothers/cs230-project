import { useState } from "react";
import { useSearchParams } from "react-router";
import { useGroups, useModel, usePolicy } from "../../api/queries";
import { useSession } from "../../auth/session";
import { ErrorNotice } from "../../components/bits";
import { count } from "../../lib/format";
import { usePageTitle } from "../../lib/title";
import { AdvancedForm } from "./detection/AdvancedForm";
import { useDetectionForm } from "./detection/form";
import { PolicyHistory } from "./detection/PolicyHistory";
import { PreviewPanel } from "./detection/PreviewPanel";
import { ActiveSummary, PresetCards } from "./detection/PresetCards";
import { SavePanel } from "./detection/SavePanel";
import { InheritedPanel, RemoveOverride, ScopeSelect } from "./detection/Scope";

/** One scope's settings. Mounted per scope (keyed), so a half-edited draft never carries over to another scope. */
function Scoped({ groupId, canEdit }: { groupId: string | null; canEdit: boolean }) {
  const policy = usePolicy(groupId);
  const model = useModel();
  const groups = useGroups();
  const overview = policy.data;
  const form = useDetectionForm(overview, groupId);
  const [creating, setCreating] = useState(false);
  const [said, setSaid] = useState("");

  const group = overview?.group ?? null;
  const inherited = groupId !== null && (overview?.inherited ?? false);
  const own = groupId !== null && overview !== undefined && !inherited;
  // An inheriting group shows the form only while an override is being created.
  const editing = canEdit && (groupId === null || own || creating);
  const overrides = groups.data?.items.filter((g) => g.override) ?? [];

  return (
    <>
      {policy.isError && (
        <ErrorNotice
          what="the detection settings"
          error={policy.error}
          retry={() => void policy.refetch()}
        />
      )}
      <div role="status">{said && <p className="notice">{said}</p>}</div>
      {overview && (
        <div className="detection">
          {inherited && group ? (
            <InheritedPanel
              group={group}
              active={overview.active}
              canEdit={canEdit}
              creating={creating}
              onCreate={() => {
                setSaid("");
                setCreating(true);
                form.pick(overview.active.preset ?? "balanced");
              }}
              onCancel={() => {
                setCreating(false);
                form.clear();
              }}
            />
          ) : (
            <>
              <ActiveSummary
                active={overview.active}
                calibration={model.data?.release?.calibration}
              />
              {own && group && canEdit && (
                <RemoveOverride
                  group={group}
                  onDone={(text) => {
                    setCreating(false);
                    form.clear();
                    setSaid(text);
                  }}
                />
              )}
              {groupId === null && overrides.length > 0 && (
                <p className="meta">
                  {count(overrides.length, "group")} ({overrides.map((g) => g.name).join(", ")}){" "}
                  {overrides.length === 1
                    ? "has its own setting and isn't"
                    : "have their own settings and aren't"}{" "}
                  affected.
                </p>
              )}
            </>
          )}
          {(!inherited || creating) && (
            <PresetCards
              presets={overview.presets}
              currentPreset={overview.active.kind === "preset" ? overview.active.preset : null}
              selected={form.selected}
              onSelect={form.pick}
              canEdit={canEdit}
            />
          )}
          {editing && (
            <PreviewPanel
              form={form}
              scopeNote={
                group
                  ? `Only sessions on hosts in ${group.name} are compared.`
                  : overrides.length > 0
                    ? "Hosts in groups with their own setting are left out of the comparison."
                    : undefined
              }
            />
          )}
          {editing && (
            <AdvancedForm form={form} intro={overview.advanced_one_liner} onCheck={form.run} />
          )}
          {editing && <SavePanel form={form} active={overview.active} />}
          <PolicyHistory canEdit={canEdit} groupId={groupId} groupName={group?.name ?? null} />
          <p className="meta">{overview.footnote}</p>
        </div>
      )}
    </>
  );
}

export function DetectionPage() {
  usePageTitle("Detection settings");
  const { session } = useSession();
  const canEdit = session?.user.role === "admin";
  const groups = useGroups();
  const [params, setParams] = useSearchParams();
  const items = groups.data?.items ?? [];
  const wanted = params.get("group");
  // A link to a group that no longer exists falls back to the global scope once the list is known.
  const scope = wanted && !(groups.data && !items.some((g) => g.id === wanted)) ? wanted : null;

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Detection</h1>
      </div>
      {(items.length > 0 || scope !== null) && (
        <ScopeSelect
          groups={items}
          value={scope}
          onChange={(id) => {
            setParams(id ? { group: id } : {}, { replace: true });
          }}
        />
      )}
      <Scoped key={scope ?? "global"} groupId={scope} canEdit={canEdit} />
    </section>
  );
}
