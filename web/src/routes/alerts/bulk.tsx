import { useState } from "react";
import {
  BulkFailedError,
  useBulkTriage,
  type BulkBody,
  type S,
  type Verdict,
} from "../../api/queries";
import { describeError } from "../../components/bits";
import { age, count, SEV_LABEL } from "../../lib/format";
import { verdictLabel } from "../session/panels";

/** The most alerts one bulk request takes (the server's limit). */
export const BULK_MAX = 100;

const STATUS_WORD: Record<S["AlertItem"]["status"], string> = {
  new: "New",
  triaged: "In review",
  closed: "Closed",
};

export type BulkReport =
  | { kind: "done"; text: string }
  | { kind: "failed"; title: string; lines: { id: string; text: string }[] }
  | { kind: "error"; text: string };

function failureLines(
  failures: S["BulkFailure"][],
  items: S["AlertItem"][],
  to: "In review" | "Closed",
): { id: string; text: string }[] {
  const byId = new Map(items.map((a) => [a.id, a]));
  return failures.map((f) => {
    const a = byId.get(f.id);
    const who = a
      ? `${a.session.host.name} (${SEV_LABEL[a.severity]}, opened ${age(a.opened_at)})`
      : "An alert that is no longer in the list";
    return {
      id: f.id,
      text:
        f.error === "not_found"
          ? `${who}: it no longer exists.`
          : `${who}: it can't move from ${a ? STATUS_WORD[a.status] : "its current status"} to ${to}.`,
    };
  });
}

type Action =
  | { kind: "review" }
  | { kind: "close"; verdict: Verdict }
  | { kind: "assign"; userId: string | null };

/** Runs one bulk request over `selected`; the report says what happened, in plain words. */
export function useBulkActions(selected: S["AlertItem"][], onDone: () => void) {
  const m = useBulkTriage();
  const [report, setReport] = useState<BulkReport | null>(null);

  const run = (action: Action) => {
    const ids = selected.map((a) => a.id);
    const n = count(ids.length, "alert");
    const body: BulkBody =
      action.kind === "review"
        ? { action: "start_review", ids }
        : action.kind === "close"
          ? { action: "close", ids, verdict: action.verdict }
          : { action: "assign", ids, user_id: action.userId };
    const to = action.kind === "close" ? "Closed" : "In review";
    setReport(null);
    m.mutate(body, {
      onSuccess: (r) => {
        onDone();
        const who = r.results[0]?.assignee?.email;
        setReport({
          kind: "done",
          text:
            action.kind === "review"
              ? `${n} moved to In review.`
              : action.kind === "close"
                ? `${n} closed as ${verdictLabel(action.verdict)}.`
                : who
                  ? `${n} assigned to ${who}.`
                  : `${n} now unassigned.`,
        });
      },
      onError: (e) => {
        if (e instanceof BulkFailedError) {
          setReport({
            kind: "failed",
            title: `Nothing was changed. ${count(e.failures.length, "alert")} can't take this action:`,
            lines: failureLines(e.failures, selected, to),
          });
        } else {
          setReport({
            kind: "error",
            text: `Couldn't update the alerts: ${describeError(e)}. Nothing was changed.`,
          });
        }
      },
    });
  };

  return { run, busy: m.isPending, report, dismiss: () => void setReport(null) };
}

/** Result of the last bulk request, shown above the queue. A failure lists each alert and why it could not move. */
export function BulkReportView({
  report,
  onDismiss,
}: {
  report: BulkReport | null;
  onDismiss: () => void;
}) {
  return (
    <div className="bulk-report">
      {report?.kind === "done" && (
        <p className="meta" role="status">
          {report.text}
        </p>
      )}
      {report && report.kind !== "done" && (
        <div className="notice" role="alert">
          {report.kind === "error" ? (
            <p>{report.text}</p>
          ) : (
            <>
              <p>{report.title}</p>
              <ul>
                {report.lines.map((l) => (
                  <li key={l.id}>{l.text}</li>
                ))}
              </ul>
              <p>Deselect them, or reload the list, then try again.</p>
            </>
          )}
          <button type="button" className="btn btn--sm" onClick={onDismiss}>
            Dismiss
          </button>
        </div>
      )}
    </div>
  );
}
