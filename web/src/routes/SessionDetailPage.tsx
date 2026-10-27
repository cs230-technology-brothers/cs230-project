import { Link, useParams } from "react-router";
import { useSessionDetail } from "../api/queries";
import { ErrorNotice, Severity, Status, UserLabel } from "../components/bits";
import { ModelFooter, VerdictSentence, useActivityLine } from "../components/Evidence";
import { shortUtc } from "../lib/format";
import { sessionLikelihood } from "../lib/likelihood";
import { usePageTitle } from "../lib/title";
import { ContextBlock, SessionFacts, TechnicalDetails, analysedText } from "./session/panels";
import { Timeline } from "./session/Timeline";

export function SessionDetailPage() {
  const id = Number(useParams().id);
  const valid = Number.isSafeInteger(id) && id > 0;
  const q = useSessionDetail(id);
  const s = q.data;
  const activity = useActivityLine(s?.id, s?.release);
  usePageTitle(s ? `Session on ${s.host.name}` : "Session");
  const lk = s
    ? sessionLikelihood(s.score, {
        aRef: s.release?.calibration?.a_ref,
        nMin: s.release?.calibration?.n_min,
        ended: s.ended_at !== null,
        nEvents: s.counts.typed_line + s.counts.shell_c,
      })
    : null;

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">{s ? `Session on ${s.host.name}` : "Session"}</h1>
        <p className="meta head-facts">
          {valid && q.isPending ? (
            "Loading…"
          ) : s ? (
            <>
              <UserLabel u={s.user} /> · started {shortUtc(s.started_at)} UTC ·{" "}
              {analysedText(s.counts)}
            </>
          ) : null}
        </p>
        {s?.alert && (
          <Link className="btn head-action" to={`/alerts/${s.alert.id}`}>
            View alert{" "}
            <span className="cell-pair">
              <Severity value={s.alert.severity} /> <Status value={s.alert.status} />
            </span>
          </Link>
        )}
      </div>
      {!valid ? (
        <p className="empty">
          Session not found. <Link to="/sessions">Back to Sessions</Link>
        </p>
      ) : q.isError ? (
        <ErrorNotice what="the session" error={q.error} retry={() => void q.refetch()} />
      ) : (
        s &&
        lk && (
          <>
            <div className="summary-card">
              <VerdictSentence lk={lk} activity={activity} />
              <ModelFooter verb="Judged" tag={s.release?.tag} cal={s.release?.calibration} />
            </div>
            <div className="detail-grid">
              <div className="detail-side">
                <SessionFacts s={s} />
                <ContextBlock h={s.heuristic} />
                <TechnicalDetails s={s} score={s.score} release={s.release} />
              </div>
              <Timeline
                sessionId={s.id}
                release={s.release}
                nScoredKinds={s.counts.typed_line + s.counts.shell_c}
                nAll={s.n_events}
              />
            </div>
          </>
        )
      )}
    </section>
  );
}
