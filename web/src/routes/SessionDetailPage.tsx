import { Link, useParams } from "react-router";
import { useSessionDetail } from "../api/queries";
import { ErrorNotice } from "../components/bits";
import { utc } from "../lib/format";
import { usePageTitle } from "../lib/title";
import { HeuristicBlock, ScoredFacts, SessionFacts, SessionScoreBlock } from "./session/panels";
import { Timeline } from "./session/Timeline";

export function SessionDetailPage() {
  const id = Number(useParams().id);
  const valid = Number.isSafeInteger(id) && id > 0;
  const q = useSessionDetail(id);
  const s = q.data;
  usePageTitle(s ? `Session on ${s.host.name}` : "Session");

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">{s ? `Session on ${s.host.name}` : "Session"}</h1>
        <p className="meta">
          {valid && q.isPending ? "Loading…" : s ? `Started ${utc(s.started_at)}` : null}
        </p>
        {s?.alert && (
          <Link className="btn head-action" to={`/alerts/${s.alert.id}`}>
            Open the alert
          </Link>
        )}
      </div>
      {!valid ? (
        <p className="empty">This is not a session address.</p>
      ) : q.isError ? (
        <ErrorNotice what="the session" error={q.error} retry={() => void q.refetch()} />
      ) : (
        s && (
          <div className="detail-grid">
            <div className="detail-side">
              <SessionFacts s={s} />
              <SessionScoreBlock score={s.score} release={s.release} />
              <ScoredFacts c={s.counts} />
              <HeuristicBlock h={s.heuristic} />
            </div>
            <Timeline
              sessionId={s.id}
              release={s.release}
              nScoredKinds={s.counts.typed_line + s.counts.shell_c}
              nAll={s.n_events}
            />
          </div>
        )
      )}
    </section>
  );
}
