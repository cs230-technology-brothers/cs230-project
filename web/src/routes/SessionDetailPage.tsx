import { Link, useParams } from "react-router";
import { useSessionDetail } from "../api/queries";
import { ErrorNotice } from "../components/bits";
import { usePageTitle } from "../lib/title";
import { DetailLayout } from "./session/DetailLayout";

export function SessionDetailPage() {
  const id = Number(useParams().id);
  const valid = Number.isSafeInteger(id) && id > 0;
  const q = useSessionDetail(id);
  const s = q.data;
  usePageTitle(s ? `Session on ${s.host.name}` : "Session");

  return (
    <section aria-labelledby="page-h">
      {s ? (
        <DetailLayout s={s} />
      ) : (
        <>
          <div className="section-head">
            <h1 id="page-h">Session</h1>
            <p className="meta">{valid && q.isPending ? "Loading…" : null}</p>
          </div>
          {!valid ? (
            <p className="empty">
              Session not found. <Link to="/sessions">Back to Activity</Link>
            </p>
          ) : (
            q.isError && (
              <ErrorNotice what="the session" error={q.error} retry={() => void q.refetch()} />
            )
          )}
        </>
      )}
    </section>
  );
}
