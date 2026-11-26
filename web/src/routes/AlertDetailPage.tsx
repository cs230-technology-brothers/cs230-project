import { useParams } from "react-router";
import { useAlert, useSessionDetail } from "../api/queries";
import { ErrorNotice } from "../components/bits";
import { usePageTitle } from "../lib/title";
import { DetailLayout } from "./session/DetailLayout";

export function AlertDetailPage() {
  const id = useParams().id ?? "";
  const q = useAlert(id);
  const a = q.data;
  const sq = useSessionDetail(a?.session.id ?? 0);
  usePageTitle(a ? `Alert on ${a.session.host.name}` : "Alert");

  return (
    <section aria-labelledby="page-h">
      {a ? (
        <DetailLayout
          a={a}
          s={sq.data}
          sessionError={
            sq.isError ? { error: sq.error, retry: () => void sq.refetch() } : undefined
          }
        />
      ) : (
        <>
          <div className="section-head">
            <h1 id="page-h">Alert</h1>
            <p className="meta">{q.isPending ? "Loading…" : null}</p>
          </div>
          {q.isError && (
            <ErrorNotice what="the alert" error={q.error} retry={() => void q.refetch()} />
          )}
        </>
      )}
    </section>
  );
}
