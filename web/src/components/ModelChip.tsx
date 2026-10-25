import { Link } from "react-router";
import { useModel } from "../api/queries";

/** Header chip: the pinned release every score on screen comes from. Never truncates the tag. */
export function ModelChip() {
  const { data } = useModel();
  if (!data) return null;
  const release = data.release;
  const cal = release?.calibration;
  const noWorker = data.worker.status === "none";
  return (
    <Link
      className="model-chip"
      to="/model"
      title="Every score on these pages comes from this pinned release"
    >
      <span className="model-chip__k">Model</span>
      {release ? <code className="model-chip__tag">{release.tag}</code> : <span>none active</span>}
      {cal?.provisional && <span className="model-chip__thr">provisional</span>}
      {noWorker && <span className="model-chip__thr">no scoring worker</span>}
    </Link>
  );
}
