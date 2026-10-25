import type { S } from "../api/queries";
import { stat } from "../lib/format";
import { Shape } from "./bits";

const TRIGGER_LABEL = {
  rolling: "Rolling mean",
  cusum: "CUSUM",
  scrub_evasion: "Scrub evasion",
} as const;

export function triggerLabel(t: keyof typeof TRIGGER_LABEL): string {
  return TRIGGER_LABEL[t];
}

/** A session statistic next to the level it is judged against: "▲ peak 3.41 ≥ −0.89". */
function StatVsLevel({ name, value, level }: { name: string; value: number; level: number }) {
  const over = value >= level;
  return (
    <span className={`score score--${over ? "ai" : "human"}`}>
      <Shape cls={over ? "ai" : "human"} />
      <span className="score__num">
        {name} {stat(value)}
      </span>
      <span className="score__thr">
        {over ? "≥" : "<"} {stat(level)}
      </span>
    </span>
  );
}

/**
 * The session-level evidence for a list row: the peak of the triggering statistic against its calibrated level. A
 * scrub-evasion alert is not model evidence and says so.
 */
export function SessionEvidence({
  score,
  trigger,
  quarantined,
}: {
  score: S["SessionScore"] | null;
  trigger?: S["AlertItem"]["trigger"];
  quarantined: number;
}) {
  if (trigger === "scrub_evasion") {
    return <span>{quarantined} quarantined (not model evidence)</span>;
  }
  if (!score || score.n_kept === 0) return <span className="none">Not scored yet</span>;
  const useCusum =
    trigger === "cusum" ||
    (trigger === undefined &&
      score.cusum_max !== null &&
      score.cusum_threshold !== null &&
      score.cusum_max >= score.cusum_threshold &&
      (score.rolling_max === null ||
        score.rolling_threshold === null ||
        score.rolling_max < score.rolling_threshold));
  if (useCusum && score.cusum_max !== null && score.cusum_threshold !== null) {
    return <StatVsLevel name="S peak" value={score.cusum_max} level={score.cusum_threshold} />;
  }
  if (score.rolling_max !== null && score.rolling_threshold !== null) {
    return <StatVsLevel name="R peak" value={score.rolling_max} level={score.rolling_threshold} />;
  }
  return <span className="none">R peak {stat(score.rolling_max)} · uncalibrated</span>;
}
