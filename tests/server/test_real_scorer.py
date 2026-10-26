"""The real scorer's text path (unwrap, split, clean) and the alert evidence, with a stub predictor: no torch."""

import numpy as np
import pytest

from rogue_authorship.release import DEFAULT_RELEASE, pinned
from rogue_server import unwrap
from rogue_server.aggregate import Params, session_stat
from rogue_server.calibration import load_calibration
from rogue_server.worker.alerts import evidence, max_severity
from rogue_server.worker.scorer import Prepared, RealScorer, ReleaseRecord

CWD = "< /dev/null && pwd -P >| /tmp/claude-1a2b-cwd"
CONFIG = {"masks": [[r"password=\S+", None], [r"/tmp/\w+", "<TMP>"]], "MAX_CMD_CHARS": 200}


class StubPredictor:
    config = CONFIG

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def logodds(self, unit: str, texts: list[str], batch_size: int = 256) -> np.ndarray:
        assert unit == "commands"
        self.calls.append(list(texts))
        return np.array([float(len(t)) for t in texts])


def make(predictor: StubPredictor | None = None, calibration: dict | None = None) -> RealScorer:
    pin = pinned(DEFAULT_RELEASE)
    return RealScorer(
        tag=DEFAULT_RELEASE,
        runtime="cpu-fp32",
        predictor=predictor or StubPredictor(),
        table=unwrap.load_table(DEFAULT_RELEASE),
        calibration=calibration,
        record=ReleaseRecord(pin["sha256"], pin["scrubber_version"] or "", {}),
        batch_size=8,
    )


def test_a_typed_line_is_split_and_cleaned_like_training() -> None:
    parts = make().prepare("typed_line", "ls -la /tmp/abc123\ncat file12.txt")
    assert parts == [Prepared(0, "scored", "ls -la <TMP>"), Prepared(1, "scored", "cat file0.txt")]


def test_a_masked_piece_gets_a_masked_row_and_its_neighbours_are_still_scored() -> None:
    parts = make().prepare("typed_line", "login password=hunter2\nls")
    assert parts == [Prepared(0, "masked", None, "mask"), Prepared(1, "scored", "ls")]


def test_an_empty_line_is_skipped() -> None:
    assert make().prepare("typed_line", "   \n") == [Prepared(0, "skipped", None, "empty")]


def test_a_shell_c_string_is_unwrapped_and_records_the_rule() -> None:
    parts = make().prepare("shell_c", f"eval 'git status' {CWD}")
    assert parts == [Prepared(0, "scored", "git status", None, "claude-code-eval-v1")]


def test_a_plain_shell_c_string_is_scored_as_is_without_a_rule() -> None:
    assert make().prepare("shell_c", "cd /srv && make") == [Prepared(0, "scored", "cd /srv && make")]


def test_a_matched_wrapper_that_does_not_decode_is_skipped_not_scored() -> None:
    parts = make().prepare("shell_c", f"eval 'ls {CWD}")
    assert [(p.status, p.reason, p.text) for p in parts] == [("skipped", "unwrap_failed", None)]


def test_a_drifted_wrapper_with_a_marker_is_skipped_not_scored_as_is() -> None:
    parts = make().prepare("shell_c", f"eval 'ls' {CWD}; echo done")
    assert [(p.status, p.reason, p.text, p.unwrap_rule) for p in parts] == [
        ("skipped", "unwrap_unmatched_marker", None, None)
    ]


def test_a_typed_line_is_never_unwrapped() -> None:
    (part,) = make().prepare("typed_line", f"eval 'git status' {CWD}")
    assert part.status == "scored" and part.unwrap_rule is None and "eval" in (part.text or "")


def test_logodds_batches_longest_last_and_returns_input_order() -> None:
    predictor = StubPredictor()
    texts = ["a" * 5, "b", "c" * 3]
    assert make(predictor).logodds(texts) == [5.0, 1.0, 3.0]
    assert predictor.calls == [["b", "c" * 3, "a" * 5]]


# --- evidence


def cal() -> dict:
    data = load_calibration(DEFAULT_RELEASE)
    assert data is not None
    return data


def evidence_of(logodds: list[float], quarantined: int = 0):
    params = Params.from_calibration(cal())
    return evidence(
        session_stat(logodds, params),
        params,
        logodds=logodds,
        seqs=list(range(len(logodds))),
        scrub_quarantined=quarantined,
        first_quarantined_seq=7 if quarantined else None,
        snapshot_base={},
    )


def test_no_alert_for_a_quiet_session() -> None:
    assert evidence_of([-8.0] * 12) is None


def test_a_strongly_ai_session_alerts_high_at_the_first_eligible_piece() -> None:
    found = evidence_of([10.0] * 6)
    assert found is not None
    assert (found.severity, found.trigger, found.trigger_seq) == ("high", "rolling", 4)
    assert found.snapshot["n_kept"] == 6 and found.snapshot["rolling_threshold"] == cal()["T_R"]


def test_scrub_evasion_alerts_at_least_medium_even_for_a_quiet_session() -> None:
    found = evidence_of([-8.0] * 6, quarantined=2)
    assert found is not None
    assert (found.severity, found.trigger, found.trigger_seq) == ("medium", "scrub_evasion", 7)


def test_scrub_evasion_never_lowers_a_high_model_alert() -> None:
    found = evidence_of([10.0] * 6, quarantined=1)
    assert found is not None and (found.severity, found.trigger) == ("high", "rolling")


def test_scrub_evasion_lifts_an_info_alert_to_medium() -> None:
    found = evidence_of([0.0] * 6, quarantined=1)
    assert found is not None and found.severity == "medium"


def test_max_severity_orders_levels() -> None:
    assert max_severity("low", "high") == "high" and max_severity("medium", "info") == "medium"


@pytest.mark.parametrize("n", [1, 4])
def test_fewer_than_n_min_pieces_never_alert(n: int) -> None:
    assert evidence_of([10.0] * n) is None
