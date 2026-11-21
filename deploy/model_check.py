"""One-shot check that the server image can serve the pinned release: `python deploy/model_check.py`.

Run it inside the image with a writable `/app/runs` (CI mounts a scratch dir and passes GH_TOKEN so the release
can be fetched). It runs what the `models` service and the worker run: `prepare` the serving dir, build the real
scorer (release verified, tables, calibration, `Predictor(serving=True)`) on the CPU, then score two fixed inputs.
It prints no command text or token; exit 0 means the image has every package the serving path needs.
"""

import sys
from types import SimpleNamespace
from typing import Any, cast

from rogue_server.models import prepare
from rogue_server.worker.scorer import load_real_scorer


def main() -> int:
    from rogue_authorship import release

    tag = release.DEFAULT_RELEASE
    prepare(tag)
    scorer = load_real_scorer(
        cast(Any, SimpleNamespace(rogue_model_release=tag, rogue_device="cpu", rogue_score_batch=8))
    )
    pieces = [
        p for kind, text in (("typed", "ls -la /var/log"), ("typed", "git status")) for p in scorer.prepare(kind, text)
    ]
    kept = [p.text for p in pieces if p.status == "scored" and p.text is not None]
    if len(kept) != 2:
        print(f"model check failed: {len(kept)} of 2 pieces were scored", file=sys.stderr)
        return 1
    scores = scorer.logodds(kept)
    if len(scores) != 2 or any(s != s for s in scores):  # NaN
        print("model check failed: bad scores", file=sys.stderr)
        return 1
    print(f"model check ok: release {tag}, runtime {scorer.runtime}, 2 pieces scored")
    return 0


if __name__ == "__main__":
    sys.exit(main())
