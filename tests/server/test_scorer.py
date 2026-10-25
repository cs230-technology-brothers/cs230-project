"""The fake scorer must never be mistaken for a pinned release."""

from rogue_authorship.release import DEFAULT_RELEASE
from rogue_server.settings import Settings
from rogue_server.worker.scorer import FAKE_TAG, FakeScorer, build_scorer


def test_the_fake_scorer_records_its_own_tag_even_when_a_release_is_pinned() -> None:
    settings = Settings.model_construct(rogue_scorer="fake", rogue_model_release=DEFAULT_RELEASE)
    scorer = build_scorer(settings)
    assert isinstance(scorer, FakeScorer)
    assert scorer.tag == FAKE_TAG != DEFAULT_RELEASE
