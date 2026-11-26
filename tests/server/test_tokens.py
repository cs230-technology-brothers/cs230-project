"""Token formats, parsing and hashing (ADR 0005)."""

import hashlib

import pytest

from rogue_server.tokens import DUMMY_DIGEST, bearer, digests_equal, new_token, parse_token


@pytest.mark.parametrize("kind", ["rge", "rgh"])
def test_a_new_token_parses_back_to_its_id_and_digest(kind: str) -> None:
    token, token_id, digest = new_token(kind)  # ty: ignore[invalid-argument-type]
    parsed = parse_token(token)
    assert parsed is not None
    assert (parsed.kind, parsed.id, parsed.digest) == (kind, token_id, digest)
    assert digest == hashlib.sha256(token.partition(".")[2].encode()).digest()


def test_tokens_are_unique() -> None:
    assert new_token("rgh")[0] != new_token("rgh")[0]


@pytest.mark.parametrize(
    "value",
    [
        "",
        "rgh_",
        "rgx_aaaaaaaaaaaa." + "a" * 43,
        "rgh_short." + "a" * 43,
        "rgh_aaaaaaaaaaaa." + "a" * 42,
        "rgh_aaaaaaaaaaaa." + "a" * 44,
        "rgh_aaaaaaaaaaaa." + "a" * 42 + "!",
        " rgh_aaaaaaaaaaaa." + "a" * 43,
        "rgh_aaaaaaaaaaaa." + "a" * 43 + "\n",
    ],
)
def test_malformed_tokens_do_not_parse(value: str) -> None:
    assert parse_token(value) is None


def test_bearer_takes_only_the_bearer_scheme() -> None:
    assert bearer("Bearer abc") == "abc"
    assert bearer("bearer  abc ") == "abc"
    assert bearer("Basic abc") is None
    assert bearer("Bearer ") is None
    assert bearer(None) is None


def test_digests_compare_equal_only_when_known_and_equal() -> None:
    digest = hashlib.sha256(b"x").digest()
    assert digests_equal(digest, digest)
    assert not digests_equal(digest, hashlib.sha256(b"y").digest())
    assert not digests_equal(None, DUMMY_DIGEST)
