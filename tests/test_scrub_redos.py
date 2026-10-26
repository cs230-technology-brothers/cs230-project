"""Every scrubber pattern runs in linear time on 64 KiB adversarial input: the sensor agent scrubs whatever an
unprivileged process puts on its command line, so a slow pattern would let it stall capture (review p5 #1)."""

import time

import pytest

from rogue_data.scrub import PATTERNS, scrub

SIZE = 64 * 1024
# Repeated fragments that start a match at many positions or make one backtrack far.
FRAGMENTS = [
    "a-", "a", " ", "1", "=", "$", ".a", "a@", "@a.", "a@a.", "a.test@", "x.test",
    "token-", "token=", "token=a", "token=-", "token: ", "token_path-", "api-key-", 'Token"="', "token=$", "token=a$1",
    "é-token-", "eyJ-", "eyJa.", "eyJaaaaaaaaaaa.", "eyJaaaaaaaaaaa.eyJ", "eyJaaaaaaaaaaa.eyJaaaaaaaaaaa.-",
    "sk-", "sk-a", "sk_live_", "xoxa-", "ghp_", "hf_", "hvs.", "AKIA", "github_pat_-",
    "-----BEGIN ", "-----BEGIN A", "-----BEGIN PRIVATE KEY-----\n",
    "://", "://a:", "://:", " -u a:", " -u ", "--password=", "sshpass -p ", "Bearer ", "Bearer  ",
    "/home/", "/home/a", "C:\\Users\\a",
]  # fmt: skip
TAILS = ["", "!", "@openssh.com", "_path"]


def adversarial() -> list[str]:
    return [(fragment * (SIZE // len(fragment) + 1))[:SIZE] + tail for fragment in FRAGMENTS for tail in TAILS]


@pytest.mark.parametrize("kind", list(PATTERNS))
def test_pattern_is_linear_on_64k(kind: str) -> None:
    pattern = PATTERNS[kind]
    worst = 0.0
    for text in adversarial():
        start = time.perf_counter()
        pattern.subn("", text)
        worst = max(worst, time.perf_counter() - start)
    assert worst < 0.1  # the quadratic patterns took seconds on 4 KiB


def test_scrub_of_64k_stays_fast() -> None:
    worst = 0.0
    for text in adversarial():
        start = time.perf_counter()
        scrub(text)
        worst = max(worst, time.perf_counter() - start)
    assert worst < 0.5


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("export X-TOKEN=" + "a1" * 8, "export X-TOKEN=<REDACTED:credential_assignment>"),
        ("--my-api-key=" + "a1" * 8, "--my-api-key=<REDACTED:credential_assignment>"),
        ("token_path-token=" + "a1" * 8, "token_path-token=<REDACTED:credential_assignment>"),
        ("token-token_path=" + "a1" * 8, "token-token_path=" + "a1" * 8),
        ("étoken=" + "a1" * 8, "étoken=" + "a1" * 8),  # no word boundary in front of the name
        ("é-token=" + "a1" * 8, "é-token=<REDACTED:credential_assignment>"),
        ("TOKEN=" + "x" * 250 + "1", "TOKEN=<REDACTED:credential_assignment>"),
        ("TOKEN=" + "x" * 300 + "1", "TOKEN=" + "x" * 300 + "1"),  # the digit must come within 256 characters
        ("x-eyJ" + "a" * 10 + ".eyJ" + "b" * 10 + "." + "c" * 10, "x-<REDACTED:jwt>"),
        ("eyJ-eyJ" + "a" * 10 + ".eyJ" + "b" * 10 + "." + "c" * 10, "<REDACTED:jwt>"),
        (
            "éeyJ" + "a" * 10 + ".eyJ" + "b" * 10 + "." + "c" * 10,
            "éeyJ" + "a" * 10 + ".eyJ" + "b" * 10 + "." + "c" * 10,
        ),
    ],
)
def test_restructured_patterns_keep_their_matches(text: str, expected: str) -> None:
    assert scrub(text)[0] == expected
