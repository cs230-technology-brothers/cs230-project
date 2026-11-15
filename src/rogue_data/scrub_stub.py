"""The dev stand-in for `rogue_data.scrub`, used only when a caller allows it (`scrub_load.load(allow_stub=True)`).

The server re-scrub adapter and the sensor side (replay client, agent) both import it, so their patterns and
version string cannot drift. No dependencies beyond the standard library.
"""

import re
from collections import Counter

STUB_VERSION = "dev-stub-2"

# Kind names are the real scrubber's (the server validates redactions against the loaded scrubber's kinds, so a
# sensor on the stub must not invent names). ROGUE's own tokens (rge_/rgh_) have no kind of their own there:
# `api_key`. Keywords are bounded by "not preceded by a letter or digit" instead of \b, so `_` before them
# (GH_TOKEN) still matches.
_NOT_ALNUM = r"(?<![A-Za-z0-9])"
# A keyword anywhere in the variable name (MYTOKEN=, DBPASSWORD=): the name is matched whole from its start, atomically,
# so there is no backtracking over it and a long run of keywords stays linear.
_SECRET_WORD = r"(?:passw(?:or)?d|passwd|secret|token|api_?key)"
# `mysql -u root -pSECRET`: -p<secret> with no space, after mysql/mysqldump/mariadb and at most 40 arguments.
_MYSQL_P = r"\b(?:mysqldump|mysql|mariadb)(?:\s+(?!-p)[^\s|;&]+){0,40}?\s+-p['\"]?"
STUB_PATTERNS: dict[str, re.Pattern[str]] = {
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----\n.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github_token": re.compile(_NOT_ALNUM + r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    "api_key": re.compile(_NOT_ALNUM + r"rg[eh]_[A-Za-z0-9]{6,}\.[A-Za-z0-9_-]{16,}"),
    "bearer_token": re.compile(r"(\bBearer\s+)(?!<)[A-Za-z0-9._~+/=-]{16,}", re.I),
    "password_flag": re.compile(r"((?:sshpass\s+-p|--password)[ =]['\"]?|" + _MYSQL_P + r")(?!<)[^\s'\"]+"),
    "credential_assignment": re.compile(
        r"(?<!\w)((?=\w*?" + _SECRET_WORD + r")(?>\w+)[\"']?\s*[:=]\s*[\"']?)(?!<)[^\s'\"]{4,}", re.I
    ),
}


def stub_scrub(text: str) -> tuple[str, Counter[str]]:
    found: Counter[str] = Counter()
    for kind, pattern in STUB_PATTERNS.items():
        replacement = rf"\1<REDACTED:{kind}>" if pattern.groups else f"<REDACTED:{kind}>"
        text, count = pattern.subn(replacement, text)
        if count:
            found[kind] += count
    return text, found
