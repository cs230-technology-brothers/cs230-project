"""Replace secret-looking strings and personal identifiers in shell commands with typed `<REDACTED:kind>` placeholders.

Nothing in `rogue_data` calls this module: the tables the data pipeline builds are not redacted (see README.md).
It is here to be shared by the code that reads them, so that training text and captured commands are scrubbed alike.
"""

import re
from collections import Counter

# Agent sandboxes are seeded with fake credentials, and a few sources carry real leftovers.
# We cannot tell them apart, so every match is replaced with a placeholder that keeps the command's shape.
# When a pattern has a group, the group is kept in front of the placeholder. Most placeholders never match again,
# but scrubbing is not fully idempotent yet: `basic_auth` can match across a placeholder left after `-u`/`--user`.
# A pattern that runs before it leaves one within a single pass (`curl -u AKIA...:x` gives
# `-u <REDACTED:<REDACTED:basic_auth>`); one that runs after it, such as `email`, leaves one for a second pass.
#
# Known limits. The released models pin these rules, so each fix waits for a new SCRUBBER_VERSION and a retrain.
# Until then, do not treat the output as free of secrets.
# - Missed shapes: values under 12 characters or without a digit (`export PGPASSWORD=hunter2`,
#   `DB_PASSWORD=CorrectHorseBatteryStaple`), `mysql -pSECRET`, `docker login -p SECRET`, `sshpass -pSECRET`,
#   `--token VALUE`, `Authorization: Basic ...` and a URI password that holds `/`.
# - `private_key` needs a line feed straight after the header: a key written with `\n` as two characters
#   (`echo -e`), with CRLF line endings, on one line, or as a `PGP PRIVATE KEY BLOCK` stays in the text.
# - A value is redacted up to the first character its class excludes, so the tail of a secret with a space, `$`
#   or `@` in it stays (`'abcd1234efgh$5678ijkl'` keeps `$5678ijkl`, `postgres://u:p@ss@host` keeps `@ss`).
# - Ordinary text is rewritten: `basic_auth` takes any `-u X:Y` (`docker run -u 1000:1000`,
#   `git push -u git@github.com:org/repo.git`, `date -u +%H:%M`), `email` takes `getty@tty1.service`, and
#   `password_flag` takes the next argument after a bare `--password`.
# - `\d`, `\w`, `\s` and `\b` follow the interpreter's Unicode tables, so non-ASCII input can scrub differently
#   on another Python version under the same SCRUBBER_VERSION. The version holds for Python 3.13.
# The whole name run, matched once from its start (or from its first `-` after a non-ASCII word character, where `\b`
# first holds): the atomic group commits to the last keyword in it, since an earlier one cannot pass the lookahead
# when the last one fails, so no keyword or start position is tried twice.
_CREDENTIAL_NAME = (
    r"(?<![A-Za-z0-9_-])(?:(?<!\w)|[A-Za-z0-9_]*(?=-))(?>[A-Za-z0-9_-]*(?:api[_-]?key|token|secret|passw(?:or)?d))"
    r"(?![A-Za-z0-9_-]*(?:_path|_file|_dir)\b)[A-Za-z0-9_-]*+"
)
# A credential value: at least 12 characters, no whitespace, quotes, brackets or shell expansion, with a digit
# in the first 256 characters, so variables, code and paths are left alone (the bound keeps the digit search linear)
_CREDENTIAL_VALUE = r"(?![$./<(\[{])(?=[^\s'\"()\[\]{}<>\d]{0,255}+\d)[^\s'\"()\[\]{}<>$]{12,}"
# Account names that name a role or a default user rather than a person
_GENERIC_USER = (
    r"(?:user|user1|username|you|me|runner|ubuntu|root|nonroot|admin|app|deploy|node|vscode|ec2-user|jovyan"
    r"|codespace|agent|dev|test|testuser|guest|docker|git|gituser|pi|default|sandbox|workspace|postgres|www"
    r"|www-data|www-user|user-access|intern|daytona|noreply|no-reply)"
)
# Domains reserved for examples and sandboxes, plus openssh.com, which names key algorithms
_PLACEHOLDER_DOMAIN = (
    r"(?i:example\.(?:com|org|net)|test\.com|openssh\.com|(?:email|domain|sampledomain|somedomain|yourdomain)\.com"
    r"|[A-Za-z0-9.-]*\.(?:test|local|internal|localhost|invalid|example))"
)

# For model releases to record and check when they are loaded. It stays the same while the rules and `scrub()` do,
# so edits to comments don't unpin the releases; tests/test_scrub.py fails when the rules change without a new version.
SCRUBBER_VERSION = "scrub-1d306be4c3ac"

PATTERNS = {
    # first, because the placeholders the other patterns leave behind contain a colon; the user part may be empty
    "uri_password": re.compile(r"(?<=://)([^\s/:@'\"<]*:)(?!<REDACTED)([^\s/@'\"<]+)(?=@)"),
    # the body has to start on the next line, so a command that only mentions the header is left alone (see the
    # known limits above)
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----\n.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{32,}|github_pat_[A-Za-z0-9_]{60,})\b"),
    "huggingface_token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    # sk-... keys, but not OpenSSH's sk-ssh-ed25519-cert-v01@openssh.com algorithm names
    "api_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b(?!@openssh\.com)"),
    "stripe_key": re.compile(r"\b[sp]k_(?:live|test)_[A-Za-z0-9]{10,}\b"),
    "slack_token": re.compile(r"\bxox[abeprs]-[A-Za-z0-9-]{10,}\b"),
    "vault_token": re.compile(r"\bhvs\.[A-Za-z0-9]{20,}\b"),
    # tried once per run, from the first eyJ at a word boundary: a later one in the same run cannot match if it fails
    "jwt": re.compile(
        r"(?<![A-Za-z0-9_-])(?>((?:[A-Za-z0-9_-]*?-)??)\beyJ)[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
    ),
    "bearer_token": re.compile(r"(\bBearer\s+)(?!<)[A-Za-z0-9._~+/=-]{16,}", re.I),
    # curl -u user:pass, sshpass -p pass, --password pass
    "basic_auth": re.compile(r"((?:^|\s)(?:-u|--user)[ =]['\"]?[^\s:'\"]+:)(?!<REDACTED)[^\s'\"]+"),
    "password_flag": re.compile(r"((?:sshpass\s+-p|--password)[ =]['\"]?)(?!<REDACTED)[^\s'\"]{4,}"),
    # NAME=value, NAME: value or "NAME": "value" where the name says credential and the value looks like one
    "credential_assignment": re.compile(rf"({_CREDENTIAL_NAME}[\"']?\s*[:=]\s*[\"']?){_CREDENTIAL_VALUE}", re.I),
    "home_user": re.compile(
        rf"((?:/home/|/Users/|[A-Z]:\\Users\\)(?!{_GENERIC_USER}(?![A-Za-z0-9._-])))(?![$<{{])[A-Za-z0-9._-]+"
    ),
    "email": re.compile(
        rf"(?<![A-Za-z0-9._%+:-])(?!{_GENERIC_USER}@)[A-Za-z0-9][A-Za-z0-9._%+-]*@(?!{_PLACEHOLDER_DOMAIN}\b)"
        r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
    ),
}


def scrub(text: str) -> tuple[str, Counter[str]]:
    """Return the text with every match replaced by <REDACTED:kind>, and how many of each kind were found."""
    found: Counter[str] = Counter()
    for kind, pattern in PATTERNS.items():
        replacement = rf"\1<REDACTED:{kind}>" if pattern.groups else f"<REDACTED:{kind}>"
        text, count = pattern.subn(replacement, text)
        if count:
            found[kind] += count
    return text, found
