"""The worker's side of suppression rules: which active rules match a session, and the hits they earn.

Reads only what the worker role may: rules, the session's host and user id, its host group, and the redacted text of
the events it would score. No capture-context table is touched (the role has no privilege on them).
"""

from typing import Any

from sqlalchemy import Connection, text

from rogue_server import suppression
from rogue_server.suppression import Facts, Rule

# Expiry is checked here, by the database clock, so an expired rule stops matching without any job.
ACTIVE_RULES = text(
    """
    SELECT id, name, host_id, group_id, uid, pattern, pattern_kind, effect, created_at
    FROM suppression_rules WHERE enabled AND expires_at > now() ORDER BY created_at, id
    """
)
FACTS = text(
    """
    SELECT s.host_id, s.uid, m.group_id FROM sessions s
    LEFT JOIN host_group_members m ON m.host_id = s.host_id WHERE s.id = :pk
    """
)
SCORABLE_TEXTS = text(
    """
    SELECT text, status FROM events
    WHERE session_pk = :pk AND kind IN ('typed_line', 'shell_c') AND nested_in IS NULL ORDER BY seq LIMIT :limit
    """
)
RECORD_HIT = text(
    """
    INSERT INTO suppression_hits (rule_id, session_pk, effect) VALUES (:rule, :pk, :effect)
    ON CONFLICT (rule_id, session_pk) DO UPDATE SET last_hit_at = now() RETURNING (xmax = 0) AS inserted
    """
)


def _rule(row: Any) -> Rule:
    return Rule(
        id=str(row.id),
        name=row.name,
        host_id=str(row.host_id) if row.host_id is not None else None,
        group_id=str(row.group_id) if row.group_id is not None else None,
        uid=row.uid,
        pattern=row.pattern,
        pattern_kind=row.pattern_kind,
        effect=row.effect,
        created_at=row.created_at,
    )


def matching(conn: Connection, session_pk: int) -> list[Rule]:
    """The active, unexpired rules that match the session now, oldest first."""
    rules = [_rule(r) for r in conn.execute(ACTIVE_RULES)]
    if not rules:
        return []
    found = conn.execute(FACTS, {"pk": session_pk}).one()
    facts = Facts(
        host_id=str(found.host_id), group_id=str(found.group_id) if found.group_id is not None else None, uid=found.uid
    )
    candidates = [r for r in rules if suppression.scope_matches(r, facts)]
    if not any(r.pattern for r in candidates):
        return candidates
    rows = conn.execute(SCORABLE_TEXTS, {"pk": session_pk, "limit": suppression.MAX_EVENTS + 1}).all()
    # A quarantined line cannot be read, so no pattern vouches for the session.
    commands = None if any(r.status == "quarantined" for r in rows) else [r.text for r in rows]
    return [
        r
        for r in candidates
        if r.pattern is None
        or (
            commands is not None
            and r.pattern_kind is not None
            and suppression.every_command_matches(r.pattern_kind, r.pattern, commands)
        )
    ]


def record_hits(conn: Connection, session_pk: int, matched: list[Rule]) -> None:
    """Count the session once per rule; later passes only refresh `last_hit_at`."""
    for rule in matched:
        inserted = conn.execute(RECORD_HIT, {"rule": rule.id, "pk": session_pk, "effect": rule.effect}).scalar_one()
        conn.execute(
            text(
                "UPDATE suppression_rules SET hit_count = hit_count + CASE WHEN :inserted THEN 1 ELSE 0 END,"
                " last_hit_at = now() WHERE id = :rule"
            ),
            {"inserted": inserted, "rule": rule.id},
        )
