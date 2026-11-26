"""Route dependencies for the analyst API: the cookie session, role, forced password change and CSRF (ADR 0005).

Every analyst route depends on one of `session_user`, `analyst` or `admin`; a test enumerates the routes and fails on
any other. Bearer tokens are refused outright (host tokens reach only /ingest), and denials are audited.
"""

from fastapi import Request

from rogue_server.api.auth import session
from rogue_server.api.deps import ApiError, engine_of, forbidden, ip_of, settings_of, unauthenticated
from rogue_server.api.ingest.auth import audit, count_hits, hit_rate_limit

ANALYST_ROLES = frozenset({"analyst", "admin"})
ADMIN_ROLES = frozenset({"admin"})
ANALYST_PER_MINUTE = 600


def audit_denied(request: Request, principal: session.Principal | None, reason: str, **detail: str) -> None:
    """One row per (user, reason) per minute, so a signed-in user cannot flood the append-only audit log."""
    actor = principal.user_id if principal else "unknown"
    if count_hits(engine_of(request), f"denied:{actor}:{reason}", window="minute")[0] > 1:
        return
    route = getattr(request.scope.get("route"), "path", "unmatched")
    with engine_of(request).begin() as conn:
        audit(
            conn,
            "authz.denied",
            actor_type="user",
            actor_id=actor,
            target_type="route",
            target_id=f"{request.method} {route}",
            ip=ip_of(request),
            detail={"reason": reason, **detail},
        )


def _authenticate(request: Request) -> session.Principal:
    cached: session.Principal | None = getattr(request.state, "principal", None)
    if cached is not None:
        return cached
    if "authorization" in request.headers:
        raise unauthenticated()
    principal = session.load_principal(
        engine_of(request),
        settings_of(request),
        request.cookies.get(session.COOKIE),
        touch=request.headers.get(session.BACKGROUND_HEADER) is None,
    )
    if principal is None:
        raise unauthenticated()
    request.state.principal = principal
    return principal


def check_unsafe(request: Request, principal: session.Principal) -> None:
    """JSON bodies only, then Sec-Fetch-Site, Origin and the HMAC token. A missing Origin is allowed (non-browser)."""
    media = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media != "application/json":
        raise ApiError(415, "unsupported_media_type")
    settings = settings_of(request)
    key = settings.rogue_secret_key
    assert key is not None
    fetch_site = request.headers.get("sec-fetch-site")
    origin = request.headers.get("origin")
    if fetch_site is not None and fetch_site != "same-origin":
        audit_denied(request, principal, "csrf", check="fetch_site")
        raise forbidden("csrf")
    if origin is not None and not session.same_origin(origin, settings.rogue_public_url):
        audit_denied(request, principal, "csrf", check="origin")
        raise forbidden("csrf")
    if not session.csrf_valid(key, principal.session_id, request.headers.get(session.CSRF_HEADER)):
        audit_denied(request, principal, "csrf", check="token")
        raise forbidden("csrf")


def _authorize(request: Request, roles: frozenset[str] | None) -> session.Principal:
    principal = _authenticate(request)
    if roles is not None:
        hit_rate_limit(engine_of(request), f"analyst:{principal.user_id}", ANALYST_PER_MINUTE, window="minute")
        if principal.must_change_password:
            audit_denied(request, principal, "password_change_required")
            raise forbidden("password_change_required")
        if principal.role not in roles:
            audit_denied(request, principal, "role", required="admin" if roles == ADMIN_ROLES else "analyst")
            raise forbidden()
    if request.method in session.UNSAFE_METHODS:
        check_unsafe(request, principal)
    return principal


def session_user(request: Request) -> session.Principal:
    """Any signed-in user, even one who must change the password (the three /auth routes use this)."""
    return _authorize(request, None)


def analyst(request: Request) -> session.Principal:
    return _authorize(request, ANALYST_ROLES)


def admin(request: Request) -> session.Principal:
    return _authorize(request, ADMIN_ROLES)
