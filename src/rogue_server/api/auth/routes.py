"""The `/auth` routes: login, logout, session info and password change (architecture.md section 5, ADR 0005)."""

from datetime import datetime
from typing import Annotated, Any, Literal, NoReturn

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, Row, text

from rogue_server.api.auth import guard, lockout, passwords, session, trusted
from rogue_server.api.deps import ApiError, engine_of, forbidden, ip_of, settings_of
from rogue_server.api.ingest.auth import audit, hit_rate_limit
from rogue_server.api.ingest.errors import IngestError
from rogue_server.settings import Settings

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

LOGIN_PER_IP_MINUTE = 10
PASSWORD_GUESSES_PER_SESSION = 5
Role = Literal["analyst", "admin"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class LoginRequest(Strict):
    email: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=passwords.MAX_LEN)


class PasswordRequest(Strict):
    current_password: str = Field(min_length=1, max_length=passwords.MAX_LEN)
    new_password: str = Field(min_length=1, max_length=1024)


class UserOut(BaseModel):
    id: str
    email: str
    role: Role


class SessionOut(BaseModel):
    user: UserOut
    must_change_password: bool
    csrf_token: str
    expires_at: datetime
    idle_expires_at: datetime


def _invalid_credentials() -> ApiError:
    return ApiError(401, "invalid_credentials")


def _set_cookie(response: Response, raw: str, settings: Settings) -> None:
    # Secure even over the http://localhost compose origin: browsers treat localhost as a secure context.
    response.set_cookie(
        session.COOKIE,
        raw,
        max_age=settings.rogue_session_absolute_hours * 3600,
        path="/",
        secure=True,
        httponly=True,
        samesite="strict",
    )


def _clear_cookie(response: Response) -> None:
    response.delete_cookie(session.COOKIE, path="/", secure=True, httponly=True, samesite="strict")


def _set_device_cookie(response: Response, raw: str, settings: Settings) -> None:
    response.set_cookie(
        trusted.COOKIE,
        raw,
        max_age=settings.rogue_device_cookie_days * 86400,
        path="/",
        secure=True,
        httponly=True,
        samesite="strict",
    )


def _clear_device_cookie(response: Response) -> None:
    response.delete_cookie(trusted.COOKIE, path="/", secure=True, httponly=True, samesite="strict")


def _session_out(settings: Settings, principal: session.Principal) -> SessionOut:
    key = settings.rogue_secret_key
    assert key is not None
    return SessionOut(
        user=UserOut(id=principal.user_id, email=principal.email, role=principal.role),  # ty: ignore[invalid-argument-type]
        must_change_password=principal.must_change_password,
        csrf_token=session.csrf_token(key, principal.session_id),
        expires_at=principal.expires_at,
        idle_expires_at=principal.idle_expires_at,
    )


def _principal(engine: Engine, settings: Settings, raw: str) -> session.Principal:
    principal = session.load_principal(engine, settings, raw)
    assert principal is not None
    return principal


def _login_failed(engine: Engine, user_key: str, reason: str, ip: str | None) -> None:
    with engine.begin() as conn:
        audit(
            conn,
            "login.failure",
            actor_type="user",
            actor_id=user_key,
            target_type=None,
            target_id=None,
            ip=ip,
            detail={"reason": reason},
        )


def _find_user(engine: Engine, email: str) -> Row[Any] | None:
    if "\x00" in email:  # Postgres text cannot hold NUL, so no user has this address (and the bind would raise)
        return None
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT id, password_hash, disabled FROM users WHERE lower(email) = lower(:email)"),
            {"email": email.strip()},
        ).one_or_none()


def _trusted_failed(
    engine: Engine, user: Row[Any], device_id: str, ip: str | None, attempts: int, reason: str
) -> NoReturn:
    """A refused password from a trusted device counts against that device only; the 5th attempt that fails, or any
    beyond it, invalidates its cookie."""
    locked = attempts >= lockout.LOCK_AFTER
    user_id = str(user.id)
    with engine.begin() as conn:
        audit(
            conn,
            "login.failure",
            actor_type="user",
            actor_id=user_id,
            target_type=None,
            target_id=None,
            ip=ip,
            detail={"reason": reason, "trusted_device": True},
        )
        if locked and trusted.revoke(conn, device_id):  # a concurrent request may have deleted it already
            audit(
                conn,
                "login.device_locked",
                actor_type="user",
                actor_id=user_id,
                target_type="user",
                target_id=user_id,
                ip=ip,
            )
    headers: dict[str, str] = {}
    if locked:
        cleared = Response()
        _clear_device_cookie(cleared)
        headers["Set-Cookie"] = cleared.headers["set-cookie"]
    raise IngestError(401, "invalid_credentials", headers)


@router.post("/login", response_model=SessionOut)
def login(body: LoginRequest, request: Request, response: Response) -> SessionOut:
    engine, settings, ip = engine_of(request), settings_of(request), ip_of(request)
    raw_device = request.cookies.get(trusted.COOKIE)
    user, device_id, looked_up = None, None, False
    if raw_device is not None:
        user, looked_up = _find_user(engine, body.email), True
        device_id = trusted.find(engine, str(user.id), raw_device) if user is not None else None
    if device_id is None:  # a trusted device is limited per device only, not by the (often shared) IP
        hit_rate_limit(engine, f"login:{ip or 'unknown'}", LOGIN_PER_IP_MINUTE, window="minute")
    origin = request.headers.get("origin")
    fetch_site = request.headers.get("sec-fetch-site")
    # Origin is required here so a cross-site page cannot log the victim in as the attacker.
    if (
        origin is None
        or not session.same_origin(origin, settings.rogue_public_url)
        or fetch_site not in (None, "same-origin")
    ):
        with engine.begin() as conn:
            audit(
                conn,
                "login.denied",
                actor_type="user",
                actor_id="unknown",
                target_type=None,
                target_id=None,
                ip=ip,
                detail={"reason": "origin"},
            )
        raise forbidden("csrf")
    if not looked_up:
        user = _find_user(engine, body.email)
    stored = user.password_hash if user is not None and not user.disabled else None
    if device_id is not None:
        assert user is not None
        attempts = lockout.reserve_device_attempt(
            engine, device_id
        )  # counted first, so a burst cannot exceed the limit
        over = attempts > lockout.LOCK_AFTER
        # A dummy hash when there is no usable account.
        if over or not passwords.verify_password(stored, body.password):
            reason = "locked" if over else "disabled" if user.disabled else "bad_password"
            _trusted_failed(engine, user, device_id, ip, attempts, reason)
    else:
        user_key = str(user.id) if user is not None else "unknown"
        # Reserved before the password is checked, atomically, so attempts in flight together cannot all pass the
        # limit; refused ones are given back, a right password gives its own back.
        ip_hits, account_hits = lockout.reserve_attempt(engine, user_key, ip)
        block = lockout.blocked_by(ip_hits, account_hits)
        matched = passwords.verify_password(stored, body.password)  # a dummy hash when there is no usable account
        if user is None or not matched or block is not None:
            reason = (
                "unknown_user"
                if user is None
                else "disabled"
                if user.disabled
                else block
                if block is not None
                else "bad_password"
            )
            if block is not None:
                lockout.release_attempt(engine, user_key, ip)
            else:
                lockout.note_failure(engine, user_key, ip, account_hits)
            _login_failed(engine, user_key, reason, ip)
            raise _invalid_credentials()
    assert user is not None
    user_id = str(user.id)
    rehash = passwords.hash_password(body.password) if passwords.needs_rehash(user.password_hash) else None
    old = request.cookies.get(session.COOKIE)
    previous = session.load_principal(engine, settings, old) if old is not None else None  # before the transaction
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE users SET last_login_at = now(), password_hash = COALESCE(:rehash, password_hash)"
                " WHERE id = :id"
            ),
            {"id": user_id, "rehash": rehash},
        )
        if device_id is None:
            lockout.succeeded(conn, user_id, ip)
            device_cookie = trusted.issue(conn, settings, user_id)
        else:
            assert raw_device is not None
            lockout.clear_device(conn, device_id)
            trusted.touch(conn, settings, device_id)
            device_cookie = raw_device
        if previous is not None:
            session.revoke_session(conn, previous.session_id)
        raw, _ = session.create_session(conn, settings, user_id, ip)
        audit(
            conn,
            "login.success",
            actor_type="user",
            actor_id=user_id,
            target_type="user",
            target_id=user_id,
            ip=ip,
            detail={"trusted_device": device_id is not None},
        )
    _set_cookie(response, raw, settings)
    _set_device_cookie(response, device_cookie, settings)
    return _session_out(settings, _principal(engine, settings, raw))


@router.post("/logout", status_code=204, response_class=Response)
def logout(request: Request, principal: Annotated[session.Principal, Depends(guard.session_user)]) -> Response:
    with engine_of(request).begin() as conn:
        session.revoke_session(conn, principal.session_id)
        audit(
            conn,
            "logout",
            actor_type="user",
            actor_id=principal.user_id,
            target_type="user",
            target_id=principal.user_id,
            ip=ip_of(request),
        )
    response = Response(status_code=204)
    _clear_cookie(response)
    return response


@router.get("/session", response_model=SessionOut)
def current_session(
    request: Request, principal: Annotated[session.Principal, Depends(guard.session_user)]
) -> SessionOut:
    return _session_out(settings_of(request), principal)


@router.post("/password", response_model=SessionOut)
def change_password(
    body: PasswordRequest,
    request: Request,
    response: Response,
    principal: Annotated[session.Principal, Depends(guard.session_user)],
) -> SessionOut:
    engine, settings, ip = engine_of(request), settings_of(request), ip_of(request)
    hit_rate_limit(engine, f"password:{principal.user_id}", LOGIN_PER_IP_MINUTE, window="minute")
    with engine.connect() as conn:
        stored = conn.execute(
            text("SELECT password_hash FROM users WHERE id = :id"), {"id": principal.user_id}
        ).scalar_one()
    if not passwords.verify_password(stored, body.current_password):
        _audit_password(engine, principal, ip, "password.change_failed", {"reason": "bad_password"})
        # Counted per session, not per (user, IP): a thief with a stolen session cannot rotate IPs to keep guessing,
        # and these guesses do not feed the login lockout that protects the real user.
        if session.count_password_failure(engine, principal.session_id) >= PASSWORD_GUESSES_PER_SESSION:
            _revoke_after_guessing(engine, principal, ip)
        raise ApiError(403, "wrong_password")
    problem = passwords.check_policy(body.new_password, email=principal.email, current=body.current_password)
    if problem is not None:
        _audit_password(engine, principal, ip, "password.change_failed", {"reason": problem})
        raise ApiError(422, f"password_{problem}")
    digest = passwords.hash_password(body.new_password)
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE users SET password_hash = :hash, must_change_password = false, password_changed_at = now()"
                " WHERE id = :id"
            ),
            {"hash": digest, "id": principal.user_id},
        )
        lockout.clear(conn, principal.user_id, ip)
        session.revoke_user_sessions(conn, principal.user_id)
        trusted.revoke_others(conn, principal.user_id, request.cookies.get(trusted.COOKIE))
        raw, _ = session.create_session(conn, settings, principal.user_id, ip)
        audit(
            conn,
            "password.changed",
            actor_type="user",
            actor_id=principal.user_id,
            target_type="user",
            target_id=principal.user_id,
            ip=ip,
        )
    _set_cookie(response, raw, settings)
    return _session_out(settings, _principal(engine, settings, raw))


def _audit_password(
    engine: Engine, principal: session.Principal, ip: str | None, action: str, detail: dict[str, str]
) -> None:
    with engine.begin() as conn:
        audit(
            conn,
            action,
            actor_type="user",
            actor_id=principal.user_id,
            target_type="user",
            target_id=principal.user_id,
            ip=ip,
            detail=detail,
        )


def _revoke_after_guessing(engine: Engine, principal: session.Principal, ip: str | None) -> NoReturn:
    """The 5th wrong current password on one session ends it and clears its cookie, whatever the IP."""
    with engine.begin() as conn:
        session.revoke_session(conn, principal.session_id)
        audit(
            conn,
            "password.session_revoked",
            actor_type="user",
            actor_id=principal.user_id,
            target_type="user",
            target_id=principal.user_id,
            ip=ip,
            detail={"reason": "wrong_current_password"},
        )
    cleared = Response()
    _clear_cookie(cleared)
    raise IngestError(401, "invalid_credentials", {"Set-Cookie": cleared.headers["set-cookie"]})
