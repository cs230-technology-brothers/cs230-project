"""The `/auth` routes: login, logout, session info and password change (architecture.md section 5, ADR 0005)."""

from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, text

from rogue_server.api.auth import guard, passwords, session
from rogue_server.api.deps import ApiError, engine_of, forbidden, ip_of, settings_of
from rogue_server.api.ingest.auth import audit, hit_rate_limit
from rogue_server.settings import Settings

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

LOGIN_PER_IP_MINUTE = 10
LOCK_AFTER = 5
LOCK_MAX_MINUTES = 15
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


def _login_failed(engine: Engine, user_id: str | None, reason: str, ip: str | None) -> None:
    with engine.begin() as conn:
        if user_id is not None and reason == "bad_password":
            conn.execute(
                text(
                    "UPDATE users SET failed_logins = failed_logins + 1, locked_until = CASE"
                    " WHEN failed_logins + 1 >= :after THEN now() + make_interval(mins =>"
                    " LEAST(:cap, CAST(power(2, failed_logins + 1 - :after) AS int))) ELSE locked_until END"
                    " WHERE id = :id"
                ),
                {"id": user_id, "after": LOCK_AFTER, "cap": LOCK_MAX_MINUTES},
            )
        audit(
            conn,
            "login.failure",
            actor_type="user",
            actor_id=user_id or "unknown",
            target_type=None,
            target_id=None,
            ip=ip,
            detail={"reason": reason},
        )


@router.post("/login", response_model=SessionOut)
def login(body: LoginRequest, request: Request, response: Response) -> SessionOut:
    engine, settings, ip = engine_of(request), settings_of(request), ip_of(request)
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
    with engine.connect() as conn:
        user = conn.execute(
            text(
                "SELECT id, password_hash, disabled, COALESCE(locked_until > now(), false) AS locked"
                " FROM users WHERE lower(email) = lower(:email)"
            ),
            {"email": body.email.strip()},
        ).one_or_none()
    stored = user.password_hash if user is not None and not user.disabled else None
    matched = passwords.verify_password(stored, body.password)  # a dummy hash when there is no usable account
    if user is None or not matched or user.locked:
        reason = (
            "unknown_user"
            if user is None
            else "disabled"
            if user.disabled
            else "locked"
            if user.locked
            else "bad_password"
        )
        _login_failed(engine, str(user.id) if user is not None else None, reason, ip)
        raise _invalid_credentials()
    user_id = str(user.id)
    rehash = passwords.hash_password(body.password) if passwords.needs_rehash(user.password_hash) else None
    old = request.cookies.get(session.COOKIE)
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE users SET failed_logins = 0, locked_until = NULL, last_login_at = now(),"
                " password_hash = COALESCE(:rehash, password_hash) WHERE id = :id"
            ),
            {"id": user_id, "rehash": rehash},
        )
        if old is not None and (previous := session.load_principal(engine, settings, old)) is not None:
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
        )
    _set_cookie(response, raw, settings)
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
        raise ApiError(403, "wrong_password")
    problem = passwords.check_policy(body.new_password, email=principal.email, current=body.current_password)
    if problem is not None:
        _audit_password(engine, principal, ip, "password.change_failed", {"reason": problem})
        raise ApiError(422, f"password_{problem}")
    digest = passwords.hash_password(body.new_password)
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE users SET password_hash = :hash, must_change_password = false, password_changed_at = now(),"
                " failed_logins = 0, locked_until = NULL WHERE id = :id"
            ),
            {"hash": digest, "id": principal.user_id},
        )
        session.revoke_user_sessions(conn, principal.user_id)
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
