"""Authenticator verification, server-side sessions and WebAuthn step-up."""

import base64, hmac, json, os, secrets
from urllib.parse import urlsplit
import webauthn
from . import factors
from .storage import Authenticator
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    ResidentKeyRequirement,
    UserVerificationRequirement,
)
from fastapi import APIRouter, HTTPException, Request, Response
from sqlalchemy import select, delete
from pydantic import BaseModel, Field
from .storage import (
    Account,
    Login,
    Flow,
    Session,
    ORIGIN,
    LOCAL,
    mac,
    encrypt,
    decrypt,
    now,
    throttle,
    clean,
)

router = APIRouter()
TTL = 8 * 3600
RP = urlsplit(ORIGIN).hostname
PREFIX = "local-" if LOCAL else "__Host-"
SID = PREFIX + "rr2"
FLOW = PREFIX + "rr-totp"


def cookie(res, key, value, ttl):
    res.set_cookie(
        key,
        value,
        max_age=ttl,
        secure=not LOCAL,
        httponly=True,
        samesite="strict",
        path="/",
    )


def session_hash(req):
    return mac("session", req.cookies.get(SID, ""))


def authenticated(req, db, fresh=False):
    login = db.scalar(
        select(Login)
        .where(Login.id == session_hash(req), Login.expires > now())
        .with_for_update()
    )
    if not login:
        raise HTTPException(401, "Your session expired. Sign in again.")
    if fresh and login.created < now() - 300:
        raise HTTPException(403, "Sign out and sign back in before this change.")
    user = db.scalar(select(Account).where(Account.id == login.owner).with_for_update())
    if not user:
        raise HTTPException(401, "Sign in again.")
    return login, user


def signups():
    return os.getenv("ALLOW_SIGNUP", "true") == "true"


def details(user, login):
    return dict(
        active=True,
        id=user.id,
        name=decrypt(user.alias, user.identity_id).decode(),
        expires=login.expires,
        passkey=bool(user.credential),
        signup=signups(),
    )


def issue(req, res, db, user):
    raw = secrets.token_urlsafe(32)
    db.execute(delete(Login).where(Login.id == session_hash(req)))
    login = Login(id=mac("session", raw), owner=user.id, expires=now() + TTL)
    db.add(login)
    cookie(res, SID, raw, TTL)
    cookie(res, FLOW, "", 0)
    return details(user, login)


class Credentials(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{2,39}$", max_length=40)
    password: str = Field(min_length=15, max_length=128)


class Password(BaseModel):
    password: str = Field(min_length=15, max_length=128)


class Code(BaseModel):
    code: str = Field(pattern=r"^[0-9]{6}$")


class Signin(Credentials):
    code: str = Field(pattern=r"^([0-9]{6}|[0-9a-fA-F]{20})$")


class Proof(BaseModel):
    credential: dict


@router.get("/profile")
def profile(request: Request):
    with Session.begin() as db:
        try:
            login, user = authenticated(request, db)
        except HTTPException:
            return dict(active=False, signup=signups(), origin=ORIGIN)
        return details(user, login)


def invalid():
    return HTTPException(
        401,
        "Details invalid, expired or already used. Check your clock and try a fresh code.",
    )


def identity(name):
    return mac("username", name.lower())


def check_rate(request, action, maximum):
    throttle(action + ":" + request.headers.get("x-rr-ip", "local"), maximum, 600)


def stage(db, response, name, password_hash, session=None):
    raw = secrets.token_urlsafe(32)
    flow_id = mac("flow", raw)
    seed, codes, qr = factors.provision(name)
    # New enrollment is tied to this exact browser, not a public name.
    payload = dict(
        name=name,
        password=password_hash,
        seed=seed,
        recovery=factors.hash_codes(identity(name), codes),
        session=session,
    )
    db.add(
        Flow(
            id=flow_id,
            identity_id=mac("enrollment", raw),
            alias=encrypt(json.dumps(payload).encode(), "setup:" + flow_id),
            proof="setup",
            expires=now() + 600,
        )
    )
    cookie(response, FLOW, raw, 600)
    return dict(key=seed, qr=qr, recovery=codes)


@router.post("/otp/setup")
def setup(data: Credentials, request: Request, response: Response):
    check_rate(request, "setup", 10)
    if not signups():
        raise HTTPException(403, "New accounts are currently disabled.")
    if (
        len(data.password.strip()) < 15
        or len(set(data.password)) < 4
        or data.username.lower() == data.password.lower()
    ):
        raise HTTPException(
            422, "Choose a unique passphrase of at least 15 characters."
        )
    with Session.begin() as db:
        clean(db)
        if db.scalar(
            select(Account.id).where(Account.identity_id == identity(data.username))
        ):
            raise HTTPException(409, "Username unavailable. Choose another or sign in.")
        return stage(db, response, data.username, factors.hash_password(data.password))


@router.post("/otp/replace")
def replace(data: Password, request: Request, response: Response):
    check_rate(request, "replace", 5)
    with Session.begin() as db:
        login, user = authenticated(request, db, True)
        factor = db.get(Authenticator, user.id)
        if not factor or not factors.password_ok(factor.password_hash, data.password):
            raise invalid()
        return stage(
            db, response, details(user, login)["name"], factor.password_hash, login.id
        )


@router.post("/otp/confirm")
def confirm(data: Code, request: Request, response: Response):
    check_rate(request, "confirm", 25)
    with Session.begin() as db:
        f = flow(request, db)
        if not f or f.proof != "setup":
            raise invalid()
        payload = json.loads(decrypt(f.alias, "setup:" + f.id))
        step = factors.match(payload["seed"], data.code, now(), -1)
        if step is None:
            f.attempts += 1
            if f.attempts >= 5:
                db.delete(f)
        else:
            eid = identity(payload["name"])
            if payload["session"]:
                login, user = authenticated(request, db, True)
                if login.id != payload["session"] or user.identity_id != eid:
                    raise invalid()
                factor = db.get(Authenticator, user.id, with_for_update=True)
                if not factor:
                    raise invalid()
                db.execute(delete(Login).where(Login.owner == user.id))
                db.execute(delete(Flow).where(Flow.identity_id == eid))
            else:
                if not signups():
                    raise HTTPException(403, "New accounts are disabled.")
                user = Account(
                    identity_id=eid, alias=encrypt(payload["name"].encode(), eid)
                )
                db.add(user)
                db.flush()
                factor = Authenticator(owner=user.id, password_hash=payload["password"])
                db.add(factor)
            factor.seed = encrypt(payload["seed"].encode(), "totp:" + user.id)
            factor.last_step = step
            factor.recovery = json.dumps(payload["recovery"])
            db.delete(f)
            return issue(request, response, db, user)
    raise invalid()


def flow(req, db):
    return db.scalar(
        select(Flow)
        .where(Flow.id == mac("flow", req.cookies.get(FLOW, "")), Flow.expires > now())
        .with_for_update()
    )


def auth_options():
    value = webauthn.generate_authentication_options(
        rp_id=RP, user_verification=UserVerificationRequirement.REQUIRED, timeout=120000
    )
    return value.challenge, json.loads(webauthn.options_to_json(value))


@router.post("/otp/verify")
def verify(data: Signin, request: Request, response: Response):
    check_rate(request, "signin", 30)
    eid = identity(data.username)
    throttle("login-name:" + eid, 10, 600)
    with Session.begin() as db:
        user = db.scalar(
            select(Account).where(Account.identity_id == eid).with_for_update()
        )
        factor = db.get(Authenticator, user.id, with_for_update=True) if user else None
        if (
            not factors.password_ok(
                factor.password_hash if factor else factors.DUMMY, data.password
            )
            or not factor
        ):
            raise invalid()
        if len(data.code) == 6:
            seed = decrypt(factor.seed, "totp:" + user.id).decode()
            step = factors.match(seed, data.code, now(), factor.last_step)
            if step is None:
                raise invalid()
            factor.last_step = step
        else:
            remaining = json.loads(factor.recovery)
            digest = factors.hash_codes(eid, [data.code.lower()])[0]
            if not any(hmac.compare_digest(digest, d) for d in remaining):
                raise invalid()
            remaining.remove(digest)
            factor.recovery = json.dumps(remaining)
        if user.credential:
            db.execute(delete(Flow).where(Flow.identity_id == eid))
            raw = secrets.token_urlsafe(32)
            challenge, options = auth_options()
            db.add(
                Flow(
                    id=mac("flow", raw),
                    identity_id=eid,
                    alias=user.alias,
                    challenge=challenge,
                    expires=now() + 180,
                )
            )
            cookie(response, FLOW, raw, 180)
            return {"passkeyRequired": True, "options": options}
        return issue(request, response, db, user)


def assertion(proof, challenge, key, counter):
    return webauthn.verify_authentication_response(
        credential=proof,
        expected_challenge=challenge,
        expected_rp_id=RP,
        expected_origin=ORIGIN,
        credential_public_key=key,
        credential_current_sign_count=counter,
        require_user_verification=True,
    )


@router.post("/otp/passkey")
def second_factor(data: Proof, request: Request, response: Response):
    with Session.begin() as db:
        f = flow(request, db)
        if not f or f.proof or not f.challenge:
            raise invalid()
        user = db.scalar(
            select(Account)
            .where(Account.identity_id == f.identity_id)
            .with_for_update()
        )
        db.delete(f)
        try:
            if (
                user
                and user.credential
                and data.credential.get("id") == user.credential
            ):
                checked = assertion(
                    data.credential, f.challenge, user.public_key, user.counter
                )
            else:
                checked = None
        except Exception:
            checked = None
        if checked:
            user.counter = checked.new_sign_count
            return issue(request, response, db, user)
    raise invalid()


@router.post("/passkey/options")
def begin(request: Request, mode: str = "enroll"):
    with Session.begin() as db:
        login, user = authenticated(request, db, True)
        if mode not in ("enroll", "link", "remove") or bool(user.credential) != (
            mode == "remove"
        ):
            raise HTTPException(409, "Passkey already enabled or invalid operation.")
        login.operation = mode
        login.until = now() + 180
        if mode in ("link", "remove"):
            login.challenge, options = auth_options()
            return options
        opts = webauthn.generate_registration_options(
            rp_id=RP,
            rp_name="Resume Ranker",
            user_id=user.id.encode(),
            user_name="Reviewer " + user.id[:8],
            timeout=120000,
            authenticator_selection=AuthenticatorSelectionCriteria(
                resident_key=ResidentKeyRequirement.REQUIRED,
                user_verification=UserVerificationRequirement.REQUIRED,
            ),
        )
        login.challenge = opts.challenge
        return json.loads(webauthn.options_to_json(opts))


@router.post("/passkey/{mode}")
def enroll(mode: str, data: Proof, request: Request, response: Response):
    with Session.begin() as db:
        login, user = authenticated(request, db, True)
        if (
            bool(user.credential) != (mode == "remove")
            or not login.challenge
            or login.until < now()
            or login.operation != mode
        ):
            raise invalid()
        challenge = login.challenge
        login.challenge = None
        try:
            if mode == "remove":
                if data.credential.get("id") != user.credential:
                    raise invalid()
                assertion(data.credential, challenge, user.public_key, user.counter)
                key, counter = None, 0
            elif mode == "link":
                # Only the trusted gateway can supply a legacy credential record.
                prior = json.loads(request.headers["x-rr-legacy"])
                if prior["id"] != data.credential["id"]:
                    raise invalid()
                key = base64.b64decode(prior["public"])
                verified = assertion(data.credential, challenge, key, prior["counter"])
                counter = verified.new_sign_count
            else:
                proof = webauthn.verify_registration_response(
                    credential=data.credential,
                    expected_challenge=challenge,
                    expected_origin=ORIGIN,
                    expected_rp_id=RP,
                    require_user_verification=True,
                )
                key, counter = proof.credential_public_key, proof.sign_count
        except Exception:
            db.flush()
        else:
            user.credential = None if mode == "remove" else data.credential["id"]
            user.public_key = key
            user.counter = counter
            db.execute(delete(Login).where(Login.owner == user.id))
            return issue(request, response, db, user)
    raise invalid()


@router.post("/logout")
def logout(request: Request, response: Response):
    with Session.begin() as db:
        db.execute(delete(Login).where(Login.id == session_hash(request)))
        db.execute(
            delete(Flow).where(Flow.id == mac("flow", request.cookies.get(FLOW, "")))
        )
    cookie(response, SID, "", 0)
    cookie(response, FLOW, "", 0)
    return {"active": False, "signup": signups()}


@router.post("/delete")
def remove(request: Request, response: Response):
    with Session.begin() as db:
        _, user = authenticated(request, db, True)
        db.execute(delete(Flow).where(Flow.identity_id == user.identity_id))
        db.delete(user)
    cookie(response, SID, "", 0)
    return {"active": False, "signup": signups()}
