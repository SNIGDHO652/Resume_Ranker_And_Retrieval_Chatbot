"""SMS verification, server-side sessions and WebAuthn step-up."""

import base64, hmac, json, os, secrets
from urllib.parse import urlsplit
import webauthn
from . import sms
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
FLOW = PREFIX + "rr2-code"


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


class Destination(BaseModel):
    phone: str = Field(pattern=sms.PHONE, max_length=16)


class Code(BaseModel):
    code: str = Field(pattern=r"^[0-9]{6}$")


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


@router.post("/otp/request")
def send(data: Destination, request: Request, response: Response):
    phone = data.phone
    eid = mac("phone", phone)
    ip = request.headers.get("x-rr-ip", "local")
    throttle("ip:" + ip, 10, 600)
    throttle("minute:" + eid, 1, 60)
    throttle("sms:" + eid, 5, 3600)
    raw = secrets.token_urlsafe(32)
    flow_id = mac("flow", raw)
    permitted = sms.recipients()
    with Session.begin() as db:
        clean(db)
        allowed = ("*" in permitted or phone in permitted) and (
            signups()
            or bool(db.scalar(select(Account.id).where(Account.identity_id == eid)))
        )
        previous = db.scalar(
            select(Flow).where(Flow.identity_id == eid).with_for_update()
        )
        if previous:
            if previous.expires > now() + 240:
                raise HTTPException(
                    429, "Wait one minute before requesting another code."
                )
            db.delete(previous)
            db.flush()
        db.add(
            Flow(
                id=flow_id,
                identity_id=eid,
                alias=encrypt(("•••• " + phone[-4:]).encode(), eid),
                proof=None,
                expires=now() + 300,
            )
        )
    if allowed:
        try:
            # Reserve before contacting the provider. No automatic retries on timeout.
            try:
                throttle("sms-budget", int(os.getenv("DAILY_SMS_CAP", "10")), 86400)
            except HTTPException as exc:
                if exc.status_code != 429:
                    raise
                raise HTTPException(
                    429, "Daily SMS limit reached. Try again after midnight UTC."
                ) from None
            sid = sms.start(phone)
            with Session.begin() as db:
                record = db.get(Flow, flow_id, with_for_update=True)
                if not record or record.expires <= now():
                    raise invalid()
                record.proof = sid
        except HTTPException:
            with Session.begin() as db:
                db.execute(delete(Flow).where(Flow.id == flow_id))
            raise
    cookie(response, FLOW, raw, 300)
    return {"sent": True}


def invalid():
    return HTTPException(
        401, "Verification failed or expired. Try again or request a new code."
    )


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
def verify(data: Code, request: Request, response: Response):
    throttle("verify:" + request.headers.get("x-rr-ip", "local"), 30, 600)
    with Session.begin() as db:
        f = flow(request, db)
        if not f or not f.proof:
            raise invalid()
        verified = sms.check(f.proof, data.code)
        if (
            not verified
            or not hmac.compare_digest(f.identity_id, mac("phone", verified))
            or f.expires <= now()
        ):
            f.attempts += 1
            if f.attempts >= 5:
                db.delete(f)
        else:
            f.proof = None
            user = db.scalar(
                select(Account)
                .where(Account.identity_id == f.identity_id)
                .with_for_update()
            )
            if not user:
                if not signups():
                    raise invalid()
                user = Account(identity_id=f.identity_id, alias=f.alias)
                db.add(user)
                db.flush()
            if user.credential:
                f.challenge, options = auth_options()
                f.expires = min(f.expires, now() + 180)
                return {"passkeyRequired": True, "options": options}
            db.delete(f)
            return issue(request, response, db, user)
    raise invalid()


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
