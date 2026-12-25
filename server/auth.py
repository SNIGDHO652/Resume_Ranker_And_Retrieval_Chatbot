"""Email verification, server-side sessions and WebAuthn step-up."""

import base64, hmac, json, os, secrets
from urllib.parse import urlsplit
import httpx, webauthn
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    ResidentKeyRequirement,
    UserVerificationRequirement,
)
from fastapi import APIRouter, HTTPException, Request, Response
from sqlalchemy import select, delete
from pydantic import BaseModel, EmailStr, Field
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
        name=decrypt(user.alias, user.email_id).decode(),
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


def email_code(email, code, nonce):
    # The local test suite injects a memory-only mail sink.
    try:
        r = httpx.post(
            "https://api.resend.com/emails",
            headers={
                "Authorization": "Bearer " + os.environ["RESEND_API_KEY"],
                "Idempotency-Key": nonce,
            },
            json={
                "from": os.environ["MAIL_FROM"],
                "to": [email],
                "subject": "Resume Ranker sign-in",
                "text": f"Your sign-in code is {code}. It expires in five minutes. Never share it. If you did not request it, ignore this email.",
            },
            timeout=10,
        )
        if r.status_code == 429:
            raise HTTPException(
                429, "Email delivery is temporarily limited. Try later."
            )
        r.raise_for_status()
    except (httpx.HTTPError, KeyError):
        raise HTTPException(503, "Unable to send a code. Please try later.") from None


class Address(BaseModel):
    email: EmailStr


class Code(BaseModel):
    code: str = Field(pattern=r"^[0-9]{8}$")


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
def send(data: Address, request: Request, response: Response):
    email = str(data.email).lower()
    if any(ch in email for ch in ("\r", "\n")):
        raise HTTPException(400, "Invalid email.")
    eid = mac("email", email)
    ip = request.headers.get("x-rr-ip", "local")
    throttle("ip:" + ip, 10, 600)
    throttle("minute:" + eid, 1, 60)
    throttle("mail:" + eid, 5, 3600)
    raw = secrets.token_urlsafe(32)
    code = f"{secrets.randbelow(100000000):08d}"
    flow_id = mac("flow", raw)
    with Session.begin() as db:
        clean(db)
        permitted = {
            x.strip().lower()
            for x in os.getenv("EMAIL_ALLOWLIST", "").split(",")
            if x.strip()
        }
        allowed = (signups() and (not permitted or email in permitted)) or bool(
            db.scalar(select(Account.id).where(Account.email_id == eid))
        )
        previous = db.scalar(select(Flow).where(Flow.email_id == eid).with_for_update())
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
                email_id=eid,
                alias=encrypt(email.split("@")[0].encode(), eid),
                proof=mac("otp", raw + ":" + code) if allowed else None,
                expires=now() + 300,
            )
        )
    cookie(response, FLOW, raw, 300)
    if allowed:
        try:
            throttle("provider-budget", int(os.getenv("DAILY_EMAIL_CAP", "90")), 86400)
            email_code(email, code, flow_id)
        except HTTPException:
            with Session.begin() as db:
                db.execute(delete(Flow).where(Flow.id == flow_id))
            raise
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
        if not hmac.compare_digest(
            f.proof, mac("otp", request.cookies[FLOW] + ":" + data.code)
        ):
            f.attempts += 1
            if f.attempts >= 5:
                db.delete(f)
        else:
            f.proof = None
            user = db.scalar(
                select(Account).where(Account.email_id == f.email_id).with_for_update()
            )
            if not user:
                if not signups():
                    raise invalid()
                user = Account(email_id=f.email_id, alias=f.alias)
                db.add(user)
                db.flush()
            if user.credential:
                f.challenge, options = auth_options()
                f.expires = now() + 180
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
            select(Account).where(Account.email_id == f.email_id).with_for_update()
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
        if user.credential or mode not in ("enroll", "link"):
            raise HTTPException(409, "Passkey already enabled or invalid operation.")
        login.operation = mode
        login.until = now() + 180
        if mode == "link":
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
            user.credential
            or not login.challenge
            or login.until < now()
            or login.operation != mode
        ):
            raise invalid()
        challenge = login.challenge
        login.challenge = None
        try:
            if mode == "link":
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
            user.credential = data.credential["id"]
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
        db.execute(delete(Flow).where(Flow.email_id == user.email_id))
        db.delete(user)
    cookie(response, SID, "", 0)
    return {"active": False, "signup": signups()}
