"""Provision authenticator secrets locally. No third-party QR or delivery service."""

import base64
import io
import secrets
import threading
import pyotp
import qrcode
from qrcode.image.pure import PyPNGImage
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import HTTPException
from .storage import mac

# Limit memory pressure on small instances. Each hash uses 19 MiB.
HASHER = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1)
DUMMY = HASHER.hash(secrets.token_urlsafe(32))
SLOTS = threading.BoundedSemaphore(3)


def guarded(fn, *args):
    if not SLOTS.acquire(timeout=2):
        raise HTTPException(429, "Sign-in is busy. Try again shortly.")
    try:
        return fn(*args)
    finally:
        SLOTS.release()


def hash_password(password):
    return guarded(HASHER.hash, password)


def password_ok(stored, password):
    try:
        return guarded(HASHER.verify, stored, password)
    except VerifyMismatchError:
        return False


def provision(name):
    seed = pyotp.random_base32()
    uri = pyotp.TOTP(seed).provisioning_uri(name=name, issuer_name="Resume Ranker")
    png = io.BytesIO()
    qrcode.make(uri, image_factory=PyPNGImage, box_size=6, border=4).save(png)
    return (
        seed,
        [secrets.token_hex(10) for _ in range(8)],
        base64.b64encode(png.getvalue()).decode("ascii"),
    )


def hash_codes(eid, codes):
    return [mac("backup:" + eid, code) for code in codes]


def match(seed, code, stamp, last):
    """Use UTC Unix steps, allow one step drift, and consume each accepted step once."""
    totp = pyotp.TOTP(seed, interval=30, digits=6)
    current = stamp // 30
    accepted = None
    for step in (current - 1, current, current + 1):
        if secrets.compare_digest(totp.at(step * 30), code) and step > last:
            accepted = step
    return accepted
