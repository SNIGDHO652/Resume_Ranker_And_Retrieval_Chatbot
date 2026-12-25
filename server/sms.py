"""Server-side Twilio Verify client. Never log request bodies or provider errors."""

import os
import re
import httpx
from fastapi import HTTPException

PHONE = r"^\+[1-9][0-9]{7,14}$"
VERIFICATION = r"VE[0-9a-fA-F]{32}"


def recipients():
    return {v.strip() for v in os.getenv("SMS_ALLOWLIST", "").split(",") if v.strip()}


def validate_config():
    allowed = recipients()
    if not allowed or (
        allowed != {"*"} and not all(re.fullmatch(PHONE, n) for n in allowed)
    ):
        raise RuntimeError(
            "Set SMS_ALLOWLIST to E.164 phone numbers or explicitly enable public SMS with *."
        )
    for key, prefix in (
        ("TWILIO_API_KEY_SID", "SK"),
        ("TWILIO_VERIFY_SERVICE_SID", "VA"),
    ):
        if not re.fullmatch(prefix + r"[a-fA-F0-9]{32}", os.getenv(key, "")):
            raise RuntimeError("Invalid or missing " + key)
    if not os.getenv("TWILIO_API_KEY_SECRET", "").strip():
        raise RuntimeError("Missing TWILIO_API_KEY_SECRET")
    if not 1 <= int(os.getenv("DAILY_SMS_CAP", "10")) <= 10000:
        raise RuntimeError("DAILY_SMS_CAP must be between 1 and 10000")


def unavailable():
    return HTTPException(
        503, "SMS verification is unavailable. Please try again later."
    )


def _post(action, fields):
    try:
        service = os.environ["TWILIO_VERIFY_SERVICE_SID"]
        response = httpx.post(
            f"https://verify.twilio.com/v2/Services/{service}/{action}",
            auth=(
                os.environ["TWILIO_API_KEY_SID"],
                os.environ["TWILIO_API_KEY_SECRET"],
            ),
            data=fields,
            timeout=8.0,
            follow_redirects=False,
        )
        if response.status_code == 429:
            raise HTTPException(429, "SMS requests are limited. Please wait and retry.")
        if action == "VerificationCheck" and response.status_code == 404:
            return None  # Already consumed, expired or provider attempt limit reached.
        response.raise_for_status()
        obj = response.json()
        if (
            not isinstance(obj, dict)
            or obj.get("service_sid") != service
            or obj.get("channel") != "sms"
        ):
            raise unavailable()
        return obj
    except (httpx.HTTPError, KeyError, ValueError):
        raise unavailable() from None


def start(phone):
    result = _post("Verifications", {"To": phone, "Channel": "sms"})
    sid = result.get("sid")
    if (
        result.get("status") != "pending"
        or result.get("to") != phone
        or not isinstance(sid, str)
        or not re.fullmatch(VERIFICATION, sid)
    ):
        raise unavailable()
    return sid


def check(sid, code):
    """Return the verified destination only for this exact challenge."""
    if not re.fullmatch(VERIFICATION, sid):
        return None
    result = _post("VerificationCheck", {"VerificationSid": sid, "Code": code})
    if not result or result.get("status") != "approved" or result.get("sid") != sid:
        return None
    phone = result.get("to")
    return phone if isinstance(phone, str) and re.fullmatch(PHONE, phone) else None
