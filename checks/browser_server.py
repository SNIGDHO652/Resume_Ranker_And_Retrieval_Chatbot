"""Only run on a developer machine. A local SMS sink for browser checks."""

import os, pathlib, secrets, tempfile
import uvicorn

with tempfile.TemporaryDirectory() as d:
    os.environ.update(
        RR_MODE="local",
        APP_ORIGIN="http://localhost:8787",
        EDGE_SECRET=os.environ["TEST_EDGE"],
        AUTH_KEY=secrets.token_hex(32),
        DATA_KEY=secrets.token_hex(32),
        DATABASE_URL="sqlite:///" + d + "/tests.db",
        LOCAL_QWEN="0",
        ALLOW_SIGNUP="true",
        SMS_ALLOWLIST="+12025550143",
        DAILY_SMS_CAP="10",
    )
    from server.main import app, auth

    # Advance this private test clock past the resend delay on each delivery.
    import time
    from server import storage

    def fast_clock():
        return int(time.time()) + 75 * len(pending)

    storage.now = fast_clock
    auth.now = fast_clock

    pending = {}

    def sink(phone):
        sid = "VE" + secrets.token_hex(16)
        code = f"{secrets.randbelow(1000000):06d}"
        pathlib.Path(os.environ["TEST_SMS"]).write_text(code)
        pending[sid] = (phone, code)
        return sid

    def check(sid, code):
        phone, expected = pending[sid]
        return phone if code == expected else None

    auth.sms.start = sink
    auth.sms.check = check
    uvicorn.run(app, host="127.0.0.1", port=8000)
