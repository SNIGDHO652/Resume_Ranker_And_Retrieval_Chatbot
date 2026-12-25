"""Only run on a developer machine. A local mail sink for browser checks."""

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
    )
    from server.main import app, auth

    # Accelerate time only in this isolated test process for the second sign-in.
    import time
    from server import storage

    def fast_clock():
        return int(time.time()) + (
            120 if pathlib.Path(os.environ["TEST_MAIL"]).stat().st_size else 0
        )

    storage.now = fast_clock
    auth.now = fast_clock

    def sink(addr, code, key):
        pathlib.Path(os.environ["TEST_MAIL"]).write_text(code)

    auth.email_code = sink
    uvicorn.run(app, host="127.0.0.1", port=8000)
