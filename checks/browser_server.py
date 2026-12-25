"""Only run on a developer machine. Temporary storage for browser checks."""

import os, secrets, tempfile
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
    from server.main import app

    uvicorn.run(app, host="127.0.0.1", port=8000)
