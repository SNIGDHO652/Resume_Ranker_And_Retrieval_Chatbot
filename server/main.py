import os, hmac, asyncio, logging
from contextlib import asynccontextmanager

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from starlette.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError, IntegrityError
from . import auth, vault
from .storage import ORIGIN, EDGE, engine, Session, Base, clean


def prune():
    with Session.begin() as db:
        clean(db)


async def sweep():
    while True:
        await asyncio.sleep(3600)
        try:
            await asyncio.to_thread(prune)
        except SQLAlchemyError:
            logging.error("Scheduled cleanup failed")


@asynccontextmanager
async def lifespan(app):
    if not auth.LOCAL and (
        not os.getenv("MAIL_FROM") or not os.getenv("RESEND_API_KEY")
    ):
        raise RuntimeError("Email provider settings missing.")
    app.state.uploads = asyncio.Semaphore(2)
    Base.metadata.create_all(engine)
    prune()
    task = asyncio.create_task(sweep())
    yield
    task.cancel()
    engine.dispose()


app = FastAPI(lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None)


def fail(status, message):
    return JSONResponse(
        {"error": message}, status_code=status, headers={"Cache-Control": "no-store"}
    )


@app.middleware("http")
async def guard(req: Request, call_next):
    if req.url.path != "/health":
        if not hmac.compare_digest(
            req.headers.get("x-rr-edge", "").encode(), EDGE.encode()
        ):
            return fail(403, "Access denied.")
        if req.method == "POST":
            if (
                req.headers.get("origin") != ORIGIN
                or req.headers.get("x-workspace-action") != "account"
                or req.headers.get("content-type", "").split(";")[0]
                != "application/json"
            ):
                return fail(403, "Invalid origin or headers.")
            size = req.headers.get("content-length", "")
            limit = {
                "/api/resumes": 13 * 1024**2,
                "/api/ask": 512 * 1024,
                "/api/rank": 65536,
            }.get(req.url.path, 32768)
            if (
                not size.isascii()
                or not size.isdigit()
                or len(size) > 9
                or int(size) > limit
            ):
                return fail(413, "Request too large.")
        elif req.method != "GET":
            return fail(405, "Method not allowed.")
    # Avoid concurrent large JSON buffers on memory-constrained instances.
    large = req.url.path == "/api/resumes" and req.method == "POST"
    if large and app.state.uploads.locked():
        return fail(429, "Another upload is in progress. Retry in a moment.")
    if large:
        await app.state.uploads.acquire()
    try:
        result = await call_next(req)
    except Exception:
        logging.error("API request failed")
        return fail(503, "Temporarily unavailable. Retry later.")
    finally:
        if large:
            app.state.uploads.release()
    result.headers.update(
        {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer",
        }
    )
    return result


@app.exception_handler(HTTPException)
async def exception(req, exc):
    return fail(exc.status_code, exc.detail)


@app.exception_handler(RequestValidationError)
async def validation(req, exc):
    return fail(422, "Check the email, code or document format.")


@app.exception_handler(IntegrityError)
async def conflict(req, exc):
    return fail(409, "Request already processed. Please retry.")


@app.exception_handler(SQLAlchemyError)
async def db_issue(req, exc):
    if getattr(getattr(exc, "orig", None), "sqlstate", None) == "53100":
        return JSONResponse({"quota": "PG_STORAGE"}, status_code=503)
    return fail(503, "Database unavailable. Try again later.")


@app.get("/health")
def health():
    return {
        "service": "resume-ranker-python",
        "version": 2,
        "commit": os.getenv("RENDER_GIT_COMMIT", "local"),
    }


app.include_router(auth.router, prefix="/api")
app.include_router(vault.router, prefix="/api")
