"""GitHub-only delivery. No provider credentials in build artifacts or Git."""

import json, os, re, ssl, subprocess, sys, tempfile, time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, HTTPRedirectHandler, HTTPSHandler
from urllib.parse import urlsplit, parse_qsl, urlencode
from uuid import UUID

WEB = Path(__file__).resolve().parents[1] / "web"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def call(url, method="GET", headers=None, payload=None, *, html=False):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(
        url,
        method=method,
        data=data,
        headers={
            "User-Agent": "ResumeRanker-Deploy/1.0",
            "Accept": "text/html" if html else "application/json",
            **({"Content-Type": "application/json"} if data is not None else {}),
            **(headers or {}),
        },
    )
    try:
        opener = build_opener(
            NoRedirect, HTTPSHandler(context=ssl.create_default_context())
        )
        with opener.open(req, timeout=20) as res:
            if urlsplit(url).hostname == "api.render.com":
                return {}
            raw = res.read(1024 * 1024)
            if html:
                if res.headers.get_content_type() != "text/html":
                    raise RuntimeError("Expected an HTML page.")
                return {"homepage": b"Resume Ranker" in raw}
            if not raw:
                return {}
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise RuntimeError("Expected a JSON object.")
            return result
    except HTTPError as exc:
        raise RuntimeError(f"{urlsplit(url).hostname} returned HTTP {exc.code}.") from None
    except ValueError:
        raise RuntimeError("Invalid JSON response.") from None
    except (URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"Connection failed ({type(reason).__name__}).") from None


def check(env):
    if (
        env.get("GITHUB_ACTIONS") != "true"
        or env.get("GITHUB_REF") != "refs/heads/main"
        or env.get("GITHUB_EVENT_NAME") not in ("push", "workflow_dispatch")
    ):
        raise RuntimeError("Requires main on GitHub Actions.")
    if not re.fullmatch(r"[1-9]\d{0,18}", env.get("GITHUB_REPOSITORY_ID", "")):
        raise RuntimeError("Missing repository ID.")
    if not re.fullmatch(
        r"[a-f0-9]{32}", env.get("CLOUDFLARE_ACCOUNT_ID", ""), re.I
    ) or not env.get("CLOUDFLARE_API_TOKEN"):
        raise RuntimeError("Check Cloudflare Actions secrets.")
    if not re.fullmatch(
        r"https://[a-z0-9-]+\.onrender\.com", env.get("PYTHON_ORIGIN", "")
    ):
        raise RuntimeError(
            "Set PYTHON_ORIGIN to the HTTPS Render service origin without a trailing slash."
        )
    if not re.fullmatch(r"[0-9a-f]{64}", env.get("EDGE_SECRET", "")):
        raise RuntimeError(
            "Set EDGE_SECRET to the same random 64 lowercase hex characters on Render and GitHub."
        )
    if not re.fullmatch(r"[a-f0-9]{40}", env.get("GITHUB_SHA", "")):
        raise RuntimeError("Missing GitHub SHA.")
    hook = urlsplit(env.get("RENDER_DEPLOY_HOOK", ""))
    if (
        hook.scheme != "https"
        or hook.netloc != "api.render.com"
        or not hook.path.startswith("/deploy/")
        or not hook.query
    ):
        raise RuntimeError("Set RENDER_DEPLOY_HOOK in GitHub.")
    return hook


def configure(env, api):
    name = "resume-ranker-" + env["GITHUB_REPOSITORY_ID"]
    dbname = name + "-db"
    subdomain = api("/workers/subdomain")["result"]["subdomain"]
    if not re.fullmatch("[a-z0-9-]{1,63}", subdomain):
        raise RuntimeError("Configure a workers.dev subdomain.")
    response = api("/d1/database?name=" + dbname)
    if (
        not isinstance(response.get("result"), list)
        or (response.get("result_info") or {}).get("total_pages", 1) > 1
    ):
        raise RuntimeError("Ambiguous D1 response.")
    matches = [v for v in response["result"] if v.get("name") == dbname]
    if len(matches) > 1:
        raise RuntimeError("Ambiguous database.")
    db = (
        matches[0]
        if matches
        else api("/d1/database", {"name": dbname, "primary_location_hint": "apac"})[
            "result"
        ]
    )
    if db["name"] != dbname or not UUID(db["uuid"]).int:
        raise RuntimeError("Invalid D1 binding.")
    config = json.loads((WEB / "wrangler.json").read_text())
    config["name"] = name
    config["vars"] = {
        "APP_ORIGIN": "https://" + name + "." + subdomain + ".workers.dev",
        "PYTHON_ORIGIN": env["PYTHON_ORIGIN"],
    }
    config["d1_databases"][0].update(database_id=db["uuid"], database_name=dbname)
    return config


def wait_ready(label, fn, tries, seconds):
    # Only print controlled messages. Never expose headers, bodies or hook URLs.
    for attempt in range(1, tries + 1):
        try:
            fn()
        except RuntimeError as exc:
            message = f"{label} [{attempt}/{tries}]: {exc}"
            if attempt == tries:
                raise RuntimeError(message) from None
            print(message, flush=True)
            time.sleep(seconds)
        else:
            print(f"{label} passed.", flush=True)
            return


def verify_public(origin):
    def profile():
        result = call(origin + "/api/profile")
        if result.get("origin") != origin:
            raise RuntimeError("Missing or incorrect profile origin.")
        if result.get("active") is not False:
            raise RuntimeError("Expected an anonymous profile.")

    def homepage():
        if not call(origin + "/", html=True).get("homepage"):
            raise RuntimeError("Missing Resume Ranker in HTML.")

    wait_ready("Cloudflare GET /api/profile", profile, 20, 6)
    wait_ready("Cloudflare GET /", homepage, 20, 6)


def publish():
    env = os.environ
    hook = check(env)

    def api(path, body=None):
        data = call(
            "https://api.cloudflare.com/client/v4/accounts/"
            + env["CLOUDFLARE_ACCOUNT_ID"]
            + path,
            "POST" if body else "GET",
            {"Authorization": "Bearer " + env["CLOUDFLARE_API_TOKEN"]},
            body,
        )
        if not data.get("success"):
            raise RuntimeError("Cloudflare request failed.")
        return data

    config = configure(env, api)
    origin = config["vars"]["APP_ORIGIN"]
    host = env["PYTHON_ORIGIN"]

    def ready():
        health = call(host + "/health")
        if health.get("commit") != env["GITHUB_SHA"] or health.get("version") != 2:
            raise RuntimeError("Waiting for the expected commit and API version.")

    def api_profile():
        result = call(host + "/api/profile", headers={"X-RR-Edge": env["EDGE_SECRET"]})
        if result.get("active") is not False or result.get("origin") != origin:
            raise RuntimeError("Expected anonymous profile with the Worker origin.")

    params = dict(parse_qsl(hook.query))
    params["ref"] = env["GITHUB_SHA"]
    print("Publishing the matching API commit to Render.", flush=True)
    call(hook._replace(query=urlencode(params)).geturl(), "POST")
    wait_ready("Render GET /health", ready, 80, 8)
    wait_ready("Render GET /api/profile", api_profile, 10, 6)
    file = WEB / "wrangler.github.json"
    with tempfile.TemporaryDirectory() as tmp:
        secret_path = Path(tmp) / "secret.json"
        secret_path.write_text(json.dumps({"EDGE_SECRET": env["EDGE_SECRET"]}))
        with file.open("x") as fp:
            json.dump(config, fp)
        try:
            safe = {
                k: env[k]
                for k in (
                    "PATH",
                    "HOME",
                    "CLOUDFLARE_ACCOUNT_ID",
                    "CLOUDFLARE_API_TOKEN",
                    "CI",
                    "WRANGLER_SEND_METRICS",
                )
                if k in env
            }

            def wrangler(*args):
                subprocess.run(
                    [
                        "node",
                        "node_modules/wrangler/bin/wrangler.js",
                        *args,
                        "--config",
                        file.name,
                    ],
                    check=True,
                    cwd=WEB,
                    env=safe,
                )

            wrangler("d1", "migrations", "apply", "DB", "--remote")
            wrangler("deploy", "--secrets-file", str(secret_path))
        finally:
            file.unlink(missing_ok=True)
    verify_public(origin)
    with open(env["GITHUB_STEP_SUMMARY"], "a") as fp:
        fp.write(f"## Resume Ranker\n\n[Open the app]({origin})\n")
    print("Verified the public gateway at", origin)


if __name__ == "__main__":
    try:
        publish()
    except RuntimeError as error:
        sys.exit(str(error))

