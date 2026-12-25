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


def call(url, method="GET", headers=None, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(
        url,
        method=method,
        data=data,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            **(headers or {}),
        },
    )
    try:
        opener = build_opener(
            NoRedirect, HTTPSHandler(context=ssl.create_default_context())
        )
        with opener.open(req, timeout=20) as res:
            if res.status == 204 or urlsplit(url).hostname == "api.render.com":
                return {}
            raw = res.read(1024 * 1024)
            if res.headers.get_content_type() == "text/html" and url.endswith("/"):
                return {"homepage": b"Resume Ranker" in raw}
            return json.loads(raw) if raw else {}
    except HTTPError as exc:
        raise RuntimeError(
            f"{urlsplit(url).hostname} responded HTTP {exc.code}. Verify credentials and permissions."
        ) from None
    except (ValueError, TimeoutError, URLError, OSError):
        raise RuntimeError(f"Could not verify {urlsplit(url).hostname}.") from None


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


def wait_ready(fn, tries, seconds):
    for i in range(tries):
        try:
            if fn():
                return
        except RuntimeError:
            pass
        if i + 1 < tries:
            time.sleep(seconds)
    raise RuntimeError(
        "Readiness check failed. Check the service release, origin and shared secret."
    )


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
            return False
        result = call(host + "/api/profile", headers={"X-RR-Edge": env["EDGE_SECRET"]})
        return result.get("active") is False and result.get("origin") == origin

    params = dict(parse_qsl(hook.query))
    params["ref"] = env["GITHUB_SHA"]
    print("Publishing the matching API commit to Render.", flush=True)
    call(hook._replace(query=urlencode(params)).geturl(), "POST")
    wait_ready(ready, 80, 8)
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
    with open(env["GITHUB_STEP_SUMMARY"], "a") as fp:
        fp.write(f"## Resume Ranker\n\n[Open the app]({origin})\n")
    wait_ready(
        lambda: (
            call(origin + "/api/profile").get("origin") == origin
            and call(origin + "/").get("homepage")
        ),
        10,
        6,
    )
    print("Verified the public gateway at", origin)


if __name__ == "__main__":
    try:
        publish()
    except RuntimeError as error:
        sys.exit(str(error))
