import pytest
from ops.deploy import check, configure

env = dict(
    GITHUB_REPOSITORY_ID="123",
    GITHUB_REF="refs/heads/main",
    GITHUB_EVENT_NAME="push",
    GITHUB_ACTIONS="true",
    GITHUB_SHA="a" * 40,
    CLOUDFLARE_ACCOUNT_ID="b" * 32,
    CLOUDFLARE_API_TOKEN="fixture",
    PYTHON_ORIGIN="https://example.onrender.com",
    EDGE_SECRET="a" * 64,
    RENDER_DEPLOY_HOOK="https://api.render.com/deploy/srv-example?key=fixture",
)


@pytest.mark.parametrize(
    "change",
    [
        {"GITHUB_EVENT_NAME": "pull_request"},
        {"GITHUB_REF": "refs/heads/dev"},
        {"GITHUB_ACTIONS": "false"},
        {"EDGE_SECRET": ""},
        {"CLOUDFLARE_API_TOKEN": ""},
        {"CLOUDFLARE_ACCOUNT_ID": "bad"},
        {"RENDER_DEPLOY_HOOK": "https://example.invalid"},
        {"PYTHON_ORIGIN": "https://example.invalid"},
    ],
)
def test_refuse(change):
    with pytest.raises(RuntimeError):
        check({**env, **change})


@pytest.mark.parametrize("new", [True, False])
def test_provision(new):
    assert check(env).hostname == "api.render.com"
    db = {
        "uuid": "8b565cc2-4c62-4c24-9cd6-04191798f3d3",
        "name": "resume-ranker-123-db",
    }
    writes = []

    def api(path, body=None):
        if path == "/workers/subdomain":
            return {"result": {"subdomain": "sample"}}
        if body:
            assert body["name"] == db["name"]
            writes.append(body)
            return {"result": db}
        return {"result": [] if new else [db]}

    conf = configure(env, api)
    assert len(writes) == int(new)
    assert conf["vars"]["APP_ORIGIN"] == "https://resume-ranker-123.sample.workers.dev"
    assert conf["d1_databases"][0]["database_id"] == db["uuid"]
    assert "fixture" not in str(conf)
