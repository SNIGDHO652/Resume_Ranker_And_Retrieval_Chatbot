import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { prepare } from "../scripts/cloudflare.mjs";

const config = JSON.parse(
  readFileSync(new URL("../wrangler.json", import.meta.url)),
);
const env = {
  GITHUB_ACTIONS: "true",
  GITHUB_EVENT_NAME: "push",
  GITHUB_REF: "refs/heads/main",
  GITHUB_REPOSITORY_ID: "123456",
  CLOUDFLARE_ACCOUNT_ID: "a".repeat(32),
  CLOUDFLARE_API_TOKEN: "mock-only",
};
const db = {
  name: "resume-ranker-123456-db",
  uuid: "8b565cc2-4c62-4c24-9cd6-04191798f3d3",
};
const mock =
  (initial = [], log = []) =>
  async (url, options) => {
    log.push([url, options]);
    const reply = (result) => Response.json({ success: true, result });
    const { pathname, searchParams } = new URL(url);
    assert.equal(options.headers.Authorization, "Bearer mock-only");
    if (pathname.endsWith("/workers/subdomain"))
      return reply({ subdomain: "sample" });
    assert.ok(pathname.endsWith("/d1/database"));
    if (options.method === "GET") {
      assert.equal(searchParams.get("name"), db.name);
      return reply(initial);
    }
    assert.equal(options.method, "POST");
    assert.deepEqual(JSON.parse(options.body), {
      name: db.name,
      primary_location_hint: "apac",
    });
    return reply(db);
  };
test("Initial release creates a dedicated DB and leaves tracked files untouched", async () => {
  const calls = [];
  const before = JSON.stringify(config);
  const result = await prepare(
    config,
    env,
    mock([{ name: "other-db" }], calls),
  );
  assert.equal(result.created, true);
  assert.equal(calls.length, 3);
  assert.equal(result.config.d1_databases[0].database_id, db.uuid);
  assert.equal(result.url, "https://resume-ranker-123456.sample.workers.dev");
  assert.equal(JSON.stringify(config), before);
  assert.ok(!JSON.stringify(result).includes(env.CLOUDFLARE_API_TOKEN));
});
test("Later releases and manual deployments reuse the exact database", async () => {
  const calls = [];
  const result = await prepare(
    config,
    { ...env, GITHUB_EVENT_NAME: "workflow_dispatch" },
    mock([db], calls),
  );
  assert.equal(result.created, false);
  assert.equal(result.config.d1_databases[0].database_id, db.uuid);
  assert.equal(calls.length, 2);
});
test("Non-production events and missing secrets stop before any API call", async () => {
  const calls = [];
  for (const patch of [
    { GITHUB_EVENT_NAME: "pull_request" },
    { GITHUB_REF: "refs/heads/dev" },
    { CLOUDFLARE_API_TOKEN: "" },
    { CLOUDFLARE_ACCOUNT_ID: "invalid" },
    { GITHUB_ACTIONS: "false" },
  ])
    await assert.rejects(
      prepare(config, { ...env, ...patch }, mock([], calls)),
      /requires|secrets/,
    );
  assert.equal(calls.length, 0);
});
test("An API failure, invalid binding or duplicate name blocks publishing", async () => {
  await assert.rejects(
    prepare(config, env, async () =>
      Response.json({ success: false }, { status: 403 }),
    ),
    /403/,
  );
  await assert.rejects(
    prepare(config, env, mock([{ ...db, uuid: "bad" }])),
    /valid D1/,
  );
  await assert.rejects(prepare(config, env, mock([db, db])), /Multiple/);
});
