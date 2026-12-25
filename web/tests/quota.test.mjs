import test from "node:test";
import assert from "node:assert/strict";
import worker from "../worker/index.mjs";
import {
  QuotaError,
  quotaAdvice,
  readAccountResponse,
} from "../shared/quota.mjs";

for (const [code, message] of [
  ["D1_READ", "Your account has exceeded D1's free tier daily row read limit."],
  [
    "D1_WRITE",
    "Your account has exceeded D1's free tier daily row write limit.",
  ],
  [
    "D1_STORAGE",
    "Your account has exceeded D1's maximum account storage limit, please contact Cloudflare to raise your limit",
  ],
  ["D1_STORAGE", "Exceeded maximum DB size."],
]) {
  test("Worker redacts and frontend identifies " + message, async () => {
    const DB = {
      prepare() {
        throw new Error("D1_ERROR: internal details", {
          cause: new Error(message),
        });
      },
    };
    const res = await worker.fetch(
      new Request("https://example.org/api/passkey/link", {
        method: "POST",
        body: "{}",
        headers: {
          Origin: "https://example.org",
          "X-Workspace-Action": "account",
          "Content-Type": "application/json",
          "content-length": "2",
        },
      }),
      {
        DB,
        APP_ORIGIN: "https://example.org",
        PYTHON_ORIGIN: "https://api.example.org",
        EDGE_SECRET: "mock",
        AUTH_LIMIT: { limit: () => ({ success: true }) },
      },
    );
    assert.equal(res.status, 503);
    assert.equal(res.headers.get("cache-control"), "no-store");
    assert.deepEqual(await res.clone().json(), { quota: code });
    await assert.rejects(
      readAccountResponse(res),
      (err) => err instanceof QuotaError && err.code === code,
    );
  });
}
test("Cloudflare 1027 HTML, JSON and plain text show a daily quota alert", async () => {
  for (const body of [
    '<span>Error</span><span class="cf-error-code">1027</span>',
    "error code: 1027",
    '{"errors":[{"code":1027}]}',
  ])
    await assert.rejects(
      readAccountResponse(new Response(body, { status: 503 })),
      (e) => e.code === "WORKERS_REQUESTS",
    );
});
test("Rate limits and unrelated outages stay distinct", async () => {
  for (const [body, status] of [
    ['{"error":"Too many attempts."}', 429],
    ["Bad gateway 1027 bytes", 502],
    ["Internal error", 500],
  ]) {
    await assert.rejects(
      readAccountResponse(new Response(body, { status })),
      (e) => !(e instanceof QuotaError),
    );
  }
});
test("Reset is the next UTC day even on year boundaries, except for storage", () => {
  const alert = new QuotaError("D1_WRITE", Date.parse("2026-12-31T23:59:51Z"));
  assert.equal(alert.resetAt, Date.parse("2027-01-01T00:00:00Z"));
  assert.match(quotaAdvice(alert.resetAt), /midnight UTC/);
  assert.match(
    quotaAdvice(new QuotaError("D1_STORAGE").resetAt),
    /no daily reset/,
  );
});
