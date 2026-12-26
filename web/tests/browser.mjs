import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { chromium, expect } from "@playwright/test";
import assert from "node:assert/strict";

const origin = "http://localhost:8787";
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || undefined,
});
try {
  const context = await browser.newContext();
  const page = await context.newPage();
  const cdp = await context.newCDPSession(page);
  await cdp.send("WebAuthn.enable");
  await cdp.send("WebAuthn.addVirtualAuthenticator", {
    options: {
      protocol: "ctap2",
      transport: "internal",
      hasResidentKey: true,
      hasUserVerification: true,
      isUserVerified: true,
      automaticPresenceSimulation: true,
    },
  });
  const errors = [],
    requests = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") console.error(m.text().slice(0, 180));
  });
  context.on("request", (req) => requests.push([req.url(), req.postData()]));
  page.on("response", async (res) => {
    if (res.url().includes("/api/") && res.status() >= 400)
      console.error(res.status(), await res.text());
  });
  page.setDefaultTimeout(12000);
  const btn = (name) => page.getByRole("button", { name, exact: true });
  const profile = async () =>
    (await context.request.get(origin + "/api/profile")).json();
  const initial = await page.goto(origin);
  assert.ok(
    initial
      .headers()
      ["content-security-policy"]?.includes("frame-ancestors 'none'"),
  );
  assert.equal((await profile()).active, false);
  assert.equal(
    (await context.request.post(origin + "/api/delete", { data: {} })).status(),
    403,
  );
  await btn("New review").click();
  const password = "Sample passphrase for browser tests";
  const code = (secret, offset = 0) =>
    execFileSync(
      "python",
      [
        "-c",
        "import sys,time,pyotp;print(pyotp.TOTP(sys.stdin.read()).at(int(time.time())+int(sys.argv[1])))",
        String(offset),
      ],
      { input: secret, encoding: "utf8" },
    ).trim();
  async function credentials() {
    await page.getByLabel("Username", { exact: true }).fill("reviewer");
    await page.getByLabel("Password", { exact: true }).fill(password);
  }
  async function pair(replace = false) {
    await page.locator("summary").click();
    const seed = await page.locator(".manual-key").innerText();
    assert.equal(
      await page.locator("img.pairing").evaluate((img) => img.naturalWidth > 0),
      true,
    );
    await btn("Continue").click();
    await expect(page.locator(".backups code")).toHaveCount(8);
    const recovery = await page.locator(".backups code").first().innerText();
    await page.getByLabel("I saved my recovery codes").check();
    await page
      .getByLabel("Authenticator code", { exact: true })
      .fill(code(seed));
    await page
      .getByRole("dialog")
      .getByRole("button", {
        name: replace ? "Replace authenticator" : "Finish sign-up",
        exact: true,
      })
      .click();
    return { seed, recovery };
  }
  await btn("Create account").click();
  await credentials();
  await btn("Set up authenticator").click();
  const { seed, recovery } = await pair();
  await expect(btn("Rank resumes")).toBeVisible({ timeout: 10000 });
  const user = await profile();
  const peer = await context.newPage();
  await peer.goto(origin);
  await expect(peer.locator("button.account")).toContainText("reviewer");
  assert.equal(user.name, "reviewer");
  assert.ok(
    (await context.cookies()).some(
      (c) => c.name === "local-rr2" && c.httpOnly && c.sameSite === "Strict",
    ),
  );
  console.log("Verified authenticator setup and checked the session.");
  const pdfPage = await context.newPage();
  await pdfPage.setContent("<p>Python Docker</p>");
  const pdf = await pdfPage.pdf();
  await pdfPage.setContent(
    "<h2>Experience</h2><p>Edited archival photographs.</p>",
  );
  const resumePdf = await pdfPage.pdf();
  await pdfPage.close();
  await page
    .locator('input[accept=".pdf,.txt"]:not([multiple])')
    .setInputFiles({
      name: "Requirements.pdf",
      mimeType: "application/pdf",
      buffer: pdf,
    });
  await expect(page.locator("textarea")).toHaveValue(/Python Docker/);
  await page.locator("input[multiple]").setInputFiles([
    {
      name: "TestCandidate.txt",
      mimeType: "text/plain",
      buffer: Buffer.from(
        "Asha Rao\nJob designation: Platform Engineer\nExperience\nPlatform Engineer at Orchid Labs | Jan 2020 - Dec 2022\nEngineer at North Inc | Jun 2022 - Dec 2023\nBuilt Python services using Docker for SAMPLE_ONLY_7421.\nKey Projects: Designed a metrics service.\nAwards: Won the engineering prize.\nTechnical Skills: Python, Docker\nEducation: B.Tech",
      ),
    },
    { name: "Portrait.pdf", mimeType: "application/pdf", buffer: resumePdf },
  ]);
  await btn("Save and rank").click();
  await expect(
    page.getByText("TestCandidate · 1", { exact: true }).first(),
  ).toBeVisible({ timeout: 60000 });
  const runtime = await page.locator(".engine").first().innerText();
  assert.match(runtime, /WASM|WebGPU/);
  await btn("Re-run with MiniLM").click();
  await expect(page.locator("header button.primary")).toBeEnabled();
  await btn("Ask resumes").click();
  await page.getByLabel("Question").fill("Who used Docker?");
  await btn("Ask").click();
  await expect(page.locator("blockquote").first()).toContainText(
    "SAMPLE_ONLY_7421",
  );
  await expect(page.getByText(/LangGraph/)).toBeVisible();
  await btn("Performance").click();
  await expect(page.getByText("2 runs", { exact: false })).toHaveCount(1);
  await expect(page.getByText("1 run", { exact: false })).toHaveCount(1);
  await expect(
    page.getByText("New embeddings").locator("..").locator("strong"),
  ).toHaveText("0");

  assert.ok(
    requests.some(
      ([url, body]) =>
        url.endsWith("/api/resumes") && body?.includes("SAMPLE_ONLY_7421"),
    ),
  );
  assert.ok(requests.some(([url]) => url.endsWith("/api/ask")));
  assert.ok(
    requests.every(
      ([url]) => url.startsWith(origin + "/") || url.startsWith("blob:"),
    ),
  );
  console.log(
    "Verified encrypted storage workflow, scoring, Q&A, and cache reuse on",
    runtime,
  );
  await btn("Ask resumes").click();
  await page
    .getByLabel("Question", { exact: true })
    .fill("How much experience does Asha have?");
  await btn("Ask").click();
  await expect(page.locator(".answer-copy").first()).toContainText(
    "4 years of documented",
  );
  await page
    .getByLabel("Question", { exact: true })
    .fill("What are her achievements?");
  await btn("Ask").click();
  await expect(page.locator(".answer-copy").first()).toContainText(
    /engineering prize/i,
  );
  await btn("ATS test").click();
  await expect(page.getByLabel("Resume to test")).toBeVisible();
  await expect(page.locator(".atsSummary")).toContainText("Platform Engineer");
  await expect(page.locator(".atsSummary")).toContainText("4 years");
  await expect(page.getByText("Semantic fit", { exact: true })).toBeVisible();
  await page
    .locator(".sourceGroup summary")
    .filter({ hasText: "Projects" })
    .click();
  await expect(page.locator(".ats blockquote:visible").first()).toContainText(
    "metrics service",
  );
  await page.getByLabel("Resume to test").selectOption({ index: 1 });
  await expect(page.locator(".ats")).not.toContainText("Orchid Labs");
  console.log(
    "Verified ATS, document isolation, overlap calculation and follow-up.",
  );
  await btn("Settings").click();
  await expect(page.getByText(/Passkeys are optional/)).toBeVisible();
  await btn("Add passkey").click();
  await expect(page.getByText(/passkey required at login/i)).toBeVisible();
  await btn("Sign out").click();
  await expect(btn("Sign up / Log in")).toBeVisible();
  assert.equal((await profile()).active, false);
  await expect(page.getByText("TestCandidate · 1")).toHaveCount(0);
  await expect(peer.locator("button.account")).toContainText("Sign up");
  await peer.close();
  await btn("Sign up / Log in").click();
  await credentials();
  await page
    .getByLabel("Authenticator code", { exact: true })
    .fill(code(seed, 30));
  await btn("Sign in").click();
  await expect(btn("Rank resumes")).toBeVisible();
  assert.equal((await profile()).id, user.id);
  await expect(page.locator(".record")).toHaveCount(2);
  const target = page.locator(".record").filter({ hasText: "Portrait" });
  const download = page.waitForEvent("download");
  await target.locator("a").click();
  const attachment = await download;
  assert.deepEqual(readFileSync(await attachment.path()), resumePdf);
  page.once("dialog", (d) => d.accept());
  await target.locator("button").click();
  await expect(page.locator(".record")).toHaveCount(1);
  assert.equal((await context.request.get(attachment.url())).status(), 404);
  console.log(
    "Verified PDF download byte equality, deletion and loss of access.",
  );
  await page.locator(".record input").check();
  await page.locator("textarea").fill("Python");
  await btn("Rank resumes").click();
  await expect(
    page.getByText("TestCandidate · 1", { exact: true }).first(),
  ).toBeVisible({ timeout: 60000 });
  await btn("Settings").click();
  page.once("dialog", (d) => d.accept());
  await btn("Turn off passkey").click();
  await expect(btn("Add passkey")).toBeVisible();
  assert.equal((await profile()).passkey, false);
  await btn("Sign out").click();
  await btn("Sign up / Log in").click();
  const before = requests.filter(([url]) =>
    url.endsWith("/api/otp/passkey"),
  ).length;
  assert.equal(before, 1);
  await credentials();
  await btn("Use recovery code").click();
  await page.getByLabel("Recovery code", { exact: true }).fill(recovery);
  await btn("Sign in").click();
  await expect(btn("Replace authenticator")).toBeVisible();
  assert.equal((await profile()).id, user.id);
  assert.equal(
    requests.filter(([url]) => url.endsWith("/api/otp/passkey")).length,
    before,
  );
  await btn("Replace authenticator").click();
  await page.getByLabel("Password", { exact: true }).fill(password);
  await btn("Set up new device").click();
  await pair(true);
  await expect(page.getByRole("dialog")).toHaveCount(0);
  console.log("Verified single-use recovery and authenticator replacement.");
  page.once("dialog", (d) => d.accept());
  await btn("Delete profile").click();
  await expect(btn("Sign up / Log in")).toBeVisible();
  assert.equal((await profile()).active, false);
  assert.deepEqual(errors, []);
  console.log("Verified sign-out, return login and profile deletion.");
} catch (e) {
  throw e;
} finally {
  await browser.close();
}
