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
  async function verifySms() {
    await page.getByLabel("Mobile number").fill("+1 202 555 0143");
    await btn("Send code").click();
    await expect(page.getByLabel("Verification code")).toBeVisible();
    await page
      .getByLabel("Verification code")
      .fill(readFileSync(process.env.TEST_SMS, "utf8"));
    await btn("Verify and continue").click();
  }
  await verifySms();
  await expect(btn("Rank resumes")).toBeVisible({ timeout: 10000 });
  const user = await profile();
  const peer = await context.newPage();
  await peer.goto(origin);
  await expect(peer.locator("button.account")).toContainText("•••• 0143");
  assert.equal(user.name, "•••• 0143");
  assert.ok(
    (await context.cookies()).some(
      (c) => c.name === "local-rr2" && c.httpOnly && c.sameSite === "Strict",
    ),
  );
  console.log("Verified SMS OTP and checked the session.");
  const pdfPage = await context.newPage();
  await pdfPage.setContent("<p>Python Docker</p>");
  const pdf = await pdfPage.pdf();
  await pdfPage.setContent("<h2>Experience</h2><p>Edited archival photographs.</p>");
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
        "Experience\nBuilt Python services using Docker for SAMPLE_ONLY_7421.",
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
  await verifySms();
  await expect(btn("Rank resumes")).toBeVisible();
  assert.equal((await profile()).id, user.id);
  await expect(page.locator(".record")).toHaveCount(2);
  const target = page.locator(".record").filter({hasText: "Portrait"});
  const download = page.waitForEvent("download");
  await target.locator("a").click();
  const attachment = await download;
  assert.deepEqual(readFileSync(await attachment.path()), resumePdf);
  page.once("dialog", (d) => d.accept());
  await target.locator("button").click();
  await expect(page.locator(".record")).toHaveCount(1);
  assert.equal((await context.request.get(attachment.url())).status(), 404);
  console.log("Verified PDF download byte equality, deletion and loss of access.");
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
  const before = requests.filter(([url]) => url.endsWith("/api/otp/passkey")).length;
  assert.equal(before, 1);
  await verifySms();
  await expect(btn("Rank resumes")).toBeVisible();
  assert.equal((await profile()).id, user.id);
  assert.equal(requests.filter(([url]) => url.endsWith("/api/otp/passkey")).length, before);
  console.log("Verified SMS-only login after passkey removal.");
  await page.keyboard.press("Escape");
  await btn("Settings").click();
  page.once("dialog", (d) => d.accept());
  await btn("Delete profile").click();
  await expect(btn("Sign up / Log in")).toBeVisible();
  assert.equal((await profile()).active, false);
  assert.deepEqual(errors, []);
  console.log("Verified sign-out, return login and profile deletion.");
} catch (e) {
  const p = browser.contexts()[0]?.pages()[0];
  if (p) console.error((await p.locator("body").innerText()).slice(-390));
  throw e;
} finally {
  await browser.close();
}
