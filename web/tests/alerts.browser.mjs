import { chromium, expect } from "@playwright/test";
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || undefined,
});
try {
  const page = await browser.newPage({
    timezoneId: "Asia/Kolkata",
    viewport: { width: 390, height: 844 },
  });
  const alert = page.getByRole("alert");
  const click = (name) =>
    page.getByRole("button", { name, exact: true }).click();
  await page.route("**/api/profile", (route) =>
    route.fulfill({
      status: 503,
      contentType: "text/html",
      body: '<span>Error</span><span class="cf-error-code">1027</span>',
    }),
  );
  await page.goto("http://localhost:8787");
  await expect(alert).toContainText("Workers daily request limit");
  await expect(alert).toContainText("5:30");
  await expect(alert).toBeInViewport();
  await click("Dismiss limit notification");
  await expect(alert).toHaveCount(0);
  await click("New review");
  await page.getByLabel("Username", { exact: true }).fill("trial");
  await page
    .getByLabel("Password", { exact: true })
    .fill("Test-only passphrase");

  for (const [quota, phrase] of [
    ["D1_READ", "daily read"],
    ["D1_WRITE", "daily write"],
    ["D1_STORAGE", "storage limit"],
    ["PG_STORAGE", "storage limit"],
  ]) {
    await page.route(
      "**/api/otp/verify",
      (route) => route.fulfill({ status: 503, json: { quota } }),
      { times: 1 },
    );
    await page.getByLabel("Authenticator code", { exact: true }).fill("123456");
    await click("Sign in");
    await expect(alert).toContainText(phrase);
    await expect(alert).toBeInViewport();
    if (quota === "D1_STORAGE")
      await expect(alert).toContainText("no daily reset");
    await click("Dismiss limit notification");
  }
  await page.route("**/api/otp/verify", (route) =>
    route.fulfill({ status: 429, json: { error: "Too many attempts." } }),
  );
  await page.getByLabel("Authenticator code", { exact: true }).fill("123456");
  await click("Sign in");
  await expect(alert).toHaveText("Too many attempts.");
  await expect(page.locator(".quota-banner")).toHaveCount(0);
  console.log(
    "Mobile quota banners, local reset, dismissals and ordinary rate limiting verified.",
  );
} finally {
  await browser.close();
}
