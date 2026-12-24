import { setTimeout as wait } from "node:timers/promises";
const url = process.env.APP_URL;
if (!/^https:\/\/resume-ranker-\d+\.[a-z0-9-]+\.workers\.dev$/.test(url || ""))
  throw Error("Invalid Worker URL.");
for (let attempt = 1; attempt <= 8; attempt++) {
  try {
    const fetchPage = (path) =>
      fetch(url + path, {
        cache: "no-store",
        redirect: "error",
        signal: AbortSignal.timeout(8000),
      });
    const [page, profile] = await Promise.all([
      fetchPage("/"),
      fetchPage("/api/profile"),
    ]);
    if (
      page.ok &&
      profile.ok &&
      (await page.text()).includes("Resume Ranker") &&
      (await profile.json()).active === false
    ) {
      console.log("Verified homepage and anonymous account API at " + url);
      process.exit(0);
    }
  } catch {
    /* A first deployment may take time to propagate. */
  }
  if (attempt < 8) await wait(6000);
}
throw Error(
  "Deploy completed but public checks failed. Check " +
    url +
    " and the Worker logs before retrying.",
);
