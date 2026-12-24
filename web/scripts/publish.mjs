import { prepare } from "./cloudflare.mjs";
import { readFileSync, writeFileSync, appendFileSync, rmSync } from "node:fs";
import { execFileSync } from "node:child_process";

const base = JSON.parse(readFileSync("wrangler.json", "utf8"));
const { config, url, created } = await prepare(base, process.env);
const file = "wrangler.github.json";
const wrangler = (...args) =>
  execFileSync(
    process.execPath,
    ["node_modules/wrangler/bin/wrangler.js", ...args, "--config", file],
    { stdio: "inherit" },
  );
console.log(
  created
    ? "Created the project's D1 database."
    : "Reusing the project's D1 database.",
);
writeFileSync(file, JSON.stringify(config), { flag: "wx", mode: 0o600 });
try {
  wrangler("d1", "migrations", "apply", "DB", "--remote");
  wrangler("deploy");
} finally {
  rmSync(file, { force: true });
}
appendFileSync(process.env.GITHUB_OUTPUT, "url=" + url + "\n");
appendFileSync(
  process.env.GITHUB_STEP_SUMMARY,
  "## Resume Ranker\n\n[Open the deployed app](" +
    url +
    ")\n\nD1 database `" +
    config.d1_databases[0].database_name +
    "`\n",
);
