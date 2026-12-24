const uuid = /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i;

export async function prepare(config, env, request = fetch) {
  const {
    GITHUB_ACTIONS,
    GITHUB_EVENT_NAME,
    GITHUB_REF,
    GITHUB_REPOSITORY_ID: id,
    CLOUDFLARE_ACCOUNT_ID: account,
    CLOUDFLARE_API_TOKEN: token,
  } = env;
  if (
    GITHUB_ACTIONS !== "true" ||
    GITHUB_REF !== "refs/heads/main" ||
    !["workflow_dispatch", "push"].includes(GITHUB_EVENT_NAME) ||
    !/^[1-9]\d{0,18}$/.test(id)
  )
    throw Error("Deployment requires a main-branch GitHub Actions run.");
  if (!/^[0-9a-f]{32}$/i.test(account || "") || !token?.trim())
    throw Error(
      "Check the CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN secrets in GitHub Actions.",
    );
  if (
    config.d1_databases?.length !== 1 ||
    config.d1_databases[0].binding !== "DB"
  )
    throw Error("Expected one D1 binding called DB.");
  const worker = "resume-ranker-" + id;
  const dbName = worker + "-db";
  const api = async (path, body) => {
    const response = await request(
      "https://api.cloudflare.com/client/v4/accounts/" + account + path,
      {
        method: body ? "POST" : "GET",
        redirect: "error",
        signal: AbortSignal.timeout(30000),
        headers: {
          Authorization: "Bearer " + token,
          "Content-Type": "application/json",
        },
        body: body ? JSON.stringify(body) : undefined,
      },
    );
    const data = await response.json().catch(() => null);
    if (!response.ok || !data?.success) {
      if (data?.errors?.[0]?.code === 10007)
        throw Error(
          "Set up your workers.dev subdomain in Cloudflare Workers & Pages, then run the workflow again.",
        );
      throw Error(
        "Cloudflare request failed for " +
          path.split("?")[0] +
          " (HTTP " +
          response.status +
          "). Check the account, token permissions and limits.",
      );
    }
    return data;
  };
  const { result: hostname } = await api("/workers/subdomain");
  if (!/^[a-z0-9-]{1,63}$/.test(hostname?.subdomain || ""))
    throw Error(
      "Choose a workers.dev subdomain in Cloudflare Workers & Pages first.",
    );
  const matches = await api("/d1/database?name=" + encodeURIComponent(dbName));
  if (
    !Array.isArray(matches.result) ||
    (matches.result_info?.total_pages ?? 1) > 1
  )
    throw Error("Unable to confirm the D1 database list. No database created.");
  const exact = matches.result.filter((d) => d.name === dbName);
  if (exact.length > 1)
    throw Error("Multiple D1 matches. Check the database name.");
  const db =
    exact[0] ??
    (await api("/d1/database", { name: dbName, primary_location_hint: "apac" }))
      .result;
  if (
    db?.name !== dbName ||
    !uuid.test(db.uuid) ||
    db.uuid.replaceAll("-", "") === "0".repeat(32)
  )
    throw Error("Cloudflare did not return a valid D1 binding.");
  const bound = structuredClone(config);
  bound.name = worker;
  bound.d1_databases[0].database_name = dbName;
  bound.d1_databases[0].database_id = db.uuid;
  return {
    config: bound,
    url: "https://" + worker + "." + hostname.subdomain + ".workers.dev",
    created: !exact.length,
  };
}
