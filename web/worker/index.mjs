// Thin same-origin gateway. All new authentication and records live in Python.
import { d1Limit } from "../shared/quota.mjs";
const problem = (error, status = 503) =>
  Response.json(
    { error },
    { status, headers: { "Cache-Control": "no-store" } },
  );
export default {
  async fetch(req, env) {
    const u = new URL(req.url);
    if (!u.pathname.startsWith("/api/")) return env.ASSETS.fetch(req);
    const local = u.origin === "http://localhost:8787";
    if (!local && (u.protocol !== "https:" || u.origin !== env.APP_ORIGIN))
      return problem("Unknown origin.", 403);
    if (
      !env.PYTHON_ORIGIN ||
      !env.EDGE_SECRET ||
      (!local && !env.PYTHON_ORIGIN.startsWith("https://"))
    )
      return problem("API configuration missing.");
    const ip = req.headers.get("CF-Connecting-IP") || "local";
    if (!["POST", "GET"].includes(req.method))
      return problem("Method not allowed.", 405);
    if (
      req.method === "POST" &&
      (req.headers.get("Origin") !== u.origin ||
        req.headers.get("X-Workspace-Action") !== "account" ||
        req.headers.get("Content-Type") !== "application/json")
    )
      return problem("Invalid request.", 403);
    if (req.method === "POST") {
      const length = Number(req.headers.get("content-length"));
      const cap =
        u.pathname === "/api/resumes"
          ? 13 * 1024 * 1024
          : u.pathname === "/api/ask"
            ? 524288
            : u.pathname === "/api/rank"
              ? 65536
              : 32768;
      if (!Number.isSafeInteger(length) || length < 1 || length > cap)
        return problem("Invalid request length.", 413);
      if (
        (u.pathname === "/api/resumes" ||
          u.pathname === "/api/ask" ||
          u.pathname === "/api/rank") &&
        !req.headers
          .get("cookie")
          ?.includes(local ? "local-rr2=" : "__Host-rr2=")
      )
        return problem("Sign in again.", 401);
    }
    const h = new Headers({ "X-RR-Edge": env.EDGE_SECRET, "X-RR-IP": ip });
    for (const name of [
      "Cookie",
      "Origin",
      "Content-Type",
      "X-Workspace-Action",
      "X-Review-Owner",
    ]) {
      if (req.headers.has(name)) h.set(name, req.headers.get(name));
    }
    try {
      if (/^\/api\/(otp|passkey)\//.test(u.pathname)) {
        if (!(await env.AUTH_LIMIT.limit({ key: ip })).success)
          return problem("Too many requests. Wait a minute.", 429);
      }
      const original =
        u.pathname === "/api/passkey/link" && req.method === "POST";
      let legacyId;
      if (original) {
        if (
          !Number(req.headers.get("content-length")) ||
          Number(req.headers.get("content-length")) > 32768
        )
          return problem("Invalid credential.", 400);
        const payload = await req.clone().json();
        const key = await env.DB.prepare(
          "SELECT id, credential_id, public_key, counter FROM accounts WHERE credential_id=?",
        )
          .bind(payload.credential?.id || "")
          .first();
        if (!key)
          return problem("This passkey is not available for linking.", 400);
        legacyId = key.id;
        h.set(
          "X-RR-Legacy",
          JSON.stringify({
            id: key.credential_id,
            public: btoa(
              String.fromCharCode(...new Uint8Array(key.public_key)),
            ),
            counter: key.counter,
          }),
        );
      }
      const dest = new URL(env.PYTHON_ORIGIN);
      dest.pathname = u.pathname;
      if (
        u.pathname === "/api/passkey/options" &&
        ["link", "remove"].includes(u.searchParams.get("mode"))
      )
        dest.search = "?mode=" + u.searchParams.get("mode");
      const upstream = await fetch(dest, {
        method: req.method,
        headers: h,
        body: req.body,
        redirect: "manual",
      });
      if (upstream.status >= 300 && upstream.status < 400)
        return problem("Unexpected API redirect.");
      if (original && upstream.ok) {
        await env.DB.prepare("DELETE FROM accounts WHERE id=?")
          .bind(legacyId)
          .run();
      }
      const headers = new Headers(upstream.headers);
      headers.set("Cache-Control", "no-store");
      return new Response(upstream.body, { status: upstream.status, headers });
    } catch (e) {
      const quota = d1Limit(e);
      if (quota)
        return Response.json(
          { quota },
          { status: 503, headers: { "Cache-Control": "no-store" } },
        );
      return problem("Account service unavailable. Retry shortly.");
    }
  },
};
