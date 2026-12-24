import { d1Limit } from "../shared/quota.mjs";
import {
  generateRegistrationOptions,
  generateAuthenticationOptions,
  verifyRegistrationResponse,
  verifyAuthenticationResponse,
} from "@simplewebauthn/server";

const TTL = 8 * 3600;
const encoder = new TextEncoder();
const token = () => crypto.randomUUID() + crypto.randomUUID();
async function digest(value) {
  const bytes = new Uint8Array(
    await crypto.subtle.digest("SHA-256", encoder.encode(value)),
  );
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}
function response(data, status = 200, cookies = []) {
  const headers = new Headers({
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
  });
  for (const cookie of cookies) headers.append("Set-Cookie", cookie);
  return Response.json(data, { status, headers });
}
const fail = (error, status = 400) => response({ error }, status);
const invalid = () =>
  fail("Passkey verification failed or expired. Please try again.", 401);

async function readInput(req) {
  if (!req.body || Number(req.headers.get("Content-Length")) > 32768)
    return null;
  const input = new Uint8Array(32768);
  let n = 0;
  for await (const bytes of req.body) {
    if (n + bytes.length > input.length) return null;
    input.set(bytes, n);
    n += bytes.length;
  }
  try {
    return JSON.parse(new TextDecoder().decode(input.subarray(0, n)));
  } catch {
    return null;
  }
}
async function handle(req, env) {
  const url = new URL(req.url);
  if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(req);
  const dev = url.hostname === "localhost" && url.protocol === "http:";
  if (!dev && url.protocol !== "https:")
    return fail("HTTPS required. Locally, open http://localhost:8787.", 403);
  const prefix = dev ? "local-" : "__Host-";
  const cookie = (key, value, seconds) =>
    prefix +
    key +
    "=" +
    value +
    "; Path=/; HttpOnly; SameSite=Strict; Max-Age=" +
    seconds +
    (dev ? "" : "; Secure");
  const read = (key) =>
    (req.headers.get("Cookie") || "")
      .split(/;\s*/)
      .find((s) => s.startsWith(prefix + key + "="))
      ?.split("=")[1];
  const db = env.DB;
  const sql = (statement, ...args) => db.prepare(statement).bind(...args);
  const now = Math.floor(Date.now() / 1000);
  const signup = env.ALLOW_SIGNUP === "true";
  const path = url.pathname.slice(5);
  const sessionToken = read("rr-session");
  const sessionHash = sessionToken && (await digest(sessionToken));
  const profile = () =>
    sessionHash &&
    sql(
      "SELECT a.id, a.display_name, s.created FROM sessions s JOIN accounts a ON a.id=s.user_id WHERE s.token_hash=? AND s.expires>?",
      sessionHash,
      now,
    ).first();
  if (req.method === "GET" && path === "profile") {
    const user = await profile();
    return response(
      user
        ? {
            active: true,
            name: user.display_name,
            id: user.id,
            expires: user.created + TTL,
            signup,
          }
        : { active: false, signup },
    );
  }
  if (req.method !== "POST") return fail("Method not allowed.", 405);
  if (
    req.headers.get("Origin") !== url.origin ||
    req.headers.get("X-Workspace-Action") !== "account" ||
    req.headers.get("Content-Type")?.split(";")[0] !== "application/json"
  )
    return fail("Invalid request origin or headers.", 403);
  const clear = [cookie("rr-session", "", 0), cookie("rr-flow", "", 0)];
  if (path === "logout" || path === "delete") {
    if (path === "delete") {
      const user = await profile();
      if (!user || now - user.created > 300)
        return fail(
          "Sign out and sign in again before deleting your profile.",
          403,
        );
      await sql("DELETE FROM accounts WHERE id=?", user.id).run();
    } else if (sessionHash)
      await sql("DELETE FROM sessions WHERE token_hash=?", sessionHash).run();
    return response({ active: false, signup }, 200, clear);
  }
  const match = /^(register|login)\/(options|verify)$/.exec(path);
  if (!match) return fail("Unknown route.", 404);
  const [, flow, step] = match;
  const registration = flow === "register";
  if (registration && !signup) return fail("Registration is closed.", 403);
  const limit = await env.AUTH_LIMIT.limit({
    key: req.headers.get("CF-Connecting-IP") || "local",
  });
  if (!limit.success)
    return fail("Too many attempts. Wait a minute and retry.", 429);
  const body = await readInput(req);
  if (!body || typeof body !== "object") return fail("Invalid input.");
  if (step === "options") {
    const name =
      registration && typeof body.name === "string" ? body.name.trim() : "";
    if (
      registration &&
      (!name || name.length > 48 || /[\p{Cc}\p{Cf}]/u.test(name))
    )
      return fail("Enter a display name of 1–48 characters.");
    const userId = registration ? crypto.randomUUID() : null;
    const options = registration
      ? await generateRegistrationOptions({
          rpID: url.hostname,
          rpName: "Resume Ranker",
          userID: encoder.encode(userId),
          userName: name + "-" + userId.slice(0, 8),
          userDisplayName: name,
          timeout: 120000,
          authenticatorSelection: {
            residentKey: "required",
            userVerification: "required",
          },
          attestationType: "none",
          supportedAlgorithmIDs: [-7, -257],
        })
      : await generateAuthenticationOptions({
          rpID: url.hostname,
          userVerification: "required",
          timeout: 120000,
        });
    const nonce = token();
    await db.batch([
      sql(
        "DELETE FROM sessions WHERE token_hash IN (SELECT token_hash FROM sessions WHERE expires<=? LIMIT 100)",
        now,
      ),
      sql(
        "DELETE FROM challenges WHERE token_hash IN (SELECT token_hash FROM challenges WHERE expires<=? LIMIT 100)",
        now,
      ),
      sql(
        "INSERT INTO challenges VALUES (?,?,?,?,?,?,?)",
        await digest(nonce),
        flow,
        url.origin,
        options.challenge,
        userId,
        name,
        now + 180,
      ),
    ]);
    return response(options, 200, [cookie("rr-flow", nonce, 180)]);
  }
  const nonce = read("rr-flow");
  if (!nonce) return invalid();
  // Consume the challenge once even when verification fails.
  const pending = await sql(
    "DELETE FROM challenges WHERE token_hash=? AND flow=? AND origin=? AND expires>? RETURNING *",
    await digest(nonce),
    flow,
    url.origin,
    now,
  ).first();
  if (!pending || typeof body.id !== "string") return invalid();
  const expected = {
    response: body,
    expectedChallenge: pending.challenge,
    expectedOrigin: url.origin,
    expectedRPID: url.hostname,
    requireUserVerification: true,
  };
  let id = pending.user_id,
    name = pending.display_name;
  const writes = [];
  if (registration) {
    const result = await verifyRegistrationResponse({
      ...expected,
      supportedAlgorithmIDs: [-7, -257],
    }).catch(() => null);
    if (!result?.verified) return invalid();
    const key = result.registrationInfo.credential;
    writes.push(
      sql(
        "INSERT INTO accounts VALUES (?,?,?,?,?,?)",
        id,
        name,
        key.id,
        key.publicKey,
        key.counter,
        now,
      ),
    );
  } else {
    const user = await sql(
      "SELECT * FROM accounts WHERE credential_id=?",
      body.id,
    ).first();
    if (!user || body.response?.userHandle !== btoa(user.id).replace(/=+$/, ""))
      return invalid();
    const result = await verifyAuthenticationResponse({
      ...expected,
      credential: {
        id: user.credential_id,
        publicKey: new Uint8Array(user.public_key),
        counter: user.counter,
      },
    }).catch(() => null);
    if (!result?.verified) return invalid();
    id = user.id;
    name = user.display_name;
    writes.push(
      sql(
        "UPDATE accounts SET counter=MAX(counter,?) WHERE id=?",
        result.authenticationInfo.newCounter,
        id,
      ),
    );
  }
  if (sessionHash)
    writes.push(sql("DELETE FROM sessions WHERE token_hash=?", sessionHash));
  const next = token();
  writes.push(
    sql(
      "INSERT INTO sessions VALUES (?,?,?,?)",
      await digest(next),
      id,
      now,
      now + TTL,
    ),
  );
  await db.batch(writes);
  return response({ active: true, id, name, expires: now + TTL, signup }, 200, [
    cookie("rr-flow", "", 0),
    cookie("rr-session", next, TTL),
  ]);
}
export default {
  async fetch(request, env) {
    try {
      return await handle(request, env);
    } catch (error) {
      const quota = d1Limit(error);
      if (quota) return response({ quota }, 503);
      console.error("Account request failed", error?.name);
      return fail("Account service error. Please try again.", 503);
    }
  },
};
