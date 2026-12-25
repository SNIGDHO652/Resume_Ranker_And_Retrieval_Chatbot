// Map only known provider errors to public identifiers. Never display the
// provider's HTML, query text or account identifiers in the workspace.
export function d1Limit(error) {
  for (let level = 0; error && level < 4; level++, error = error.cause) {
    const message =
      typeof error === "string" ? error : String(error.message || "");
    const match = /D1['’]s free tier daily row (read|write) limit/i.exec(
      message,
    );
    if (match)
      return match[1].toLowerCase() === "read" ? "D1_READ" : "D1_WRITE";
    if (
      /exceeded (?:D1['’]s maximum account storage limit|maximum DB size)/i.test(
        message,
      )
    )
      return "D1_STORAGE";
  }
  return null;
}

const labels = {
  PG_STORAGE: "Resume database storage limit reached",
  WORKERS_REQUESTS: "Cloudflare Workers daily request limit reached",
  D1_READ: "Cloudflare D1 daily read limit reached",
  D1_WRITE: "Cloudflare D1 daily write limit reached",
  D1_STORAGE: "Cloudflare D1 storage limit reached",
};

export class QuotaError extends Error {
  constructor(code, now = Date.now()) {
    super(labels[code]);
    this.code = code;
    this.resetAt = code.endsWith("_STORAGE")
      ? null
      : (Math.floor(now / 86400000) + 1) * 86400000;
  }
}

export function quotaAdvice(resetAt) {
  if (resetAt === null)
    return "New data cannot be saved. The site owner needs to free database space. Storage has no daily reset.";
  const local = new Intl.DateTimeFormat("en-US", {
    day: "numeric",
    month: "short",
    hour: "numeric",
    minute: "2-digit",
    timeZoneName: "short",
  }).format(resetAt);
  return (
    "Account features may be unavailable. Try again after " +
    local +
    " (midnight UTC)."
  );
}

export async function readAccountResponse(response) {
  const text = await response.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    /* Cloudflare can send HTML or plain text. */
  }
  if (!response.ok) {
    const code = data?.quota;
    if (typeof code === "string" && Object.hasOwn(labels, code))
      throw new QuotaError(code);
    // A blocked Worker never reaches our handler. Match the Cloudflare error
    // code rather than treating generic HTTP 429 / 5xx responses as quotas.
    const plain = text
      .replace(/<[^>]*>/g, " ")
      .replace(/\s+/g, " ")
      .trim();
    if (
      /\berror(?: code)?\s*[:#-]?\s*1027\b/i.test(plain) ||
      /class=["'][^"']*cf-error-code[^"']*["'][^>]*>\s*1027\s*</i.test(text) ||
      plain === "1027" ||
      data?.code === 1027 ||
      data?.errors?.[0]?.code === 1027
    )
      throw new QuotaError("WORKERS_REQUESTS");
    throw Error(
      typeof data?.error === "string"
        ? data.error
        : "Account service unavailable. Try again later.",
    );
  }
  if (!data || typeof data !== "object")
    throw Error("Account service unavailable. Try again later.");
  return data;
}
