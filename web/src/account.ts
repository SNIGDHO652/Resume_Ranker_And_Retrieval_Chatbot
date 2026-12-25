import { readAccountResponse } from "../shared/quota.mjs";
import {
  startRegistration,
  startAuthentication,
} from "@simplewebauthn/browser";
export type Profile = {
  active: boolean;
  name?: string;
  id?: string;
  expires?: number;
  signup?: boolean;
  passkey?: boolean;
};
export async function api(path: string, body?: unknown, owner?: string) {
  const headers: Record<string, string> = {};
  if (body) {
    headers["Content-Type"] = "application/json";
    headers["X-Workspace-Action"] = "account";
  }
  if (owner) headers["X-Review-Owner"] = owner;
  const response = await fetch("/api/" + path, {
    method: body ? "POST" : "GET",
    cache: "no-store",
    credentials: "same-origin",
    headers,
    body: body ? JSON.stringify(body) : undefined,
  });
  return readAccountResponse(response);
}
export const profile = (): Promise<Profile> => api("profile");
export type Flow = "send" | "verify" | "logout" | "delete" | "enroll" | "link" | "remove";
export async function action(flow: Flow, phone: string, code: string) {
  if (flow === "send") return api("otp/request", { phone: phone.replace(/[\s()\-]/g, "") });
  if (flow === "verify") {
    const result = await api("otp/verify", { code });
    if (!result.passkeyRequired) return result;
    const credential = await startAuthentication({
      optionsJSON: result.options,
    });
    return api("otp/passkey", { credential });
  }
  if (flow === "enroll" || flow === "link" || flow === "remove") {
    const optionsJSON = await api("passkey/options?mode=" + flow, {});
    const credential =
      flow === "enroll"
        ? await startRegistration({ optionsJSON })
        : await startAuthentication({ optionsJSON });
    return api("passkey/" + flow, { credential });
  }
  return api(flow, {});
}
export function encodeFile(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(Error("Cannot read file."));
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.readAsDataURL(file);
  });
}
