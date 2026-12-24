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
};
async function api(path: string, body?: unknown) {
  const res = await fetch("/api/" + path, {
    method: body ? "POST" : "GET",
    cache: "no-store",
    credentials: "same-origin",
    headers: body
      ? { "Content-Type": "application/json", "X-Workspace-Action": "account" }
      : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  return readAccountResponse(res);
}
export const profile = (): Promise<Profile> => api("profile");
export async function action(
  flow: "login" | "register" | "logout" | "delete",
  name: string,
): Promise<Profile> {
  if (flow === "logout" || flow === "delete") return api(flow, {});
  if (!window.PublicKeyCredential || !window.isSecureContext)
    throw Error("Use a passkey-enabled browser on HTTPS or localhost.");
  const optionsJSON = await api(
    flow + "/options",
    flow === "register" ? { name } : {},
  );
  let proof;
  try {
    proof =
      flow === "register"
        ? await startRegistration({ optionsJSON })
        : await startAuthentication({ optionsJSON });
  } catch {
    throw Error(
      "Passkey request cancelled or unavailable. Check your device lock and try again.",
    );
  }
  return api(flow + "/verify", proof);
}
