import { useState, useEffect, useRef } from "react";
import { Check, Download, ShieldCheck } from "lucide-react";
import { api, action, type Profile } from "./account";

type Setup = { key: string; qr: string; recovery: string[] };
type Mode = "signup" | "login" | "replace" | "pair" | "confirm";

export default function Access({
  signup,
  replace,
  pending,
  lock,
  success,
  report,
  clear,
}: {
  signup: boolean;
  replace: boolean;
  pending: boolean;
  lock: (busy: boolean) => void;
  success: (p: Profile, recovered: boolean) => void;
  report: (err: unknown) => void;
  clear: () => void;
}) {
  const [mode, setMode] = useState<Mode>(replace ? "replace" : "login");
  const [setup, setSetup] = useState<Setup | null>(null);
  const [backup, setBackup] = useState(false);
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [code, setCode] = useState("");
  const [saved, setSaved] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (heading.current) heading.current.closest(".dialog")?.scrollTo(0, 0);
  }, [mode]);
  useEffect(() => {
    if (!setup) return;
    const t = setTimeout(() => {
      setSetup(null);
      setSaved(false);
      setCode("");
      setMode(replace ? "replace" : "signup");
      report(
        new Error(
          "Setup expired. Start again and remove the unfinished entry from your authenticator.",
        ),
      );
    }, 600000);
    return () => clearTimeout(t);
  }, [setup]);
  function switchTo(next: Mode) {
    clear();
    setCode("");
    setBackup(false);
    setPassword("");
    setSaved(false);
    setSetup(null);
    setMode(next);
  }
  function download() {
    if (!setup) return;
    const file = new Blob(
      [
        "Resume Ranker · single-use recovery codes\nStore privately, separately from your password.\n\n" +
          setup.recovery.join("\n") +
          "\n",
      ],
      { type: "text/plain" },
    );
    const link = document.createElement("a");
    link.href = URL.createObjectURL(file);
    link.download = "resume-ranker-recovery.txt";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  async function submit() {
    if (pending) return;
    clear();
    if (mode === "pair") {
      setMode("confirm");
      return;
    }
    lock(true);
    try {
      if (mode === "login") {
        const result = await action("verify", {
          username: name,
          password,
          code,
        });
        success(result, backup);
      } else if (mode === "confirm") {
        const result = await api("otp/confirm", { code });
        setSetup(null);
        success(result, false);
      } else {
        const result = await api(
          mode === "replace" ? "otp/replace" : "otp/setup",
          mode === "replace" ? { password } : { username: name, password },
        );
        setSetup(result);
        setPassword("");
        setMode("pair");
      }
    } catch (e) {
      setCode("");
      report(e);
    } finally {
      lock(false);
    }
  }
  const labels = {
    login: "Sign in",
    signup: "Create account",
    replace: "Replace authenticator",
    pair: "Connect your authenticator",
    confirm: "Save your recovery codes",
  };
  const actions = {
    login: "Sign in",
    signup: "Set up authenticator",
    replace: "Set up new device",
    pair: "Continue",
    confirm: replace ? "Replace authenticator" : "Finish sign-up",
  };
  return (
    <div className="access">
      <small>
        <ShieldCheck size={16} />{" "}
        {mode === "pair"
          ? "Step 2 of 3"
          : mode === "confirm"
            ? "Step 3 of 3"
            : mode === "login"
              ? "Personal workspace"
              : "Step 1 of 3"}
      </small>
      <h2 ref={heading}>{labels[mode]}</h2>
      {mode === "login" && signup && (
        <p>
          New here?{" "}
          <button
            className="inline-link"
            disabled={pending}
            onClick={() => switchTo("signup")}
          >
            Create account
          </button>
        </p>
      )}
      {mode === "signup" && (
        <p>
          Choose a username and a unique passphrase. You’ll need an
          authenticator app and your password at each sign-in.
        </p>
      )}
      {mode === "replace" && (
        <p>
          Enter your password within five minutes of signing in. Confirmation
          invalidates the old key, recovery codes and other sessions.
        </p>
      )}
      <form
        key={mode}
        className="signup"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        {(mode === "login" || mode === "signup") && (
          <label>
            Username
            <input
              required
              autoFocus
              autoCapitalize="none"
              autoComplete="username"
              spellCheck={false}
              pattern="[A-Za-z0-9](?:[A-Za-z0-9._]|-){2,39}"
              title="3 to 40 characters. Start with a letter or digit. Dots, underscores and hyphens are allowed."
              minLength={3}
              maxLength={40}
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
        )}
        {["login", "signup", "replace"].includes(mode) && (
          <label>
            Password
            <input
              type="password"
              autoComplete={
                mode === "signup" ? "new-password" : "current-password"
              }
              minLength={15}
              maxLength={128}
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </label>
        )}
        {mode === "signup" && (
          <p className="fine">
            Use at least 15 characters. Keep your password in a password
            manager. There is no email or SMS reset.
          </p>
        )}
        {setup && mode === "pair" && (
          <>
            <p>
              In Google Authenticator, Microsoft Authenticator or another TOTP
              app, add an account and scan this QR code.
            </p>
            <img
              className="pairing"
              alt="Authenticator setup QR code"
              src={"data:image/png;base64," + setup.qr}
            />
            <details>
              <summary>Using one device? Show setup key</summary>
              <p className="fine">
                Add a time-based entry for Resume Ranker. Use six digits, SHA-1
                and a 30-second interval.
              </p>
              <code className="manual-key">{setup.key}</code>
            </details>
            <p className="fine">
              Keep the QR and key private. Finish setup within 10 minutes.
            </p>
          </>
        )}
        {setup && mode === "confirm" && (
          <>
            <p>
              Store these eight one-use codes separately from your password.
              Each replaces one authenticator code if you lose your phone.
            </p>
            <div className="backups">
              {setup.recovery.map((x) => (
                <code key={x}>{x}</code>
              ))}
            </div>
            <button type="button" className="soft" onClick={download}>
              <Download size={16} />
              Download codes
            </button>
            <label className="saved-check">
              <input
                type="checkbox"
                required
                checked={saved}
                onChange={(e) => setSaved(e.target.checked)}
              />{" "}
              I saved my recovery codes
            </label>
          </>
        )}
        {(mode === "login" || mode === "confirm") && (
          <>
            <label>
              {backup ? "Recovery code" : "Authenticator code"}
              <input
                key={String(backup)}
                inputMode={backup ? "text" : "numeric"}
                required
                autoComplete="one-time-code"
                pattern={backup ? "[A-Fa-f0-9]{20}" : "[0-9]{6}"}
                maxLength={backup ? 20 : 6}
                placeholder={backup ? "20 characters" : "6 digits"}
                value={code}
                onChange={(e) => setCode(e.target.value.trim())}
              />
            </label>
            {mode === "login" && (
              <button
                type="button"
                className="inline-link"
                disabled={pending}
                onClick={() => {
                  clear();
                  setBackup(!backup);
                  setCode("");
                }}
              >
                {backup ? "Use authenticator code" : "Use recovery code"}
              </button>
            )}
          </>
        )}
        <button className="primary" disabled={pending}>
          {pending ? "Please wait…" : actions[mode]}
          <Check size={16} />
        </button>
        {mode === "confirm" && (
          <button
            type="button"
            disabled={pending}
            onClick={() => setMode("pair")}
          >
            Back to QR code
          </button>
        )}
        {mode === "signup" && (
          <button
            type="button"
            disabled={pending}
            onClick={() => switchTo("login")}
          >
            Already registered? Sign in
          </button>
        )}
        {mode === "login" && (
          <p className="fine">
            Passkeys are optional. If you enabled one, confirm it after your
            code.
          </p>
        )}
      </form>
    </div>
  );
}
