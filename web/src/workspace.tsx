import { QuotaError, quotaAdvice } from "../shared/quota.mjs";
import Saved from "./saved";
import {
  action,
  api,
  encodeFile,
  profile,
  type Flow,
  type Profile,
} from "./account";
import { useState, useRef, useEffect } from "react";
import {
  TriangleAlert,
  ChartNoAxesColumn,
  Files,
  Plus,
  MessageCircle,
  Settings2,
  X,
  ShieldCheck,
  LogOut,
  UploadCloud,
  Search,
  ChevronRight,
  ListFilter,
  Send,
  CircleHelp,
  Database,
  Activity,
  Check,
  FileText,
  SlidersHorizontal,
  UserRound,
  Trash2,
  Timer,
  Cpu,
  Layers,
} from "lucide-react";
import { sampleJD, samples, index, rank, weights } from "../shared/engine.mjs";
type Doc = { name: string; text: string; id: string };
type Row = { page: number; quote: string; section: string };
type Result = Doc & {
  matches: string[];
  missing: string[];
  evidence: Row[];
  score: number;
  features: number[];
};
type Reply = {
  q: string;
  hits: { id: string; name: string; selected: Row[] }[];
  failed: boolean;
  trace?: string[];
  ms: number;
  scope: string;
};
const links = [
  ["Candidates", Files],
  ["Ask resumes", MessageCircle],
  ["Performance", Activity],
  ["Settings", Settings2],
] as const;
const initial = rank(index(samples), sampleJD, null) as Result[];
function ms(n: number) {
  return n >= 1000 ? (n / 1000).toFixed(2) + " s" : n.toFixed(1) + " ms";
}
function quant(x: number[], q: number) {
  return x.length
    ? ms([...x].sort((a, b) => a - b)[Math.ceil(x.length * q) - 1])
    : "—";
}
function initials(s: string) {
  return s
    .split(/[ ._-]+/)
    .slice(0, 2)
    .map((x) => x[0])
    .join("")
    .toUpperCase();
}
function extract(e: React.ChangeEvent<HTMLInputElement>) {
  const f = Array.from(e.target.files || []);
  e.target.value = "";
  return f;
}
export default function Workspace() {
  const [quota, setQuota] = useState<QuotaError | null>(null);
  useEffect(() => {
    if (!quota?.resetAt) return;
    const expiry = setTimeout(
      () => setQuota(null),
      Math.max(0, quota.resetAt - Date.now()),
    );
    return () => clearTimeout(expiry);
  }, [quota]);
  function quotaBanner() {
    if (!quota) return null;
    return (
      <div className="quota-banner" role="alert">
        <TriangleAlert size={20} aria-hidden="true" />
        <div>
          <strong>{quota.message}</strong>
          <div>{quotaAdvice(quota.resetAt)}</div>
        </div>
        <button
          type="button"
          aria-label="Dismiss limit notification"
          onClick={() => setQuota(null)}
        >
          <X size={18} />
        </button>
      </div>
    );
  }
  const [phone, setPhone] = useState("");
  const [retryAt, setRetryAt] = useState(0);
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    if (!retryAt) return;
    const update = () => {
      const left = Math.max(0, Math.ceil((retryAt - Date.now()) / 1000));
      setSeconds(left);
      if (!left) setRetryAt(0);
    };
    update();
    const timer = window.setInterval(update, 1000);
    return () => window.clearInterval(timer);
  }, [retryAt]);
  const [sent, setSent] = useState(false),
    [code, setCode] = useState("");
  const [savedIds, chooseSaved] = useState<string[]>([]);
  const [refresh, updateSaved] = useState(0);
  function report(err: unknown) {
    if (err instanceof QuotaError) setQuota(err);
    else W(err instanceof Error ? err.message : "Please retry.");
  }
  const [pending, setPending] = useState(false);
  const identity = useRef<string | undefined>(undefined);
  const generation = useRef(0);
  const channel = useRef<BroadcastChannel | null>(null);
  const [tab, T] = useState(0),
    [auth, A] = useState<Profile>({ active: false }),
    [modal, M] = useState(""),
    [warning, W] = useState(""),
    [busy, B] = useState("");
  const [jd, J] = useState(sampleJD),
    [draft, D] = useState(sampleJD),
    [docs, F] = useState<Doc[]>(samples),
    [ranked, R] = useState<Result[]>(initial),
    [files, U] = useState<File[]>([]);
  const [query, Q] = useState(""),
    [filter, H] = useState(""),
    [search, S] = useState(""),
    [answers, Y] = useState<Reply[]>([]),
    [detail, E] = useState<Result | null>(null);
  const [stats, P] = useState<any>({ device: "Keywords" }),
    [runs, G] = useState<number[]>([]),
    [times, L] = useState<number[]>([]),
    [model, V] = useState<any>(null),
    [semantic, Z] = useState(true);
  const worker = useRef<Worker | null>(null),
    epoch = useRef(0),
    timer = useRef<any>(null);
  const demo = docs === samples;
  function sync(user: Profile) {
    const changed = !!identity.current && identity.current !== user.id;
    if (changed) reset();
    identity.current = user.id;
    A(user);
    return user.active && !changed;
  }
  async function account() {
    const current = ++generation.current;
    try {
      const user = await profile();
      if (current !== generation.current) return null;
      setQuota((previous) =>
        previous?.code === "WORKERS_REQUESTS" ? null : previous,
      );
      return sync(user);
    } catch (err) {
      if (current === generation.current) {
        if (err instanceof QuotaError) setQuota(err);
        else W("Account service unavailable. Reload to reconnect.");
      }
      return null;
    }
  }
  async function authenticate(flow: Flow) {
    if (pending) return;
    setPending(true);
    W("");
    generation.current++;
    try {
      if (flow === "send" && !/^\+[1-9][0-9]{7,14}$/.test(phone.replace(/\s/g, ""))) {
        W("Use +, your country code and your mobile number.");
        return;
      }
      const result = await action(flow, phone, code);
      if (flow === "send") {
        setRetryAt(Date.now() + 60000);
        setSeconds(60);
        setSent(true);
        setCode("");
        return;
      }
      setSent(false);
      setCode("");
      generation.current++;
      setQuota(null);
      sync(result);
      channel.current?.postMessage("refresh");
      setPhone("");
      if (flow === "enroll" || flow === "link" || flow === "remove") {
        T(3);
        return;
      }
      if (result.active) {
        D("");
        M("upload");
      } else reset();
    } catch (err) {
      if (err instanceof QuotaError) setQuota(err);
      else W(err instanceof Error ? err.message : "Please retry.");
    } finally {
      setPending(false);
    }
  }
  function stop() {
    worker.current?.terminate();
    worker.current = null;
    clearTimeout(timer.current);
    timer.current = null;
    epoch.current++;
  }
  useEffect(() => {
    account();
    if ("BroadcastChannel" in window) {
      channel.current = new BroadcastChannel("rr-profile");
      channel.current.onmessage = () => account();
    }
    const check = () => {
      if (!document.hidden && identity.current) account();
    };
    document.addEventListener("visibilitychange", check);
    const clear = (e: PageTransitionEvent) => {
      if (e.persisted) location.reload();
    };
    window.addEventListener("pageshow", clear);
    return () => {
      stop();
      channel.current?.close();
      document.removeEventListener("visibilitychange", check);
      window.removeEventListener("pageshow", clear);
    };
  }, []);
  useEffect(() => {
    if (!auth.expires) return;
    const timeout = setTimeout(
      () => {
        generation.current++;
        sync({ active: false, signup: auth.signup });
        W("Session expired. Sign in again.");
      },
      Math.max(0, auth.expires * 1000 - Date.now()),
    );
    return () => clearTimeout(timeout);
  }, [auth.expires]);
  useEffect(() => {
    function esc(e: KeyboardEvent) {
      if (e.key === "Escape" && !busy && !pending) {
        M("");
        E(null);
        U([]);
      }
    }
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [busy, pending]);
  function reset() {
    setSent(false);
    setCode("");
    chooseSaved([]);
    stop();
    setPhone("");
    F(samples);
    J(sampleJD);
    D(sampleJD);
    U([]);
    Y([]);
    R(initial);
    T(0);
    M("");
    E(null);
    H("");
    S("");
    Q("");
    W("");
    G([]);
    L([]);
    P({ device: "Keywords" });
    B("");
    V(null);
  }
  function run(action: any, done: (r: any) => void) {
    const w = (worker.current ??= new Worker("/analysis.mjs", {
      type: "module",
    }));
    const fail = () => {
      stop();
      W("Analysis interrupted. Run again or switch off semantic search.");
      B("");
    };
    timer.current = setTimeout(fail, 120000);
    w.onerror = fail;
    const revision = epoch.current;
    const started = performance.now();
    w.onmessage = async ({ data: r }) => {
      if (r.status) {
        B(r.status);
        return;
      }
      clearTimeout(timer.current);
      timer.current = null;
      B("");
      if (r.error) {
        W(r.error);
        stop();
        return;
      }
      const batch = action.files || docs;
      if (
        batch !== samples &&
        batch.length &&
        !batch[0].id.startsWith("example-")
      ) {
        B("Verifying saved evidence…");
        try {
          if (action.type === "index") {
            const semantic =
              r.device === "Keywords"
                ? {}
                : Object.fromEntries(
                    r.ranked.map((v: Result) => [v.id, v.features[1]]),
                  );
            const result = await api("rank", {
              ids: batch.map((v: Doc) => v.id),
              role: action.jd,
              semantic,
              weights: action.model?.weights,
            });
            r.ranked = result.ranked.map((v: Result) => ({
              ...r.ranked.find((x: Result) => x.id === v.id),
              ...v,
            }));
          } else {
            const ids = batch
              .filter((v: Doc) => !action.id || v.id === action.id)
              .map((v: Doc) => v.id);
            const result = await api("ask", {
              ids,
              question: action.question,
              semantic: r.semantic || {},
            });
            r.hits = result.hits;
            r.trace = result.trace;
            delete r.semantic;
          }
          if (revision !== epoch.current) return;
          r.ms = performance.now() - started;
          B("");
        } catch (e) {
          if (revision === epoch.current) {
            stop();
            B("");
            report(e);
          }
          return;
        }
      }
      done(r);
    };
    w.postMessage(action);
  }
  async function analyze(
    incoming = docs,
    role = jd,
    enable = semantic,
    custom = model,
    parseMs = 0,
  ) {
    W("");
    B("Ranking resumes…");
    run(
      {
        type: "index",
        files: incoming,
        jd: role,
        semantic: enable,
        model: custom,
      },
      (r) => {
        F(incoming);
        J(role);
        R(r.ranked);
        P({ ...r, parseMs });
        G((a) => [...a, r.ms].slice(-100));
        V(custom);
        H("");
        S("");
        U([]);
        Y([]);
        Q("");
        M("");
        T(0);
        E(null);
        if (r.fallback)
          W(
            "MiniLM was unavailable. Scores and search use keywords only. Retry with Re-run.",
          );
      },
    );
  }
  async function save() {
    if (busy) return;
    if (!draft.trim()) return W("Enter role requirements.");
    if (!files.length && !savedIds.length && demo)
      return W("Select at least one resume.");
    if (
      files.length + savedIds.length > 40 ||
      files.reduce((s, f) => s + f.size, 0) > 40 * 1024 * 1024
    )
      return W("Use up to 40 files and 40 MB per batch.");
    const rev = epoch.current;
    B("Checking account…");
    W("");
    try {
      const activeSession = await account();
      if (!activeSession) {
        B("");
        if (activeSession === false)
          W("Create your account or sign in to process files.");
        return;
      }
      B("Reading documents on this device…");
      const start = performance.now(),
        read = await import(/* @vite-ignore */ String("/read.mjs"));
      if (rev !== epoch.current) return;
      const next: Doc[] = [];
      let bytes = files.reduce((n, f) => n + f.size, 0);
      for (const id of savedIds) {
        const entry = await api("resumes/" + id, undefined, auth.id);
        if (rev !== epoch.current) return;
        bytes += entry.size;
        if (bytes > 40 * 1024 * 1024)
          throw Error("Use at most 40 MB per review.");
        next.push({ name: entry.name, text: entry.text, id: entry.id });
      }
      for (const [i, f] of files.entries()) {
        const text = await read.readFile(f);
        if (!text || text.length > 100000)
          throw Error(
            "Use readable text PDFs or TXT files up to 100,000 characters each. Scan-only pages need OCR first.",
          );
        if (rev !== epoch.current) return;
        const name = f.name.replace(/\.(pdf|txt)$/i, "") + " · " + (i + 1);
        B("Encrypting and saving " + (i + 1) + " of " + files.length + "…");
        const data = await encodeFile(f);
        if (rev !== epoch.current) return;
        const stored = await api(
          "resumes",
          { name, text, data, pdf: /\.pdf$/i.test(f.name) },
          auth.id,
        );
        if (rev !== epoch.current) return;
        next.push({ name, text, id: stored.id });
        updateSaved((n) => n + 1);
      }
      if (rev === epoch.current) {
        await analyze(
          next.length ? next : docs,
          draft,
          semantic,
          model,
          performance.now() - start,
        );
      }
    } catch (e: any) {
      if (rev !== epoch.current) return;
      report(e);
      B("");
    } finally {
      if (rev === epoch.current && !timer.current) B("");
    }
  }
  function ask(q: string) {
    if (!q.trim() || busy) return;
    W("");
    B("Checking evidence…");
    function submit() {
      run({ type: "question", id: filter, question: q }, (r) => {
        Y((a) =>
          [
            {
              ...r,
              q,
              scope:
                docs.find((x) => x.id === filter)?.name || "All candidates",
            },
            ...a,
          ].slice(0, 20),
        );
        L((a) => [...a, r.ms].slice(-100));
        Q("");
      });
    }
    if (worker.current) submit();
    else
      run(
        {
          type: "index",
          files: docs,
          jd,
          semantic: !!stats.total && stats.device !== "Keywords",
          model,
        },
        submit,
      );
  }
  function open() {
    chooseSaved([]);
    W("");
    U([]);
    D(demo ? "" : jd);
    M(auth.active ? "upload" : "account");
  }
  const show = ranked.filter((x) =>
    x.name.toLowerCase().includes(search.toLowerCase()),
  );
  const active = auth.active;
  function warningText() {
    return warning ? (
      <div className="notice" role="alert">
        {warning}
      </div>
    ) : null;
  }
  function marker() {
    return (
      <span className="engine">
        <Cpu size={15} />
        {stats.device}
      </span>
    );
  }
  return (
    <div className="layout">
      <aside>
        <div className="logo">
          <span>
            <ChartNoAxesColumn size={23} strokeWidth={3} />
          </span>
          Resume Ranker
        </div>
        <small>Workspace</small>
        <nav>
          {links.map(([name, Icon], i) => (
            <button
              key={name}
              className={tab === i ? "chosen" : ""}
              onClick={() => {
                T(i);
                W("");
              }}
            >
              <Icon size={19} />
              {name}
            </button>
          ))}
        </nav>
        <div className="private">
          <ShieldCheck size={23} />
          <b>Private by design</b>
          <p>Your saved resumes are encrypted in the database.</p>
        </div>
        <button className="account" onClick={() => (active ? T(3) : open())}>
          <UserRound size={19} />
          <span>{active ? auth.name : "Sign up / Log in"}</span>
        </button>
      </aside>
      <main>
        <header>
          <div>
            <small>{demo ? "Sample workspace" : "Current session"}</small>
            <h1>
              {
                [
                  "Candidate review",
                  "Ask resumes",
                  "Performance",
                  "Workspace settings",
                ][tab]
              }
            </h1>
          </div>
          {tab < 2 ? (
            <button className="primary" disabled={!!busy} onClick={open}>
              <Plus size={18} /> {demo ? "New review" : "Edit review"}
            </button>
          ) : (
            marker()
          )}
        </header>
        {!modal && !detail && quotaBanner()}
        {!modal && !detail && warningText()}
        {busy && (
          <div role="status" className="notice">
            {busy}{" "}
            <button
              onClick={() => {
                stop();
                B("");
              }}
            >
              Cancel
            </button>
          </div>
        )}
        {tab === 0 && (
          <>
            <section className="job">
              <div className="jobTitle">
                <div className="jobicon">
                  <FileText />
                </div>
                <div>
                  <small>
                    {demo ? "Example job description" : "Job requirements"}
                  </small>
                  <h2>{demo ? "Backend Engineer" : jd.slice(0, 60)}</h2>
                </div>
              </div>
              <div className="tags">
                {demo ? (
                  jd.split(", ").map((x) => <span key={x}>{x}</span>)
                ) : (
                  <p>{jd.slice(60, 240)}</p>
                )}
              </div>
              <div className="jobFoot">
                {marker()}
                <button disabled={!!busy} onClick={() => analyze()}>
                  <SlidersHorizontal size={15} /> Re-run{" "}
                  {semantic ? "with MiniLM" : "with keywords"}
                </button>
              </div>
            </section>
            <div className="row top">
              <h2>
                Ranked resumes <em>{ranked.length}</em>
              </h2>
              <label className="search">
                <Search size={16} />
                <input
                  aria-label="Find a candidate"
                  value={search}
                  onChange={(e) => S(e.target.value)}
                  placeholder="Find a candidate"
                />
              </label>
            </div>
            <div className="table">
              <div className="tr heading">
                <span>Rank</span>
                <span>Candidate</span>
                <span>Match score</span>
                <span>Terms found</span>
                <span />
              </div>
              {show.map((r, i) => (
                <button key={r.id} className="tr" onClick={() => E(r)}>
                  <span>{ranked.indexOf(r) + 1}</span>
                  <span className="person">
                    <i className={"av c" + (i % 4)}>{initials(r.name)}</i>
                    <b>{r.name}</b>
                  </span>
                  <span className="score">
                    <b>{r.score}</b>
                    <progress max="100" value={r.score} />
                  </span>
                  <span>
                    {r.matches.length} of {r.matches.length + r.missing.length}
                  </span>
                  <ChevronRight size={17} />
                </button>
              ))}
              {!show.length && <p>No matching names.</p>}
            </div>
            <p className="fine">
              Scores reflect evidence in the text. Open a row to check the
              source before making a decision.
            </p>
          </>
        )}
        {tab === 1 && (
          <>
            <section>
              <h2>Search the evidence</h2>
              <p>
                Ask about skills or projects and inspect direct excerpts. Choose
                a candidate to keep follow-ups in scope.
              </p>
              <select
                aria-label="Candidate"
                value={filter}
                onChange={(e) => H(e.target.value)}
              >
                <option value="">All candidates</option>
                {docs.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </select>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  ask(query);
                }}
              >
                <input
                  maxLength={500}
                  placeholder="Who used Docker and AWS?"
                  value={query}
                  onChange={(e) => Q(e.target.value)}
                  aria-label="Question"
                />
                <button className="primary" disabled={!!busy || !query.trim()}>
                  <Send size={16} /> Ask
                </button>
              </form>
              {demo && (
                <div className="row">
                  <button
                    className="soft"
                    onClick={() => ask("Who used Docker and AWS?")}
                  >
                    Who used Docker and AWS?
                  </button>
                  <button
                    className="soft"
                    onClick={() => ask("Who used FastAPI?")}
                  >
                    Who used FastAPI?
                  </button>
                </div>
              )}
            </section>
            {answers.map((a, i) => (
              <section key={i}>
                <small>
                  {a.scope} · {ms(a.ms)} {a.failed ? "· Keyword fallback" : ""}
                </small>
                <h2>{a.q}</h2>
                {a.trace && (
                  <p className="fine">LangGraph · {a.trace.join(" → ")}</p>
                )}
                {!a.hits.length ? (
                  <p>I couldn’t verify that from these resumes.</p>
                ) : (
                  <>
                    <p>
                      {a.hits.length} possible{" "}
                      {a.hits.length === 1 ? "match" : "matches"} —{" "}
                      {a.hits
                        .slice(0, 4)
                        .map((h) => h.name)
                        .join(", ")}
                      {a.hits.length > 4 ? " and others" : ""}. Check each quote
                      for context.
                    </p>
                    {a.hits.map((hit) => (
                      <article key={hit.id}>
                        <b>{hit.name}</b>
                        {hit.selected.map((r, j) => (
                          <blockquote key={j}>
                            {r.quote}
                            <footer>
                              {r.section} · Page {r.page}
                            </footer>
                          </blockquote>
                        ))}
                        <button
                          className="link"
                          onClick={() => {
                            H(hit.id);
                            window.scrollTo(0, 0);
                          }}
                        >
                          Ask about this candidate
                        </button>
                      </article>
                    ))}
                  </>
                )}
              </section>
            ))}
          </>
        )}
        {tab === 2 && (
          <>
            <p>
              Measured in this tab. Run a review or ask questions to collect
              timings. Sample results are excluded until you run them.
            </p>
            <div className="cards">
              {[
                ["Rank p95", quant(runs, 0.95)],
                ["Q&A p95", quant(times, 0.95)],
                ["Passages", stats.total ?? "—"],
                ["New embeddings", stats.count ?? "—"],
              ].map(([k, v]) => (
                <section key={k}>
                  <small>{k}</small>
                  <strong>{v}</strong>
                </section>
              ))}
            </div>
            {[runs, times].map((arr, i) => (
              <section key={i}>
                <h2>{i ? "Question retrieval" : "Ranking and indexing"}</h2>
                <p>
                  {arr.length} {arr.length === 1 ? "run" : "runs"} · Median{" "}
                  {quant(arr, 0.5)} · p95 {quant(arr, 0.95)}
                </p>
                {arr.length ? (
                  <div className="chart">
                    {arr.slice(-18).map((n, j) => (
                      <div
                        title={ms(n)}
                        key={j}
                        style={{
                          height:
                            Math.max(3, (100 * n) / Math.max(...arr, 0.01)) +
                            "%",
                        }}
                      />
                    ))}
                  </div>
                ) : (
                  <p>No timings yet.</p>
                )}
                <button
                  className="soft"
                  disabled={!!busy}
                  onClick={() => (i ? T(1) : analyze())}
                >
                  {i ? "Ask a question" : "Run ranking again"}
                </button>
              </section>
            ))}
            <p className="fine">
              Worker wall time includes initial model loading. File parsing is
              separate ({stats.parseMs ? ms(stats.parseMs) : "no file read"}).
              The last 100 timings per action are kept in memory. Bars show the
              last 18 runs relative to the peak.
            </p>
            <button
              className="soft"
              onClick={() => {
                G([]);
                L([]);
              }}
            >
              Clear timings
            </button>
          </>
        )}
        {tab === 3 && (
          <>
            <section>
              <h2>Analysis engine</h2>
              <p>
                MiniLM loads its bundled model files on first use. WebGPU is
                preferred, then CPU (WASM), then keyword search. Answers quote
                the original text.
              </p>
              <label>
                <input
                  type="checkbox"
                  checked={semantic}
                  onChange={(e) => Z(e.target.checked)}
                />{" "}
                Use MiniLM for the next review
              </label>
              <p>
                Current scoring weights · {model ? "Custom" : "Default"} ·{" "}
                {model?.weights.map((v: number) => v.toFixed(2)).join(" / ") ||
                  "0.55 / 0.30 / 0.15"}{" "}
                for term coverage, semantic similarity and project or experience
                evidence. Keyword mode omits similarity.
              </p>
              <div className="row">
                <label className="soft">
                  Import weights
                  <input
                    type="file"
                    hidden
                    accept=".json"
                    disabled={!!busy}
                    onChange={async (e) => {
                      const f = extract(e)[0];
                      if (!f) return;
                      try {
                        if (f.size > 4096) throw Error();
                        const revision = epoch.current;
                        const m = JSON.parse(await f.text());
                        if (revision !== epoch.current) return;
                        weights(m);
                        analyze(docs, jd, semantic, m);
                      } catch {
                        W("Invalid model. Use the JSON produced by train.py.");
                      }
                    }}
                  />
                </label>
                <button
                  className="soft"
                  disabled={!!busy}
                  onClick={() => analyze(docs, jd, semantic, null)}
                >
                  Use defaults
                </button>
                <button
                  className="soft"
                  disabled={!stats.total || stats.device === "Keywords"}
                  onClick={() => {
                    const a = document.createElement("a");
                    a.href = URL.createObjectURL(
                      new Blob(
                        [
                          JSON.stringify(
                            ranked.map((r) => ({
                              features: r.features,
                              grade: null,
                            })),
                          ),
                        ],
                        { type: "application/json" },
                      ),
                    );
                    a.download = "review.json";
                    a.click();
                    setTimeout(() => URL.revokeObjectURL(a.href), 3000);
                  }}
                >
                  Export training features
                </button>
              </div>
              <p className="fine">
                Run MiniLM before exporting. The JSON contains features in
                ranked order, with blank grades. Treat exports as private.
              </p>
            </section>
            <section>
              <h2>Account and privacy</h2>
              <p>
                {active
                  ? "Signed in as " + auth.name + ". "
                  : "Sign in by SMS. "}
                Clear review removes the local copy. Open New review or Edit
                review to delete saved files. Profile deletion also deletes all
                saved resumes.
              </p>
              {active && (
                <>
                  <h3>Account protection</h3>
                  {auth.passkey ? (
                    <>
                      <p>SMS code and passkey required at login.</p>
                      <button
                        disabled={pending}
                        className="soft"
                        onClick={() => {
                          if (confirm("Switch back to SMS alone? Confirm with your passkey. This also signs out your other sessions."))
                            authenticate("remove");
                        }}
                      >
                        Turn off passkey
                      </button>
                    </>
                  ) : (
                    <>
                      <p>
                        Passkeys are optional. If enabled, you’ll need your passkey after
                        each SMS code, including to turn it off. Keep a synced backup.
                      </p>
                      <div className="row">
                        <button
                          disabled={pending}
                          className="soft"
                          onClick={() => authenticate("enroll")}
                        >
                          Add passkey
                        </button>
                        <button
                          disabled={pending}
                          onClick={() => authenticate("link")}
                        >
                          Link previous passkey
                        </button>
                      </div>
                    </>
                  )}
                </>
              )}
              <div className="row">
                <button className="soft" onClick={reset}>
                  <Trash2 size={16} />
                  Clear review
                </button>
                {active ? (
                  <>
                    <button
                      disabled={pending}
                      onClick={() => authenticate("logout")}
                    >
                      <LogOut size={16} />
                      Sign out
                    </button>
                    <button
                      disabled={pending}
                      className="link"
                      onClick={() => {
                        if (
                          confirm(
                            "Delete this profile, ALL saved resumes and all sessions? Remove the saved passkey separately in your password manager.",
                          )
                        )
                          authenticate("delete");
                      }}
                    >
                      Delete profile
                    </button>
                  </>
                ) : (
                  <button onClick={open}>Sign up / Log in</button>
                )}
              </div>
            </section>
          </>
        )}
      </main>
      {(modal || detail) && (
        <div className="overlay">
          <section className="dialog" role="dialog" aria-modal="true">
            <button
              className="close"
              disabled={pending}
              aria-label="Close"
              onClick={() => {
                if (busy) {
                  stop();
                  B("");
                }
                M("");
                E(null);
                W("");
                U([]);
                D(jd);
              }}
            >
              <X />
            </button>
            {detail ? (
              <>
                <small>Resume evidence · {detail.score} / 100</small>
                <h2>{detail.name}</h2>
                <h3>Terms found</h3>
                <p>{detail.matches.join(", ") || "None"}</p>
                <h3>Not found in text</h3>
                <p>{detail.missing.join(", ") || "None"}</p>
                <h3>Document checks</h3>
                <p>
                  {detail.evidence.some((x) =>
                    /project|experience/i.test(x.section),
                  )
                    ? "Experience or projects heading detected."
                    : "Check the project and experience headings."}{" "}
                  Formatting checks do not affect the match score.
                </p>
                <button
                  className="primary"
                  onClick={() => {
                    H(detail.id);
                    E(null);
                    T(1);
                  }}
                >
                  Ask about this candidate
                </button>
                {detail.evidence.map((r, i) => (
                  <blockquote key={i}>
                    {r.quote}
                    <footer>
                      {r.section} · Page {r.page}
                    </footer>
                  </blockquote>
                ))}
              </>
            ) : modal === "account" ? (
              <>
                <small>Personal workspace</small>
                <h2>{sent ? "Check your messages" : "Continue with SMS"}</h2>
                <p>
                  {sent
                    ? "Enter the six-digit code sent to the number ending in " + phone.replace(/\D/g, "").slice(-4) + " within five minutes. Never share it."
                    : auth.signup === false
                      ? "Existing accounts only."
                      : "Sign up or log in with a one-time SMS code. Include your country code."}
                </p>
                <form
                  className="signup"
                  onSubmit={(e) => {
                    e.preventDefault();
                    authenticate(sent ? "verify" : "send");
                  }}
                >
                  {sent ? (
                    <label>
                      Verification code
                      <input
                        autoFocus
                        required
                        inputMode="numeric"
                        pattern="[0-9]{6}"
                        maxLength={6}
                        autoComplete="one-time-code"
                        value={code}
                        onChange={(e) => setCode(e.target.value)}
                      />
                    </label>
                  ) : (
                    <label>
                      Mobile number
                      <input
                        autoFocus
                        type="tel"
                        disabled={pending}
                        required
                        autoComplete="tel"
                        title="Start with + and your country code"
                        pattern={'[+][1-9][0-9 ]{7,20}'}
                        maxLength={22}
                        value={phone}
                        placeholder="+91 98765 43210"
                        onChange={(e) => setPhone(e.target.value)}
                      />
                    </label>
                  )}
                  <button className="primary" disabled={pending}>
                    {pending
                      ? "Please wait…"
                      : sent
                        ? "Verify and continue"
                        : "Send code"}
                  </button>
                  {sent && (
                    <div className="row">
                      <button type="button" disabled={pending || seconds > 0}
                        onClick={() => authenticate("send")}>
                        {seconds ? "Resend in " + seconds + "s" : "Resend SMS"}
                      </button>
                      <button type="button" disabled={pending}
                        onClick={() => {
                          setSent(false);
                          setCode("");
                          W("");
                        }}>
                        Change number
                      </button>
                    </div>
                  )}
                  <p className="fine">
                    {sent
                      ? "If you enabled a passkey, you’ll confirm it after the SMS code."
                      : "By selecting Send code, you agree to receive an SMS for this sign-in. Message and data rates may apply. Passkeys are optional in Settings."}
                  </p>
                </form>
              </>
            ) : (
              <>
                <small>Encrypted storage</small>
                <h2>{demo ? "Start a review" : "Edit review"}</h2>
                <label className="soft">
                  Load job description
                  <input
                    hidden
                    type="file"
                    accept=".pdf,.txt"
                    onChange={async (e) => {
                      const f = extract(e)[0];
                      if (!f) return;
                      try {
                        const revision = epoch.current;
                        const { readFile } = await import(
                          /* @vite-ignore */ String("/read.mjs")
                        );
                        const t = await readFile(f);
                        if (revision !== epoch.current) return;
                        if (!t || t.length > 6000) throw Error();
                        D(t);
                        W("");
                      } catch {
                        W(
                          "Use readable PDF or TXT job requirements under 6,000 characters.",
                        );
                      }
                    }}
                  />
                </label>
                <p />
                <label>
                  Job requirements
                  <textarea
                    maxLength={6000}
                    rows={5}
                    placeholder="e.g. Python, SQL, Docker and Kubernetes"
                    value={draft}
                    onChange={(e) => D(e.target.value)}
                  />
                </label>
                {auth.id && (
                  <Saved
                    owner={auth.id}
                    change={chooseSaved}
                    refresh={refresh}
                    report={report}
                  />
                )}
                <label className="drop">
                  <UploadCloud />
                  {files.length
                    ? files.length + " selected"
                    : demo
                      ? "Choose resumes"
                      : "Replace resumes (optional)"}
                  <input
                    hidden
                    type="file"
                    accept=".pdf,.txt"
                    multiple
                    onChange={(e) => U(extract(e))}
                  />
                </label>
                <p className="fine">
                  PDF or TXT · 40 files, 8 MB each, 40 MB total. Text PDFs only.
                  Ranking saves each new original and its text to your account.
                  Job requirements and questions go to the server for analysis.
                  Completed uploads remain saved even if another file fails.
                </p>
                <label>
                  <input
                    type="checkbox"
                    checked={semantic}
                    onChange={(e) => Z(e.target.checked)}
                  />{" "}
                  Enable MiniLM · first run downloads model files
                </label>
                <p />
                <button disabled={!!busy} className="primary" onClick={save}>
                  {busy || (files.length ? "Save and rank" : "Rank resumes")}
                </button>
              </>
            )}
            {quotaBanner()}
            {warningText()}
          </section>
        </div>
      )}
    </div>
  );
}
