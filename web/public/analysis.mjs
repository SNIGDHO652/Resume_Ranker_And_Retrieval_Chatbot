import { index, rank, answer, chunks, defaults, weights } from "./engine.mjs";
let extractor,
  device = "Keywords",
  docs = [],
  vectors;
const status = (text) => postMessage({ status: text });
async function load(backend) {
  const { pipeline, env } = await import(
    "./runtime/transformers.min.js?" + backend
  );
  env.allowLocalModels = true;
  env.allowRemoteModels = false;
  env.localModelPath = "/models/";
  env.backends.onnx.wasm.wasmPaths = new URL("./runtime/", location.href).href;
  env.backends.onnx.wasm.numThreads = 1;
  status("Loading MiniLM on " + backend + "…");
  extractor = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", {
    revision: "751bff37182d3f1213fa05d7196b954e230abad9",
    device: backend,
    dtype: "q8",
  });
  device = backend === "webgpu" ? "WebGPU" : "CPU · WASM";
}
async function embed(texts, cache) {
  const missing = [...new Set(texts.filter((t) => !cache.has(t)))];
  for (let i = 0; i < missing.length; i += 16) {
    const batch = missing.slice(i, i + 16);
    const output = await extractor(batch, { pooling: "mean", normalize: true });
    batch.forEach((t, j) =>
      cache.set(t, output.data.slice(j * 384, (j + 1) * 384)),
    );
    if (missing.length > 16)
      status(
        "Embedding " +
          Math.min(i + 16, missing.length) +
          " of " +
          missing.length,
      );
  }
  return missing.length;
}
self.onmessage = async ({ data: m }) => {
  const t = performance.now();
  try {
    if (m.type === "index") {
      const next = index(m.files);
      const total = next.reduce((n, d) => n + d.rows.length, 0);
      if (chunks(m.jd).length > 80)
        throw Error("Use at most 80 requirement passages.");
      if (total > 5000)
        throw Error(
          "Too many passages. Split this upload into smaller batches.",
        );
      let v,
        count = 0,
        fallback = false;
      if (m.semantic) {
        const texts = [
          ...next.flatMap((d) => d.rows.map((r) => r.quote)),
          ...chunks(m.jd).map((r) => r.quote),
        ];
        const gpu = await self.navigator.gpu
          ?.requestAdapter()
          .catch(() => null);
        for (const backend of gpu ? ["webgpu", "wasm"] : ["wasm"]) {
          try {
            const reuse =
              extractor &&
              device === (backend === "webgpu" ? "WebGPU" : "CPU · WASM");
            if (!reuse) await load(backend);
            v = new Map(
              reuse && vectors
                ? [...new Set(texts)]
                    .filter((x) => vectors.has(x))
                    .map((x) => [x, vectors.get(x)])
                : [],
            );
            count = await embed(texts, v);
            break;
          } catch {
            extractor = null;
            v = undefined;
            device = "Keywords";
          }
        }
        fallback = !v;
      }
      const w = m.model ? weights(m.model) : defaults;
      const ranked = rank(next, m.jd, v, w);
      docs = next;
      vectors = v;
      postMessage({
        type: "rank",
        ranked,
        total,
        count,
        fallback,
        device: v ? device : "Keywords",
        ms: performance.now() - t,
      });
    } else {
      const scoped = docs.filter((d) => !m.id || d.id === m.id);
      if (!scoped.length) throw Error("Please select an indexed resume.");
      let lookup,
        failed = false;
      if (vectors) {
        try {
          const query = new Map();
          await embed([m.question], query);
          lookup = { get: (s) => query.get(s) || vectors.get(s) };
        } catch {
          failed = true;
        }
      }
      postMessage({
        type: "answer",
        hits: answer(scoped, m.question, m.id, lookup),
        semantic: lookup
          ? Object.fromEntries(
              scoped.map((doc) => [
                doc.id,
                doc.rows.map((row) => {
                  const v = lookup.get(row.quote),
                    q = lookup.get(m.question);
                  let sum = 0;
                  for (let i = 0; i < v.length; i++) sum += v[i] * q[i];
                  return Number(sum.toFixed(6));
                }),
              ]),
            )
          : {},
        failed,
        ms: performance.now() - t,
      });
    }
  } catch (e) {
    postMessage({ error: e.message || "Analysis failed" });
  }
};
