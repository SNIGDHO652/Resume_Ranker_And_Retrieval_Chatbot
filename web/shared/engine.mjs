// Pure ranking and retrieval. All array positions refer to one immutable corpus.
const stop = new Set(
  "the of or a it in an to at from as on and is for by who has have with what which where did worked using do about candidate candidates experience years year built build implemented developed used had does can job their there they was he she used use skills required that needs needed me tell many how all".split(
    " ",
  ),
);
export const terms = (s) => [
  ...new Set(
    (
      s
        .toLowerCase()
        .replace(/\bk8s\b/g, "kubernetes")
        .replace(/\bjs\b/g, "javascript")
        .match(/\.net|[\p{L}\d]+(?:[.\-][\p{L}\d]+)*(?:\+\+|#)?/gu) || []
    ).filter((t) => !stop.has(t)),
  ),
];
export function chunks(text, size = 75, overlap = 10) {
  if (
    !Number.isInteger(size) ||
    !Number.isInteger(overlap) ||
    overlap < 0 ||
    size <= overlap
  )
    throw Error("Invalid overlap");
  const rows = [];
  for (const [page, body] of text.split("\f").entries()) {
    let section = "Profile";
    for (const line of body
      .split(/\n+|(?<=[.!?])\s+(?=[A-Z])/)
      .map((x) => x.trim())
      .filter(Boolean)) {
      const h = line.match(
        /^(?:technical )?(skills|projects|work experience|experience|education|certifications|summary)\s*:?\s*$/i,
      );
      if (h) {
        section = h[1];
        continue;
      }
      const words = line.split(/\s+/);
      for (let i = 0; i < words.length; i += size - overlap) {
        const quote = words.slice(i, i + size).join(" ");
        rows.push({ page: page + 1, section, quote, keys: terms(quote) });
        if (i + size >= words.length) break;
      }
    }
  }
  return rows;
}
export const defaults = [0.55, 0.3, 0.15];
export function weights(m) {
  if (
    m?.schema !== "resume-evidence-v1" ||
    !Array.isArray(m.weights) ||
    m.weights.length !== 3 ||
    !m.weights.every((x) => Number.isFinite(x) && x >= 0 && x <= 1) ||
    Math.abs(m.weights.reduce((a, b) => a + b, 0) - 1) > 1e-5
  )
    throw Error("Choose a valid resume-evidence-v1 model.");
  return m.weights;
}
function dot(a, b) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d += a[i] * b[i];
  return d;
}
const overlap = (q, s) =>
  q.filter((x) => s.has(x)).length / Math.max(q.length, 1);
export function index(files) {
  return files.map((f) => {
    const rows = chunks(f.text);
    if (!rows.length)
      throw Error("No readable evidence. Use a text PDF or TXT file.");
    return {
      id: f.id,
      name: f.name,
      rows,
      keys: new Set(rows.flatMap((x) => x.keys)),
    };
  });
}
export function rank(docs, jd, vec, w = defaults) {
  const req = terms(jd);
  if (!req.length)
    throw Error("Add specific requirements to the job description.");
  const reqRows = chunks(jd);
  return docs
    .map((doc) => {
      const matches = req.filter((t) => doc.keys.has(t));
      const topical = doc.rows.filter((r) =>
        /experience|project/i.test(r.section),
      );
      const semantic = vec
        ? reqRows.reduce(
            (sum, q) =>
              sum +
              doc.rows.reduce(
                (best, r) =>
                  Math.max(best, dot(vec.get(r.quote), vec.get(q.quote))),
                0,
              ),
            0,
          ) / reqRows.length
        : 0;
      const features = [
        matches.length / req.length,
        semantic,
        overlap(req, new Set(topical.flatMap((x) => x.keys))),
      ];
      const score = (100 * dot(w, features)) / (vec ? 1 : w[0] + w[2] || 1);
      const evidence = doc.rows
        .map((r) => ({ ...r, relevance: overlap(req, new Set(r.keys)) }))
        .sort((a, b) => b.relevance - a.relevance);
      return {
        ...doc,
        features,
        score: Math.round(score),
        matches,
        missing: req.filter((t) => !doc.keys.has(t)),
        evidence,
      };
    })
    .sort((a, b) => b.score - a.score);
}
// Only search the selected records. Rank independently within each document for comparisons.
export function answer(docs, question, id, vec) {
  const scope = docs.filter((d) => !id || id === d.id);
  const q = terms(question);
  if (!q.length) return [];
  const hits = [];
  for (const d of scope) {
    const scored = d.rows
      .map((r) => {
        const common = q.filter((t) => r.keys.includes(t));
        const sim = vec ? dot(vec.get(r.quote), vec.get(question)) : 0;
        return {
          ...r,
          id: d.id,
          name: d.name,
          common,
          score: (common.length / q.length) * 0.65 + sim * 0.35,
          sim,
        };
      })
      .sort((a, b) => b.score - a.score);
    const supported = scored.filter((r) => r.common.length || r.sim >= 0.56);
    if (!supported.length) continue;
    const direct = question.match(
      /\b(?:both\s+)?([\w+#.\-]+)\s+and\s+([\w+#.\-]+)/i,
    );
    if (direct && terms(direct[0]).some((k) => !d.keys.has(k))) continue;
    const selected = [supported[0]];
    const used = new Set(selected[0].common);
    for (const r of supported.slice(1)) {
      if (selected.length >= 3) break;
      if (r.common.some((x) => !used.has(x))) {
        selected.push(r);
        r.common.forEach((x) => used.add(x));
      }
    }
    hits.push({ id: d.id, name: d.name, score: selected[0].score, selected });
  }
  return hits.sort((a, b) => b.score - a.score);
}
export const sampleJD = "Python, SQL, Docker, Kubernetes, AWS, FastAPI";
export const samples = [
  [
    "Mira Shah",
    "Experience\nBuilt FastAPI services with Python and SQL.\nDeployed Docker containers on Kubernetes in AWS.\nProjects\nAutomated integration testing.",
  ],
  [
    "Daniel Kim",
    "Experience\nDeveloped Python pipelines on AWS with SQL.\nProjects\nBuilt FastAPI services with Docker.",
  ],
  [
    "Nora Patel",
    "Experience\nOperated Kubernetes on AWS with Docker.\nProjects\nAutomated monitoring in Python.",
  ],
  [
    "Evan Wright",
    "Experience\nBuilt reporting tools with SQL and Python.\nSkills\nDocker, Tableau, dbt",
  ],
  [
    "Imani Cole",
    "Experience\nBuilt Java APIs on AWS.\nProjects\nBuilt dashboards in SQL.",
  ],
  [
    "Theo Brooks",
    "Experience\nDesigned React and TypeScript interfaces.\nSkills\nPython",
  ],
].map(([name, text], i) => ({ name, text, id: "example-" + i }));
