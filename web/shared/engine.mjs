import spec from "./sections.json" with { type: "json" };

const stop = new Set(spec.stop.split(" "));
const tech = new Set(spec.tech.split(" "));
const aliases = new RegExp(
  "\\b(?:" +
    Object.keys(spec.aliases)
      .map((x) => x.replaceAll(".", "\\."))
      .join("|") +
    ")\\b",
  "g",
);
const role = new RegExp("\\b(?:" + spec.role + ")\\b", "i");
const unsafe = new RegExp("\\b(?:" + spec.unsafe + ")\\b", "i");
const head = new RegExp(
  "^(?:" +
    Object.entries(spec.headings)
      .map(([k, v]) => "(?<" + k + ">" + v + ")")
      .join("|") +
    ")(?:\\s*[:：|–—]\\s*|\\s+-\\s+|$)",
  "i",
);
function facets(row) {
  const { section, quote } = row;
  const labels = new Set([section, ...(spec.facets[section] || [])]);
  if (
    ["Title", "Designation", "Experience", "Employer", "Profile"].includes(
      section,
    )
  ) {
    if (role.test(quote)) labels.add("Title");
    if (
      (role.test(quote) || dated.test(quote)) &&
      /\s(?:at|@|with)\s|[|]|\b(?:inc|ltd|corp)\b/i.test(quote)
    )
      labels.add("Employer");
  }
  if (
    spec.professional.includes(section) ||
    ["Summary", "Profile"].includes(section)
  ) {
    if (row.keys.some((t) => tech.has(t))) labels.add("Skills");
    if (
      /\d+%|\b(?:won|awarded|honored|ranked|reduced|improved|increased)\b/i.test(
        quote,
      )
    )
      labels.add("Achievements");
    if (/\b(?:years?|months?)\b.{0,30}\bexperience\b/i.test(quote))
      labels.add("Experience");
  }
  return [...labels];
}
function topics(clean, scope) {
  let query = " " + (clean.match(/[\p{L}\d-]+/gu) || []).join(" ") + " ";
  let short =
    " " +
    query
      .trim()
      .split(" ")
      .filter((w) => !spec.auxiliaries.split(" ").includes(w))
      .join(" ") +
    " ";
  const labels = new Set([
    ...Object.keys(spec.concepts),
    ...scope.flatMap((d) => d.rows.map((r) => r.section)),
  ]);
  const pairs = [];
  for (const key of labels) {
    for (const alias of [
      key.toLowerCase(),
      ...(spec.concepts[key] || "").split("|"),
    ]) {
      if (alias)
        for (const word of [alias, alias + "s"])
          pairs.push([" " + word + " ", key]);
    }
  }
  const fields = new Set();
  for (const [word, key] of pairs.sort(([a], [b]) => b.length - a.length)) {
    if (
      query.includes(word) ||
      (word.trim().includes(" ") && short.includes(word))
    ) {
      fields.add(key);
      query = query.replaceAll(word, " ");
      short = short.replaceAll(word, " ");
    }
  }
  if (fields.size > 1) fields.delete("Summary");
  return [...fields];
}

const dated =
  /\b(?:19|20)\d\d\b|\b\d+(?:\.\d+)?\+?\s*(?:years?|yrs?|months?)\b/i;
const contact = /@|https?:\/\/|linkedin\.com|github\.com|\+?\d[\d ().-]{7,}\d/i;
const useful = (r) =>
  !spec.exclude.includes(r.section) && !unsafe.test(r.quote);
export const terms = (s) => [
  ...new Set(
    (
      s
        .toLowerCase()
        .replace(aliases, (x) => spec.aliases[x])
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
  let section = "Profile",
    header = true;
  for (const [page, body] of text.split("\f").entries()) {
    for (let line of body.split(/\n+|(?<=[.!?])\s+(?=[A-Z])/)) {
      line = line.trim().replace(/\s+/g, " ");
      if (!line) continue;
      const title = line.replace(/^[#*•▪►\-\s]+|[\s*]+$/g, "");
      const h = head.exec(title);
      let kind = section;
      if (h) {
        kind = Object.keys(h.groups).find((k) => h.groups[k] !== undefined);
        line = title.slice(h[0].length).trim();
        if (
          !line ||
          ![
            "Name",
            "Title",
            "Designation",
            "Employer",
            "Contact",
            "Location",
          ].includes(kind)
        )
          section = kind;
        if (!line) continue;
      } else if (
        /^[A-Z][A-Z &/-]{2,50}:$|^(?:[A-Z][A-Za-z-]+ ){0,4}[A-Z][a-zA-Z-]+:$/.test(
          title,
        )
      ) {
        section = title
          .slice(0, -1)
          .toLowerCase()
          .replace(/\b[a-z]/g, (c) => c.toUpperCase());
        continue;
      } else if (
        /^[A-Z][\w -]{1,44}:\s+\S/.test(title) &&
        title.split(":")[0].split(" ").length <= 5
      ) {
        if (["Profile", "Name", "Contact"].includes(section)) {
          kind = title
            .split(":")[0]
            .toLowerCase()
            .replace(/\b[a-z]/g, (c) => c.toUpperCase());
          line = title.slice(title.indexOf(":") + 1).trim();
        } else line = title;
      } else if (
        [
          "Profile",
          "Name",
          "Contact",
          "Title",
          "Designation",
          "Employer",
          "Location",
        ].includes(section)
      ) {
        kind = "Profile";
        if (contact.test(line)) kind = "Contact";
        else if (line.split(" ").length <= 14 && role.test(line))
          kind = "Title";
        else if (
          header &&
          !page &&
          !terms(line).some((t) => tech.has(t)) &&
          /^\p{L}[\p{L}.'-]*(?: \p{L}[\p{L}.'-]*){1,3}$/u.test(line) &&
          !["curriculum vitae", "resume profile"].includes(
            line.toLowerCase(),
          ) &&
          ["Name", "Profile"].includes(section)
        )
          kind = "Name";
        else if (section !== "Name") kind = section;
      }
      header = false;
      const words = line.split(" ");
      for (let i = 0; i < words.length; i += size - overlap) {
        const quote = words.slice(i, i + size).join(" ");
        rows.push({ page: page + 1, section: kind, quote, keys: terms(quote) });
        if (i + size >= words.length) break;
      }
    }
  }
  return rows;
}
export const vectorText = (r) =>
  r.section === "Profile" ? r.quote : r.section + ". " + r.quote;

// Embed each distinct section once, including labels absent from the schema.
// Short facts often carry most of their meaning in their enclosing heading.
export function contextText(row) {
  const aliases = spec.concepts[row.section]?.split("|").slice(0, 5).join(", ");
  return aliases ? row.section + ". " + aliases : row.section;
}
export function passageSimilarity(row, question, vec) {
  const q = vec.get(question),
    context = vec.get(contextText(row));
  const base = dot(vec.get(vectorText(row)), q);
  if (!context) return base;
  return Math.min(1, Math.max(base, 0.55 * base + 0.45 * dot(context, q)));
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
      person: rows.find((r) => r.section === "Name" && !unsafe.test(r.quote))
        ?.quote,
      keys: new Set(rows.filter(useful).flatMap((x) => x.keys)),
    };
  });
}
export function rank(docs, jd, vec, w = defaults) {
  const req = terms(jd);
  if (!req.length)
    throw Error("Add specific requirements to the job description.");
  const reqRows = chunks(jd);
  if (!reqRows.length)
    throw Error("Enter job requirements beneath the heading.");
  return docs
    .map((doc) => {
      const matches = req.filter((t) => doc.keys.has(t));
      const eligible = doc.rows.filter(useful);
      const topical = eligible.filter((r) =>
        spec.professional.includes(r.section),
      );
      const semantic = vec
        ? reqRows.reduce(
            (sum, q) =>
              sum +
              eligible.reduce(
                (best, r) =>
                  Math.max(best, dot(vec.get(vectorText(r)), vec.get(q.quote))),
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
        .map((r) => ({
          ...r,
          relevance: useful(r) ? overlap(req, new Set(r.keys)) : 0,
          matched: useful(r) ? req.filter((t) => r.keys.includes(t)) : [],
        }))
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
// Keep the sample workspace usable without an account. Saved answers are
// independently retrieved and verified against owned text by LangGraph.
export function answer(docs, question, id, vec) {
  const scope = docs.filter((d) => !id || d.id === id);
  let clean = question.toLowerCase();
  const named = new Set();
  const labels = scope.flatMap((d) =>
    [d.person, d.name.split(" · ")[0]]
      .filter(Boolean)
      .flatMap((n) => [n, n.split(" ")[0]].map((k) => [k.toLowerCase(), d.id])),
  );
  for (const [key] of labels.sort(([a], [b]) => b.length - a.length)) {
    if (
      key.length < 2 ||
      stop.has(key) ||
      tech.has(key) ||
      ["resume", "profile", "test", "cv"].includes(key)
    )
      continue;
    const pattern = new RegExp(
      "(?<!\\w)" + key.replace(/[.*+?^$()|[\]\\{}]/g, "\\$&") + "(?!\\w)",
      "g",
    );
    if (clean.match(pattern)) {
      for (const [k, i] of labels) if (k === key) named.add(i);
      clean = clean.replace(pattern, " ");
    }
  }
  const fields = topics(clean, scope);
  const q = terms(clean),
    technical = q.filter((t) => tech.has(t));
  if (!fields.length && !q.length && /[a-z]/i.test(question))
    fields.push("Summary");
  const duration = fields.includes("Experience") && !technical.length;
  const required = /\bor\b/i.test(question)
    ? []
    : !fields.length && /\band\b/i.test(question)
      ? q
      : technical;
  const hits = [];
  for (const d of scope) {
    if (named.size && !named.has(d.id)) continue;
    const candidates = [];
    for (const r of d.rows) {
      if (unsafe.test(r.quote)) continue;
      const labels = facets(r);
      const direct = labels.some((k) => fields.includes(k));
      if (spec.exclude.includes(r.section) && !direct) continue;
      if (fields.length && !direct && !fields.includes("Summary")) continue;
      const common = q.filter((x) => r.keys.includes(x));
      const sim = vec ? passageSimilarity(r, question, vec) : 0;
      if (!fields.length && (!q.length || (!common.length && sim < 0.48)))
        continue;
      const priority =
        (fields.includes(r.section) ? 0.55 : direct ? 0.32 : 0) +
        (common.length && spec.professional.includes(r.section) ? 0.2 : 0) +
        (/\b(current|latest|present)\b/i.test(question) &&
        /\b(present|current|now|ongoing)\b/i.test(r.quote)
          ? 0.65
          : 0);
      const score =
        priority +
        (0.65 * common.length) / Math.max(q.length, 1) +
        0.35 * sim +
        (duration && dated.test(r.quote) ? 0.4 : 0);
      candidates.push({ ...r, labels, score, common });
    }
    candidates.sort((a, b) => b.score - a.score);
    const used = new Set(),
      selected = new Set(),
      sections = new Set();
    function take(r) {
      selected.add(r);
      sections.add(r.section);
      r.common.forEach((t) => used.add(t));
    }
    for (const r of candidates) {
      if (r.common.some((t) => !used.has(t))) take(r);
      if (selected.size >= 8) break;
    }
    if (
      required.some((t) => !used.has(t)) ||
      (technical.length && !technical.some((t) => used.has(t)))
    )
      continue;
    if (duration || fields.includes("Summary"))
      for (const r of candidates) {
        if (dated.test(r.quote) && r.labels.includes("Experience")) take(r);
        if (selected.size >= 48) break;
      }
    if (fields.length && !technical.length)
      for (const r of candidates) {
        if (!sections.has(r.section)) take(r);
        if (selected.size >= 8) break;
      }
    for (const r of candidates) {
      if (selected.size >= (fields.length ? 8 : 3)) break;
      if (technical.length && !r.common.some((t) => tech.has(t))) continue;
      if (!fields.length && selected.size) break;
      take(r);
    }
    if (selected.size)
      hits.push({
        id: d.id,
        name: d.name,
        person: d.person,
        fields,
        duration,
        score: candidates[0].score,
        selected: candidates.filter((r) => selected.has(r)),
      });
  }
  return hits.sort((a, b) => b.score - a.score);
}

export const sampleJD = "Python, SQL, Docker, Kubernetes, AWS, FastAPI";
export const samples = [
  [
    "Mira Shah",
    "Mira Shah\nTitle: Backend Engineer\nExperience\nBackend Engineer at Atlas Labs | Jan 2022 – Dec 2024\nBuilt FastAPI services with Python and SQL.\nDeployed Docker containers on Kubernetes in AWS.\nProjects\nAutomated integration testing.\nAchievements: Reduced build time by 35%.\nEducation: B.Tech in Computer Science\nSkills: Python, SQL, Docker, Kubernetes, AWS, FastAPI",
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
