import { test } from "node:test";
import assert from "node:assert/strict";
import { answer, index, rank, chunks, terms } from "../shared/engine.mjs";
import { compose, experience, audit, verbalize } from "../shared/report.mjs";

const text = [
  "Asha Rao",
  "Professional Title: Backend Engineer",
  "Location: Mumbai",
  "Technical Skills: AWS, Docker, PostgreSQL",
  "Work Experience",
  "Engineer at Oak Labs | Jan 2020 – Dec 2022",
  "Senior Engineer at Acorn | 06/2022 - 12/2023",
  "Built Python services.",
  "Academic Projects: Built an indoor map.\fReduced load time by 30%.",
  "Awards & Honors: Won the research medal.",
  "Education: B.Tech, 2015 - 2019",
  "Community Initiatives:",
  "Organized a free coding workshop.",
].join("\n");
const docs = index([
  { id: "1", name: "Resume · 1", text },
  {
    id: "2",
    name: "Other · 2",
    text: "Lee Chen\nTechnical Skills: Java\nProjects: Built a Java game.",
  },
]);
const reply = (q) => compose(answer(docs, q)[0], q);
test("Multiple formats, headings across pages, and an unseen custom section", () => {
  const r = chunks(text);
  assert.equal(
    r.find((x) => x.quote.startsWith("Reduced")).section,
    "Projects",
  );
  assert.equal(r.find((x) => x.quote.startsWith("Reduced")).page, 2);
  assert.match(reply("Which community initiatives has Asha led?"), /workshop/);
  assert.match(reply("What is Asha's designation?"), /Backend Engineer/);
  assert.match(reply("Where did Asha work?"), /Oak Labs/);
  assert.match(
    reply("What did Asha achieve?").toLowerCase(),
    /medal|load time/,
  );
});
test("Time spans merge overlaps and ignore unrelated education dates", () => {
  const q = "How much experience does Asha have?";
  assert.match(reply(q), /4 years of documented/);
  assert.equal(experience(chunks(text)).months, 48);
  const asOf = new Date("2025-03-12T00:00:00Z");
  const work = chunks(
    "Experience\nJan 2024 — Present\nFeb 2024 – July 2024\nOct 2026 – Present",
  );
  assert.equal(experience(work, asOf).months, 15);
  assert.equal(experience(work, asOf).overlap, true);
  assert.equal(
    experience(chunks("Experience: 2019 to 2022"), asOf).coarse,
    true,
  );
  assert.equal(
    experience(chunks("Summary: 5+ years of experience")).claim,
    "5+ years",
  );
  assert.equal(
    experience(chunks("Education: January 2021 - March 2022")).months,
    0,
  );
});
test("Candidate scope, aliases and unsupported claims", () => {
  assert.deepEqual(
    answer(docs, "What are Asha's skills?").map((r) => r.id),
    ["1"],
  );
  assert.deepEqual(
    answer(docs, "Who used CUDA?", null, { get: () => [1] }),
    [],
  );
  assert.deepEqual(answer(docs, "Does Asha know Java?"), []);
  assert.deepEqual(terms("Amazon Web Services, Postgres, K8s"), [
    "aws",
    "postgresql",
    "kubernetes",
  ]);
  assert.match(reply("What are Asha’s projects?"), /indoor map/);
});
test("Rank and ATS trace job terms to professional sections, exclude contact and identity", () => {
  const [r] = rank(docs, "Backend Python Docker Mumbai Asha", null);
  assert.deepEqual(r.missing, ["mumbai", "asha"]);
  const a = audit(r, false);
  assert.equal(
    a.metrics.reduce((s, v) => s + v[2], 0),
    100,
  );
  assert.ok(
    a.groups.some(
      (g) => g.section === "Title" && g.matches.includes("backend"),
    ),
  );
  assert.ok(a.score >= 0 && a.score <= 100);
  const sem = audit(rank(docs, "Python", { get: () => [1] })[0], true);
  assert.equal(sem.metrics.length, 4);
  assert.equal(
    sem.metrics.reduce((s, v) => s + v[2], 0),
    100,
  );
  assert.ok(sem.score > a.score);
});
test("On-device generation fails closed on invented quantities and unavailable models", async () => {
  const q = "How many years of experience does Asha have?";
  const h = answer(docs, q)[0],
    draft = compose(h, q);
  const signal = new AbortController().signal;
  const prior = globalThis.LanguageModel;
  try {
    globalThis.LanguageModel = { availability: async () => "unavailable" };
    assert.equal(await verbalize(h, q, draft, signal), null);
    globalThis.LanguageModel = {
      availability: async () => "available",
      create: async () => ({
        prompt: async () => draft.replace("4 years", "24 years"),
        destroy() {},
      }),
    };
    assert.equal(await verbalize(h, q, draft, signal), null);
  } finally {
    globalThis.LanguageModel = prior;
  }
});
