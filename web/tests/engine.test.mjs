import { test } from "node:test";
import assert from "node:assert/strict";
import {
  index,
  rank,
  answer,
  terms,
  chunks,
  samples,
  sampleJD,
  weights,
} from "../shared/engine.mjs";
const d = index(samples);
test("retrieval evidence across sections", () => {
  const hits = answer(d, "Who used Docker and AWS?");
  assert.equal(hits.length, 3);
  assert.equal(hits.find((h) => h.name === "Daniel Kim").selected.length, 2);
});
test("unknown candidate and no evidence", () => {
  assert.deepEqual(answer(d, "C++", "unknown"), []);
  assert.deepEqual(answer(d, "Who built CUDA?"), []);
});
test("same name, unique documents and scope", () => {
  const dup = index([
    { id: "a", name: "Alex", text: "C++" },
    { id: "b", name: "Alex", text: "C#" },
  ]);
  assert.deepEqual(answer(dup, "C++", "b"), []);
  assert.equal(answer(dup, "C++", "a")[0].id, "a");
});
test("token and chunk boundaries", () => {
  assert.throws(() => chunks("abc", 2, 2));
  assert.deepEqual(terms("C++ C# .NET"), ["c++", "c#", ".net"]);
  assert.equal(chunks("page one\fpage two")[1].page, 2);
});
test("model schema and semantic scoring", () => {
  assert.throws(() => weights({ weights: [-1, 1, 1] }));
  const w = weights({
    schema: "resume-evidence-v1",
    weights: [0.55, 0.3, 0.15],
  });
  assert.equal(rank(d, sampleJD, { get: () => [1, 0] }, w)[0].score, 100);
  assert.equal(rank(d, sampleJD, null)[0].name, "Mira Shah");
});
