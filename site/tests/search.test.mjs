import { test } from "node:test";
import assert from "node:assert/strict";
import { tokenize, BM25, rrf, Vectors, normalizeTitle, titleMatches } from "../js/search.js";

const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-12, `${a} != ${b}`);
const DOCS = [["robot", "love", "robot"], ["shark", "beach", "town", "chief"], ["robot", "war"]];

test("tokenizer matches the Python fixtures", () => {
  assert.deepEqual(tokenize("The Robots of Amélie's cities!"), ["robot", "amelie", "city"]);
  assert.deepEqual(tokenize("boss glass virus"), ["boss", "glass", "virus"]);
});

test("BM25 score by hand, same formula as Python", () => {
  const bm = BM25.fromPostings(DOCS, { k1: 1.2, b: 0.75 });
  close(bm.idf("robot"), Math.log(1 + (3 - 2 + 0.5) / 2.5));
  const expected = bm.idf("robot") * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / 3));
  close(bm.scores("robot").get(0), expected);
  assert.equal(bm.search("robot shark")[0][0], 1);
  assert.deepEqual([...bm.scores("robot robot")], [...bm.scores("robot")]);
});

test("BM25 varint decoding survives large gaps and tfs", () => {
  const docs = Array.from({ length: 400 }, (_, i) => (i === 0 || i === 399 ? Array(200).fill("rare") : ["filler"]));
  const bm = BM25.fromPostings(docs, { k1: 1.2, b: 0.75 });
  assert.deepEqual(bm.search("rare").map((x) => x[0]), [0, 399]);
});

test("RRF matches the Python fixtures", () => {
  const fused = new Map(rrf([[1, 2, 3], [3, 1]], 60));
  close(fused.get(1), 1 / 61 + 1 / 62);
  assert.deepEqual(rrf([[1, 2, 3], [3, 1]], 60).map((x) => x[0]), [1, 3, 2]);
  assert.deepEqual(rrf([[4, 7], [7, 4]], 60).map((x) => x[0]), [4, 7]);
  assert.ok(!new Map(rrf([[1, 7]], 60, 1)).has(7));
});

test("int8 vectors: best passage per film, dequantised by scale", () => {
  const dim = 2, count = 3;
  const buf = new ArrayBuffer(26); // 6 int8 + 2 pad + 12 float32 + 6 uint16
  new Int8Array(buf, 0, 6).set([127, 0, 0, 127, 90, 90]);
  new Float32Array(buf, 8, 3).set([127, 127, 127]); // offsets are 4-aligned in this fixture
  new Uint16Array(buf, 20, 3).set([0, 1, 1]);
  const v = new Vectors(buf, { count, dim, scales_offset: 8, owner_offset: 20 });
  const res = v.search(Float32Array.from([0, 1]));
  assert.deepEqual(res.map((x) => x[0]), [1, 0]);
  close(res[0][1], 1);
});

test("title lookup: exact after folding case, accents, punctuation and a leading article", () => {
  assert.equal(normalizeTitle("The Matrix"), "matrix");
  assert.equal(normalizeTitle("Léon: The Professional"), "leon the professional");
  const titles = ["Pulp Fiction", "Psycho", "Psycho", "The Matrix", "The Matrix Reloaded"];
  assert.deepEqual(titleMatches(titles, "pulp fiction"), [0]);
  assert.deepEqual(titleMatches(titles, "psycho"), [1, 2]);
  assert.deepEqual(titleMatches(titles, "the matrix!"), [3]);   // not the sequel
  assert.deepEqual(titleMatches(titles, "matrix reloaded"), [4]);
  assert.deepEqual(titleMatches(titles, "a"), []);
  assert.deepEqual(titleMatches(titles, "robot learns to love"), []);
});
