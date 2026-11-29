// Run the eval queries through the code the browser runs (q8 ONNX model via transformers.js,
// int8 vectors, JS BM25 and RRF) and compare with the Python evaluation in eval/results.json.
// Writes eval/parity.json (q8, what the page loads) or eval/parity_<dtype>.json with
// PARITY_DTYPE=fp32. Python's numbers are the reported ones; this measures the gap.
import { readFileSync, writeFileSync } from "node:fs";
import { pipeline } from "@huggingface/transformers";
import { BM25, Vectors, rrf } from "../site/js/search.js";

const D = new URL("../site/data/", import.meta.url);
const buf = (f) => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const manifest = JSON.parse(readFileSync(new URL("manifest.json", D)));
const meta = JSON.parse(readFileSync(new URL("meta.json", D)));
const bm25 = new BM25(readFileSync(new URL("terms.txt", D), "utf8").split("\n"), buf("bm25.bin"), manifest.films, manifest.bm25);
const vectors = new Vectors(buf("vectors.bin"), manifest.vectors);
const DTYPE = process.env.PARITY_DTYPE || "q8"; // q8 is what the page loads; fp32 isolates quantization effects
const extractor = await pipeline("feature-extraction", manifest.model.js, { dtype: DTYPE });
const results = JSON.parse(readFileSync(new URL("../eval/results.json", import.meta.url)));
const sets = Object.fromEntries(["dev", "blind"].map((s) => [s, JSON.parse(readFileSync(new URL(`../eval/${s}.json`, import.meta.url)))]));
const qidToDoc = new Map(JSON.parse(readFileSync(new URL("../build/corpus_qids.json", import.meta.url))).map((q, i) => [q, i]));

const out = {};
for (const [name, queries] of Object.entries(sets)) {
  const agg = { keyword: [0, 0], semantic: [0, 0], hybrid: [0, 0] };
  let sameTop5 = { keyword: 0, semantic: 0, hybrid: 0 };
  const py = new Map(results[name].queries.map((q) => [q.id, q]));
  for (const q of queries) {
    const rel = new Set(q.answer_qids.map((a) => qidToDoc.get(a)));
    const kw = bm25.search(q.query, 100).map((x) => x[0]);
    const emb = (await extractor(manifest.model.query_prefix + q.query, { pooling: manifest.model.pooling, normalize: true })).data;
    const sem = vectors.search(emb, 100).map((x) => x[0]);
    const hyb = rrf([kw, sem], manifest.rrf.k, manifest.rrf.depth).map((x) => x[0]).slice(0, 100);
    for (const [m, ranked] of Object.entries({ keyword: kw, semantic: sem, hybrid: hyb })) {
      const top5 = ranked.slice(0, 5);
      agg[m][0] += top5.filter((d) => rel.has(d)).length / rel.size;
      const first = ranked.findIndex((d) => rel.has(d));
      agg[m][1] += first >= 0 ? 1 / (first + 1) : 0;
      const pyTitles = py.get(q.id).top5[m];
      const jsTitles = top5.map((d) => meta[d].w.replaceAll("_", " "));
      if (JSON.stringify(pyTitles) === JSON.stringify(jsTitles)) sameTop5[m]++;
    }
  }
  out[name] = Object.fromEntries(Object.entries(agg).map(([m, [r, rr]]) => [m, {
    "recall@5": r / queries.length, mrr: rr / queries.length,
    python_recall5: results[name].metrics[m]["recall@5"], python_mrr: results[name].metrics[m].mrr,
    identical_top5: `${sameTop5[m]}/${queries.length}`,
  }]));
}
writeFileSync(new URL(DTYPE === "q8" ? "../eval/parity.json" : `../eval/parity_${DTYPE}.json`, import.meta.url), JSON.stringify(out, null, 1) + "\n");
console.log(JSON.stringify(out, null, 1));
