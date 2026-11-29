// Keyword (BM25), semantic (int8 cosine) and hybrid (RRF) search over the shipped files.
// Mirrors plotfinder/text.py, bm25.py and fusion.py; tests in site/tests check parity.

export const STOPWORDS = new Set(`
a an and are as at be but by for from had has have he her hers him his i in into is it its
me my of on or our she that the their them then there these they this to was we were what
when where which while who whom why will with you your`.split(/\s+/).filter(Boolean));

export const fold = (s) => s.normalize("NFKD").replace(/[^\x00-\x7f]/g, "").toLowerCase();

export function stem(t) {
  if (t.length > 4 && t.endsWith("ies")) return t.slice(0, -3) + "y";
  if (t.length > 3 && t.endsWith("s") && !/(ss|us|is)$/.test(t)) return t.slice(0, -1);
  return t;
}

export function tokenize(text) {
  return (fold(text).match(/[a-z0-9]+/g) || [])
    .filter((t) => t.length > 1 && !STOPWORDS.has(t)).map(stem);
}

export class BM25 {
  // terms: string[]; bin: ArrayBuffer laid out as written by plotfinder/build.py
  constructor(terms, bin, n, { k1, b }) {
    this.k1 = k1; this.b = b; this.n = n;
    const bytes = new Uint8Array(bin);
    this.docLen = new Uint16Array(bin.slice(0, 2 * n));
    this.avgdl = this.docLen.reduce((a, x) => a + x, 0) / n;
    let pos = 2 * n;
    const read = () => { let v = 0, s = 0, c; do { c = bytes[pos++]; v += (c & 0x7f) * 2 ** s; s += 7; } while (c & 0x80); return v; };
    const docs = [], tfs = [];
    this.index = new Map();
    for (const term of terms) {
      const df = read(), start = docs.length;
      let doc = 0;
      for (let i = 0; i < df; i++) { doc += read(); docs.push(doc); tfs.push(read()); }
      this.index.set(term, [start, docs.length]);
    }
    this.docs = Int32Array.from(docs); this.tfs = Uint16Array.from(tfs);
  }

  static fromPostings(docTokens, opts) { // for tests: build in memory like Python's BM25(docs)
    const n = docTokens.length, post = new Map();
    docTokens.forEach((d, i) => {
      const c = new Map(); d.forEach((t) => c.set(t, (c.get(t) || 0) + 1));
      [...c.keys()].sort().forEach((t) => { if (!post.has(t)) post.set(t, []); post.get(t).push([i, c.get(t)]); });
    });
    const terms = [...post.keys()].sort(), out = [];
    const v = (x) => { while (x >= 0x80) { out.push((x & 0x7f) | 0x80); x = Math.floor(x / 128); } out.push(x); };
    docTokens.forEach((d) => out.push(d.length & 0xff, d.length >> 8));
    for (const t of terms) { const p = post.get(t); v(p.length); let prev = 0; for (const [doc, tf] of p) { v(doc - prev); v(tf); prev = doc; } }
    return new BM25(terms, new Uint8Array(out).buffer, n, opts);
  }

  idf(term) {
    const r = this.index.get(term), df = r ? r[1] - r[0] : 0;
    return Math.log(1 + (this.n - df + 0.5) / (df + 0.5));
  }

  scores(query) {
    const out = new Map();
    for (const term of new Set(tokenize(query))) {
      const r = this.index.get(term);
      if (!r) continue;
      const idf = this.idf(term);
      for (let j = r[0]; j < r[1]; j++) {
        const i = this.docs[j], tf = this.tfs[j];
        const norm = this.k1 * (1 - this.b + this.b * this.docLen[i] / this.avgdl);
        out.set(i, (out.get(i) || 0) + idf * tf * (this.k1 + 1) / (tf + norm));
      }
    }
    return out;
  }

  search(query, k = 10) {
    return [...this.scores(query)].sort((x, y) => y[1] - x[1] || x[0] - y[0]).slice(0, k);
  }
}

export function rrf(rankings, k = 60, depth = 100) {
  const score = new Map();
  for (const ranking of rankings)
    ranking.slice(0, depth).forEach((doc, i) => score.set(doc, (score.get(doc) || 0) + 1 / (k + i + 1)));
  return [...score].sort((x, y) => y[1] - x[1] || x[0] - y[0]);
}

export class Vectors {
  // bin laid out as written by plotfinder/build.py: int8 vectors | float32 scales | uint16 owner
  constructor(bin, { count, dim, scales_offset, owner_offset }) {
    this.count = count; this.dim = dim;
    this.q = new Int8Array(bin, 0, count * dim);
    this.scale = new Float32Array(bin.slice(scales_offset, scales_offset + 4 * count));
    this.owner = new Uint16Array(bin.slice(owner_offset, owner_offset + 2 * count));
  }

  // query: normalised Float32Array. Film score = cosine of its best passage.
  search(query, k = 10) {
    const best = new Map(), { q, dim } = this;
    for (let r = 0; r < this.count; r++) {
      let dot = 0;
      for (let j = 0, o = r * dim; j < dim; j++) dot += q[o + j] * query[j];
      const s = dot / this.scale[r], f = this.owner[r];
      if (!(best.get(f) >= s)) best.set(f, s);
    }
    return [...best].sort((x, y) => y[1] - x[1] || x[0] - y[0]).slice(0, k);
  }
}

// Exact title lookup, separate from the three evaluated methods (which read plot text only).
// "The Matrix", "matrix" and "the matrix!" all normalise to "matrix".
export const normalizeTitle = (s) => fold(s).replace(/[^a-z0-9]+/g, " ").trim().replace(/^(the|a|an) /, "");

export function titleMatches(titles, query) {
  const q = normalizeTitle(query);
  if (q.length < 2) return [];
  const out = [];
  titles.forEach((t, i) => { if (normalizeTitle(t) === q) out.push(i); });
  return out;
}
