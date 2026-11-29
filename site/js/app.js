import { BM25, Vectors, rrf, titleMatches } from "./search.js";
import { FilmMap } from "./map.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const $ = (id) => document.getElementById(id);
const MAP_HINT = "Drag to turn it; scroll, pinch or use + − to zoom; shift-drag or two fingers to pan. Tap a dot for its title.";
const state = { meta: null, bm25: null, vectors: null, embed: null, manifest: null, modelPct: 0, map: null };

function setStatus(text, pct, ready = false) {
  $("status-text").textContent = text;
  $("bar-fill").style.width = `${Math.round((pct || 0) * 100)}%`;
  $("status").classList.toggle("ready", ready);
}

// Data files are revalidated on every load (a cheap 304 when unchanged): GitHub Pages caches for
// 10 minutes, and new code paired with a stale manifest breaks the page after a deploy.
const NO_STALE = { cache: "no-cache" };

async function fetchBytes(path) {
  const r = await fetch(path, NO_STALE);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.arrayBuffer();
}

async function loadIndex() {
  const manifest = state.manifest = await (await fetch("data/manifest.json", NO_STALE)).json();
  const [meta, terms, bm, vec] = await Promise.all([
    fetch("data/meta.json", NO_STALE).then((r) => r.json()),
    fetch("data/terms.txt", NO_STALE).then((r) => r.text()),
    fetchBytes("data/bm25.bin"),
    fetchBytes("data/vectors.bin"),
  ]);
  state.meta = meta;
  state.bm25 = new BM25(terms.split("\n"), bm, manifest.films, manifest.bm25);
  state.vectors = new Vectors(vec, manifest.vectors);
  fetchBytes("data/map.bin").then((bin) => {
    const mm = manifest.map;
    state.map = new FilmMap($("map"), bin, meta, mm.labels, (i) => {
      $("map-cap").textContent = i < 0 ? MAP_HINT
        : `${state.meta[i].t} (${state.meta[i].y}): ${state.meta[i].s}`;
    });
    $("zoom-in").onclick = () => state.map.zoomBy(1.6);
    $("zoom-out").onclick = () => state.map.zoomBy(1 / 1.6);
    $("zoom-reset").onclick = () => state.map.reset();
    if (state.lastHits) state.map.highlight(state.lastHits, state.lastTitles || []);
    $("map-note").textContent = `Films with similar plots sit close together. Squashing 384 dimensions into 3 bends `
      + `distances, though: of each film's 10 nearest neighbours, on average ${(mm.knn10_preserved * 10).toFixed(1)} `
      + `stay among its 10 nearest on the map. Clusters are real; exact distances aren't. `
      + `Your search results light up in red.`;
  }).catch((e) => { $("map-note").textContent = `The map could not be loaded. (${e.name}: ${e.message})`; });
}

async function loadModel() {
  const { pipeline } = await import(TRANSFORMERS);
  const files = new Map();
  const extractor = await pipeline("feature-extraction", state.manifest.model.js, {
    dtype: "q8",
    progress_callback: (p) => {
      if (p.status !== "progress" || !p.total) return;
      files.set(p.file, [p.loaded, p.total]);
      let loaded = 0, total = 0;
      for (const [l, t] of files.values()) { loaded += l; total += t; }
      state.modelPct = loaded / total;
      setStatus(`Keyword search is ready. Downloading the embedding model, ${(total / 1e6).toFixed(0)} MB, once… ${Math.round(state.modelPct * 100)}%`, state.modelPct);
    },
  });
  const { pooling, query_prefix } = state.manifest.model;
  state.embed = async (q) => (await extractor(query_prefix + q, { pooling, normalize: true })).data;
}

async function search(query, mode) {
  const k = 100, { bm25, vectors, manifest } = state;
  const kw = () => bm25.search(query, k);
  if (mode === "keyword" || !state.embed) return { hits: kw(), label: "BM25", used: "keyword" };
  const sem = vectors.search(await state.embed(query), k);
  if (mode === "semantic") return { hits: sem, label: "cosine", used: "semantic" };
  const fused = rrf([kw().map((x) => x[0]), sem.map((x) => x[0])], manifest.rrf.k, manifest.rrf.depth);
  return { hits: fused, label: "RRF", used: "hybrid" };
}

const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function render({ hits, label, used }, mode) {
  const list = $("results");
  state.lastHits = hits.map((x) => x[0]);
  state.lastTitles = titleMatches(state.meta.map((f) => f.t), $("q").value);
  renderTitleMatch(state.lastTitles);
  if (state.map) state.map.highlight(state.lastHits, state.lastTitles);
  if (!hits.length) { list.innerHTML = `<li class="empty">No film shares a word with that query. Try Semantic.</li>`; return; }
  list.innerHTML = hits.slice(0, 5).map(([i, s]) => {
    const f = state.meta[i];
    return `<li><div class="r-head"><a class="r-title" href="https://en.wikipedia.org/wiki/${encodeURIComponent(f.w)}" target="_blank" rel="noopener">${esc(f.t)}</a>
      <span class="r-year">${f.y ?? ""}</span><span class="r-score">${label} ${s.toFixed(label === "RRF" ? 4 : 3)}</span></div>
      <p class="r-snip">${esc(f.s)}</p></li>`;
  }).join("");
  if (used !== mode) list.insertAdjacentHTML("afterbegin", `<li class="empty">Showing keyword results while the model downloads. They'll switch to ${mode} when it's ready.</li>`);
}

function renderTitleMatch(ids) {
  const box = $("title-match");
  if (!ids.length) { box.innerHTML = ""; return; }
  const films = ids.map((i) => {
    const f = state.meta[i];
    return `<a class="r-title" href="https://en.wikipedia.org/wiki/${encodeURIComponent(f.w)}" target="_blank" rel="noopener">${esc(f.t)}</a> <span class="r-year">${f.y ?? ""}</span>`;
  }).join(" · ");
  box.innerHTML = `<span class="tm-kicker">Title match</span><p>${films}</p>
    <p class="tm-note">An exact title lookup, kept apart from the search below: the three methods read plot text only, and the evaluation measures them on plots.</p>`;
}

let pending = null;
async function run() {
  const query = $("q").value.trim();
  const mode = document.querySelector("input[name=mode]:checked").value;
  if (!query || !state.bm25) return;
  const url = new URL(location);
  url.searchParams.set("q", query); url.searchParams.set("mode", mode);
  history.replaceState(null, "", url);
  pending = { query, mode };
  const res = await search(query, mode);
  if (pending.query === query && pending.mode === mode) render(res, mode);
}

$("form").addEventListener("submit", (e) => { e.preventDefault(); run(); });
document.querySelectorAll("input[name=mode]").forEach((r) => r.addEventListener("change", run));
document.querySelectorAll(".ex").forEach((b) => b.addEventListener("click", () => { $("q").value = b.textContent; run(); }));

// Rank chart: tap/hover/focus a row to show its query and ranks under the chart.
document.querySelectorAll(".rankviz .rows li").forEach((li) => {
  const show = () => {
    document.querySelectorAll(".rankviz .rows li.on").forEach((x) => x.classList.remove("on"));
    li.classList.add("on");
    $("viz-cap").textContent = li.dataset.cap;
  };
  ["mouseenter", "focus", "click"].forEach((ev) => li.addEventListener(ev, show));
});

const params = new URLSearchParams(location.search);
if (params.get("q")) $("q").value = params.get("q");
const m = document.querySelector(`input[name=mode][value="${params.get("mode")}"]`);
if (m) m.checked = true;

(async () => {
  try {
    setStatus("Loading the index…", 0.05);
    await loadIndex();
    setStatus("Keyword search is ready. Loading the embedding model…", 0);
    run();
  } catch (e) {
    setStatus(`Could not load the index: ${e.message}`, 0);
    return;
  }
  try {
    await loadModel();
    setStatus(`Ready: ${state.manifest.films.toLocaleString("en")} films, all three methods, searched on this device.`, 1, true);
    run();
  } catch (e) {
    setStatus(`The embedding model failed to load (${e.message}). Keyword search still works.`, 0, true);
  }
})();
