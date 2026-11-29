# plotfinder

Find a film by describing its plot, not its name. Three ways of searching
<!-- num:films -->5,000<!-- /num --> Wikipedia film plots are compared on
hand-written queries the system had not seen:

- **Keyword**: BM25 over the plot text.
- **Semantic**: sentence embeddings (bge-small-en-v1.5), cosine similarity.
- **Hybrid**: both rankings fused with reciprocal rank fusion (RRF).

The demo is a static page. The query is embedded in your browser with
transformers.js and searched against vectors shipped as static files, and BM25
runs in the browser too. There is no server, no API key and no running cost.

**Demo:** https://zbencz3.github.io/plotfinder/

## Results

<!-- num:total_queries -->64<!-- /num --> queries, each with its correct film(s), were written
before anything was run. <!-- num:blind_n -->30<!-- /num --> were frozen as a blind set, and
its SHA-256 was committed ([eval/blind.sha256](eval/blind.sha256)) before the first retrieval
run. Every choice (model, chunking, BM25 and RRF parameters) was made on the other
<!-- num:dev_n -->34<!-- /num --> (the dev set). The blind set was then scored once.

<!-- results:table -->
| Method | Blind R@5 | Blind MRR | Names R@5 | Descr. R@5 | Dev R@5 | Dev MRR |
|---|---:|---:|---:|---:|---:|---:|
| Keyword (BM25) | 0.87 | 0.77 | **1.00** | 0.82 | 0.88 | 0.80 |
| Semantic (embeddings) | 0.83 | 0.76 | 0.88 | 0.82 | 0.74 | 0.64 |
| Hybrid (RRF) | **0.93** | **0.81** | **1.00** | **0.91** | **0.94** | **0.85** |
<!-- /results:table -->

*Recall@5*: share of the correct films in the top five. *MRR*: mean of 1/rank of the
first correct film. *Names* and *Descr.* split the blind set: queries that mention a
character or a rare word, and queries that only paraphrase the plot. All numbers come from [eval/results.json](eval/results.json);
a test fails if this README or the site disagrees with it.

### Where each method fails

<!-- results:failures -->
- *"woman wakes up from a coma and hunts down the assassins who shot her at her wedding"* → Kill Bill: Volume 1 (blind; keyword #91, semantic #1, hybrid #4). Keyword misses a paraphrase. The plot calls her “the Bride” and never says wedding, shot, hunt or wakes, so BM25 has little more than “coma” and “assassin”. The embedding gets the meaning and ranks it first; fusion still drags it to #4 because the keyword list put it at #91.
- *"Inigo Montoya hunts the six-fingered man"* → The Princess Bride (dev; keyword #1, semantic not in top 100, hybrid #5). Embeddings miss a rare name. “Inigo Montoya” appears ten times in the plot, so BM25 ranks the film first; to the embedding model the name carries no meaning, and the film is not in its top 100 at all.
- *"poor family cons their way into jobs with a rich household"* → Parasite (blind; keyword #45, semantic not in top 100, hybrid #93). Both miss. The plot never says poor, rich or con; it narrates the particular jobs (a tutor, a housekeeper). The embedding of its opening ranks other family dramas such as A Separation and Shoplifters higher.
- *"guy slowly realizes his whole life is a reality TV show"* → The Truman Show (blind; keyword not in top 100, semantic #14, hybrid #28). Fusion is not always better than its best input. The plot says “television”, never “TV”, and BM25 ranks it 103rd, just outside the 100 it passes on. The embedding gets close (#14), but with no keyword vote the fused rank falls to #28.
<!-- /results:failures -->

## How it works

```
data/raw/films.jsonl.gz      Wikipedia Plot sections + revision ids (the snapshot)
        │  plotfinder.build
        ▼
site/data/meta.json          titles, years, snippets
site/data/vectors.bin        int8 film vectors + per-vector scale
site/data/bm25.bin, terms.txt  BM25 postings (varint-packed)
site/data/map.bin            3D UMAP coordinates of the film vectors (for the map)
build/faiss.index            the same vectors for the offline evaluation
```

- **Corpus.** The 5,000 films with the most Wikipedia language editions (Wikidata
  sitelinks) whose English article has a Plot section of at least 120 words.
- **Embeddings.** bge-small-en-v1.5 (384 dimensions) embeds the first 512 tokens of each
  plot, cut at a sentence boundary; queries get the model's retrieval prefix. On the dev
  set this beat all-MiniLM-L6-v2, and it beat splitting every plot into passages or
  averaging them (grid in [eval/tuning.json](eval/tuning.json)). Vectors are quantized to
  int8 with one scale per vector. The evaluation searches the same int8 vectors the
  browser gets, through a FAISS inner-product index.
- **BM25.** Okapi BM25 with a small stopword list and a plural-only stemmer. The Python
  and JavaScript versions share test fixtures.
- **Hybrid.** RRF: score = Σ 1/(k + rank) over the two top-100 lists, k = 30.
- **BM25 parameters.** k1 = 0.9, b = 0.5, chosen on dev.
- **Title lookup.** The three methods read plot text only, so typing a title such as
  "pulp fiction" finds nothing when the plot never repeats it. The page adds a separate,
  clearly labelled exact title match above the results; it is not part of any method and
  plays no part in the evaluation.
- **The map.** The 5,000 film vectors projected to 3D with UMAP (cosine, seed 42) and drawn
  as a rotating point cloud you can turn, zoom and pan; more film names appear as you zoom
  in, and search results light up on it. The build measures how much the
  projection distorts: the share of each film's 10 nearest neighbours that stay among its 10
  nearest on the map is stored in `site/data/manifest.json` and shown under the map.
- **Browser parity.** `npm run parity` runs every eval query through the browser code
  (the int8 ONNX model, JS BM25 and fusion) in Node and writes [eval/parity.json](eval/parity.json),
  so the gap between the reported numbers and what the page does is measured too.

<!-- results:parity -->
In the browser, with the int8 model the page actually loads, blind recall@5 / MRR are: keyword 0.87 / 0.77 (reported 0.87 / 0.77); semantic 0.87 / 0.76 (reported 0.83 / 0.76); hybrid 0.93 / 0.83 (reported 0.93 / 0.81). Identical top-5 lists to the Python run: keyword 30/30, semantic 8/30, hybrid 15/30. With the full-precision ONNX model in the same JavaScript: keyword 30/30, semantic 30/30, hybrid 30/30, so the gap comes from quantizing the model, not from the JavaScript port ([eval/parity_fp32.json](eval/parity_fp32.json)).
<!-- /results:parity -->

## Rebuild

Needs [uv](https://docs.astral.sh/uv/) and Node 20+.

```bash
uv sync && npm install
make build     # raw snapshot -> site/data/* (offline; a few minutes, faster on Apple GPU)
make report    # results -> README.md and site/index.html
make test
make serve     # http://localhost:8000
```

`make fetch` re-downloads the snapshot from Wikidata and Wikipedia; `make tune` reruns
the dev-set grid ([eval/tuning.json](eval/tuning.json)). `make final` is the blind run;
it checks the committed hash and refuses to run if a blind result already exists.

## Limits

- **Small corpus.** 5,000 well-known films. Ranking is easier when there are fewer
  near neighbours, and these plots are long and carefully written.
- **One embedding model, one size.** bge-small-en-v1.5 was picked over all-MiniLM-L6-v2
  on 34 dev queries. Larger models would likely do better and would not suit a phone.
  Only the first 512 tokens of each plot are embedded, so late twists are invisible to
  semantic search (BM25 still sees the whole plot).
- **Tuned on 34 queries.** Six model/chunking set-ups plus BM25 and RRF parameters were
  chosen on a small dev set; dev numbers are optimistic, which is why blind comes first.
- **Hand-written queries.** 64 queries by one person, who knew the films. 30 blind
  queries give wide error bars: one query is 3.3 points of recall@5.
- **The map is a sketch.** Three dimensions cannot hold 384; neighbourhoods survive only in
  part, so the map shows clusters, not exact distances. Search never uses it.
- **Plot summaries, not films.** Search only sees what Wikipedia's editors wrote.

## License and attribution

Code: MIT ([LICENSE](LICENSE)). Plot text and snippets: from
[Wikipedia](https://en.wikipedia.org/), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); each record keeps the
article title and revision id it was taken from, and each result on the site links to
its article. Embedding model: [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT).

Built by Zsolt Bencze · zbencz3@protonmail.com
