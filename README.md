# plotfinder

Find a film by describing its plot, not its name. Three ways of searching
<!-- num:films -->5,000<!-- /num --> Wikipedia film plots are compared on
hand-written queries the system had not seen:

- **Keyword**: BM25 over the plot text.
- **Semantic**: sentence embeddings (all-MiniLM-L6-v2), cosine similarity.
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
<!-- /results:table -->

*Recall@5*: share of the correct films in the top five. *MRR*: mean of 1/rank of the
first correct film. "Names" queries mention a character or a rare word; "descriptions"
only paraphrase the plot. All numbers come from [eval/results.json](eval/results.json);
a test fails if this README or the site disagrees with it.

### Where each method fails

<!-- results:failures -->
<!-- /results:failures -->

## How it works

```
data/raw/films.jsonl.gz      Wikipedia Plot sections + revision ids (the snapshot)
        │  plotfinder.build
        ▼
site/data/meta.json          titles, years, snippets
site/data/vectors.bin        int8 passage vectors + per-vector scale + owning film
site/data/bm25.bin, terms.txt  BM25 postings (varint-packed)
build/faiss.index            the same vectors for the offline evaluation
```

- **Corpus.** The 5,000 films with the most Wikipedia language editions (Wikidata
  sitelinks) whose English article has a Plot section of at least 120 words.
- **Embeddings.** Each plot is split into passages of whole sentences that fit the
  model's 256-token window; a film's score is its best passage. Vectors are quantized
  to int8 with one scale per vector. The evaluation searches the same int8 vectors the
  browser gets, through a FAISS inner-product index.
- **BM25.** Okapi BM25 with a small stopword list and a plural-only stemmer. The Python
  and JavaScript versions share test fixtures.
- **Hybrid.** RRF: score = Σ 1/(k + rank) over the two top-100 lists.
- **Browser parity.** `npm run parity` runs every eval query through the browser code
  (q8 ONNX model, JS BM25 and fusion) in Node and writes [eval/parity.json](eval/parity.json),
  so the gap between the reported numbers and what the page does is measured too.

## Rebuild

Needs [uv](https://docs.astral.sh/uv/) and Node 20+.

```bash
uv sync && npm install
make build     # raw snapshot -> site/data/* (offline, ~10 min on a laptop CPU)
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
- **One embedding model, one size.** all-MiniLM-L6-v2 was picked on the dev set against
  bge-small-en-v1.5; larger models would likely do better and would not fit a phone.
- **Hand-written queries.** 64 queries by one person, who knew the films. 30 blind
  queries give wide error bars: one query is 3.3 points of recall@5.
- **Plot summaries, not films.** Search only sees what Wikipedia's editors wrote.

## License and attribution

Code: MIT ([LICENSE](LICENSE)). Plot text and snippets: from
[Wikipedia](https://en.wikipedia.org/), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); each record keeps the
article title and revision id it was taken from, and each result on the site links to
its article. Embedding model: all-MiniLM-L6-v2 (Apache 2.0).

Built by Zsolt Bencze · zbencz3@protonmail.com
