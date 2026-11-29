# One command per step. `make all` rebuilds everything from data/raw/films.jsonl.gz.
PY = uv run python

all: build report test

fetch:      ## re-download the raw snapshot from Wikidata + Wikipedia (network)
	$(PY) -m plotfinder.fetch
build:      ## raw snapshot -> site/data/* and build/faiss.index
	$(PY) -m plotfinder.build
dev:        ## score the dev set with the current config
	$(PY) -m plotfinder.evaluate dev
tune:       ## dev-set grid over model, chunking, BM25 and RRF parameters -> eval/tuning.json
	$(PY) -m plotfinder.evaluate tune
final:      ## the single blind run -> eval/results.json (refuses to run twice)
	$(PY) -m plotfinder.evaluate final
report:     ## write results into site/index.html and README.md
	$(PY) -m plotfinder.report
parity:     ## run the eval queries through the browser code in Node -> eval/parity.json
	npm run parity
serve:
	cd site && python3 -m http.server 8000
test:
	uv run pytest -q
	node --test site/tests/*.test.mjs

.PHONY: all fetch build dev tune final report parity serve test
