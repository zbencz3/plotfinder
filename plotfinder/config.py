"""Every tunable in one place. Values are chosen on the DEV set only; see eval/tuning.json."""

# Embedding model: id for sentence-transformers and the ONNX build transformers.js loads.
MODELS = {
    "minilm": {"st": "sentence-transformers/all-MiniLM-L6-v2", "js": "Xenova/all-MiniLM-L6-v2",
               "pooling": "mean", "query_prefix": "", "max_tokens": 256},
    "bge-small": {"st": "BAAI/bge-small-en-v1.5", "js": "Xenova/bge-small-en-v1.5",
                  "pooling": "cls", "query_prefix": "Represent this sentence for searching relevant passages: ",
                  "max_tokens": 512},
}

# Chosen configuration (filled in from dev tuning).
MODEL = "minilm"
CHUNKING = "passages"      # "first": one vector from the start of the plot (truncated)
                           # "passages": one vector per passage, film score = best passage
                           # "mean": passage vectors averaged into one vector per film
BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60
RRF_DEPTH = 100
SNIPPET_CHARS = 220
