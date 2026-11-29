"""Every tunable in one place. Values are chosen on the DEV set only; see eval/tuning.json."""

# Embedding model: id for sentence-transformers and the ONNX build transformers.js loads.
MODELS = {
    "minilm": {"st": "sentence-transformers/all-MiniLM-L6-v2", "js": "Xenova/all-MiniLM-L6-v2",
               "pooling": "mean", "query_prefix": "", "max_tokens": 256},
    "bge-small": {"st": "BAAI/bge-small-en-v1.5", "js": "Xenova/bge-small-en-v1.5",
                  "pooling": "cls", "query_prefix": "Represent this sentence for searching relevant passages: ",
                  "max_tokens": 512},
}

# Chosen on the dev set (eval/tuning.json). Rule, fixed before tuning: best hybrid recall@5,
# then hybrid MRR, then fewer shipped vectors. bge-small + first 512 tokens won on all three.
MODEL = "bge-small"
CHUNKING = "first"         # "first": one vector from the start of the plot (truncated)
                           # "passages": one vector per passage, film score = best passage
                           # "mean": passage vectors averaged into one vector per film
BM25_K1 = 0.9
BM25_B = 0.5
RRF_K = 30
RRF_DEPTH = 100
SNIPPET_CHARS = 220
