# FastAPI Hybrid Content Retrieval (MRR@3 ≥ 0.9)

A modular hybrid, **lexical + semantic** content retriever exposed via **FastAPI**. On a real-world dataset of blogposts (Paul Graham essays as default, but easily extendable), it achieves **MRR@3 ≈ 0.91** and **Hit@3 ≈ 95.8%** on a synthetic-but-grounded evaluation set.

## Quick Start

### 1. Set up the environment

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If you want to generate your own evaluation queries using OpenAI, add a `.secrets.yaml` in the repo root:

```yaml
OPENAI_API_KEY: sk-xxxxxxxxxxxxxxxxxxxx
```

### 2. Generate a blogpost dataset

```bash
python scripts/01_generate_blogpost_dataset.py --blog pg
```

Key flags:

- `--blog`: choices `pg` (Paul Graham) or `ur` (Unqualified Reservations)

Outputs:

```
data/blogposts/pg/*.json
data/html_cache/pg/*.html
```

### 3) Generate evaluation queries (optional, uses OpenAI)

```bash
python scripts/02_generate_evaluation_set_parallel.py --concurrency 1 --model-alias gpt-5-nano
```

Key flags:

- `--model-alias`: one of `gpt-5-nano` (default), `gpt-5-mini`, `gpt-5`
- `--concurrency`: number of parallel workers for API calls (tested up to 6)

Notes:

- This takes a few minutes with `--concurrency` = 6
- The total cost for ~230 API calls with this prompt and blogpost input is ~$0.20

Outputs:

```
artifacts/evaluation_data_custom_pg.jsonl
artifacts/evaluation_data_custom_pg.json
artifacts/evaluation_data_custom_pg.csv
```

### 4) Build embeddings + lexical features

```bash
python scripts/03_generate_embeddings.py --blog pg --min-df 2
```

Tip: `--min-df 2` shrinks the TF‑IDF matrix ~50% on PG posts with minimal accuracy drop.

Outputs:

```
artifacts/features/<HASH>/
├─ text_chunks_index.npz # dense vectors + masks + post ids/titles
├─ tfidf_chunks_csr.npz
├─ tfidf_vectorizer.pkl
├─ bm25.pkl # optional if rank_bm25 installed
├─ posts_meta.json # {post_id: {title, url, snippet}}
└─ meta.json
```

### 5) Serve the FastAPI app locally

Either set `FEATURES_DIR` to that folder OR copy it into `app/features/`.

```bash
export FEATURES_DIR=artifacts/features/<HASH>
uvicorn app.main:app --reload --port 8080
```

Quick checks:

```bash
curl http://localhost:8080/health
# -> {"status":"OK"}

# one-off query (default K=3, return_mode=slug)
curl -s -X POST 'http://localhost:8080/predict' \
	-H 'Content-Type: application/json' \
	-d '{"instances":[{"text_input":"startup ideas"}]}'
```

Override the return format at request time (or via env `RETURN_MODE`):

```bash
curl -s -X POST 'http://localhost:8080/predict?mode=title' \
	-H 'Content-Type: application/json' \
	-d '{"instances":[{"text_input":"startup ideas"}]}'
```

### 6) Evaluate

```bash
python scripts/04_evaluate_with_stats.py --eval-path artifacts/evaluation_data_custom_pg.json
```

Example output:

```
MRR@3 = 0.9147
Hit@3 = 95.8%
Throughput ≈ 10–30 it/s
Latency = μ ± σ s
```

## Demo queries

Here are a few example requests you can run against the local FastAPI service once it's up.
**1) Default mode (`slug`)**

```bash
curl -s -X POST 'http://localhost:8080/predict' \
	-H 'Content-Type: application/json' \
	-d '{"instances":[{"text_input":"startup ideas"}]}'

# -> {"predictions":[{"ranked_documents":["2012_How_to_Get_Startup_Ideas_eb63e023","2005_Ideas_for_Startups_a3c89c49","2014_Before_the_Startup_c07f0a78"]}]}
```

**2) Titles instead of slugs**

```bash
curl -s -X POST 'http://localhost:8080/predict?mode=title' \
	-H 'Content-Type: application/json' \
	-d '{"instances":[{"text_input":"build an api"}]}'

# -> {"predictions":[{"ranked_documents":["How to do what you love","Startups in 13 sentences","A plan for spam"]}]}
```

**3) Rich mode (title + url + snippet)**
Useful for quick eyeballing of results.

```bash
curl -s -X POST 'http://localhost:8080/predict?mode=rich' \
	-H 'Content-Type: application/json' \
	-d '{"instances":[{"text_input":"wealth inequality"}]}'

# -> {"predictions":[{"ranked_documents":[{"title":"Economic Inequality", "url":"https://...", "snippet":"..."} , {...}, {...}]}]}
```

> Tip: You can also set defaults via env vars, e.g. `RETURN_MODE=title` and `K=5`.

## API

- **Health**: `GET /health` → `{"status":"OK"}`
- **Predict**: `POST /predict`
- Body: `{"instances": [{"text_input": "<query>"}]}`
- Query param (optional): `mode=slug|title|rich|title_para`
- Response (slug mode, default): `{"predictions":[{"ranked_documents":["<post_id>", "<post_id>", "<post_id>"]}]}`

### Environment variables

- `FEATURES_DIR`: absolute/relative path to the features folder (defaults to `app/features/`).
- `TEXT_MODEL`: sentence-transformers model (default `BAAI/bge-small-en-v1.5`).
- `RETURN_MODE`: `slug` (default) | `title` | `rich` | `title_para`.
- `RRF_K`: reciprocal-rank-fusion constant (default `60`).
- `K`: number of results to return (default `3`).
- `AIP_HEALTH_ROUTE`, `AIP_PREDICT_ROUTE`: override route names if needed.

## Design Highlights

- **Hybrid retrieval**: cosine similarity over **dense** BGE vectors + BM25/TF‑IDF for **lexical**; fused with RRF.
- **Modular pipeline**: `Data → Evaluation → Embeddings → API → Metrics` as independent scripts.
- **Extensible**: add a new site by implementing a `SiteAdapter` subclass in `01_generate_blogpost_dataset.py`.
- **Reproducible**: artifact folders are content‑hash keyed; re-runs are idempotent.

## Extending to another blog/site

1. Add a `SiteAdapter` subclass to `scripts/01_generate_blogpost_dataset.py` that implements:

```python
class MyNewBlogAdapter(SiteAdapter):
	key = "newblog"
	def parse_archive(...): ...
	def choose_content_root(...): ...
	def element_to_blocks(...): ...
	def extract_publish_date_text(...): ...
```

2. Re-run steps 2–6. No changes required in later stages.

## Troubleshooting

- **`FEATURES_DIR not found`**: ensure you passed the correct `<HASH>` folder or copied it under `app/features/`.
- **Slow first query**: cold-start while loading the sentence-transformers model; subsequent queries are fast.
- **BM25 missing**: install `rank-bm25` or rely on TF‑IDF fallback (works fine for accuracy @K=3).

## License

MIT
