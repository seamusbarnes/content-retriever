"""Text-only blogpost retrieval API (FastAPI)

This server drops ALL image/CLIP logic and serves text retrieval only.
It expects artifacts produced by build_text_indexes.py, i.e. a directory with:
  - text_chunks_index.npz
  - tfidf_chunks_csr.npz
  - tfidf_vectorizer.pkl
  - (optional) bm25.pkl
  - meta.json (optional)

Configuration (env vars):
  FEATURES_DIR   : absolute/relative path to feature folder. If absent, we look at
                   <this file>/features. This lets you keep artifacts outside app/.
  TEXT_MODEL     : Sentence-Transformers model name (default: all-MiniLM-L6-v2)
  RETURN_MODE    : "slug" (post_id) or "title" (human readable). Default: slug
  RRF_K          : Reciprocal rank fusion constant (default: 60)
  K              : number of results to return (default: 3)

Run:
  uvicorn app.main_text_only:app --host 0.0.0.0 --port 8000 --reload

POST /predict
  {
    "instances": [{"text_input": "why startups fail"}, ...]
  }
→ {
    "predictions": [{"ranked_documents": ["post_id_1","post_id_2","post_id_3"]}]
  }
"""
from __future__ import annotations

import os
import json
import logging
from typing import List, Optional, Dict, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from scipy import sparse
import joblib

from sentence_transformers import SentenceTransformer

# --------------------
# Config / constants
# --------------------
ENV_K = os.environ.get("K")
K: int = int(ENV_K) if ENV_K else 3
RRF_K: int = int(os.environ.get("RRF_K", 60))
RETURN_MODE: str = os.environ.get("RETURN_MODE", "slug")  # slug|title

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --------------------
# FastAPI app + routes
# --------------------
app = FastAPI()
HEALTH_ENDPOINT_NAME = os.environ.get("AIP_HEALTH_ROUTE", "/health")
PREDICT_ENDPOINT_NAME = os.environ.get("AIP_PREDICT_ROUTE", "/predict")

# --------------------
# Globals populated at startup
# --------------------
TXT_MODEL: Optional[SentenceTransformer] = None
TXT_CHUNK_EMB: Optional[np.ndarray] = None
TXT_CHUNK_POST_IDS: Optional[List[str]] = None
POST_IDS_ALL: Optional[List[str]] = None
POST_TITLES_ALL: Optional[List[str]] = None
IS_TITLE_MASK: Optional[np.ndarray] = None
IS_LEAD_MASK: Optional[np.ndarray] = None

TFIDF_CSR: Optional[sparse.csr_matrix] = None
TFIDF_VECTORIZER = None
BM25 = None  # optional

POSTS_META: Optional[Dict[str, Dict[str, str]]] = None


def _default_features_dir() -> str:
    here = os.path.dirname(__file__)
    return os.path.join(here, "features")


def _features_dir() -> str:
    # Prefer explicit env var so you don't have to copy artifacts into app/
    return os.environ.get("FEATURES_DIR", _default_features_dir())


# --------------------
# Utility helpers
# --------------------

def _minmax_normalize(d: Dict[str, float]) -> Dict[str, float]:
    if not d:
        return {}
    vals = np.array(list(d.values()), dtype=np.float32)
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax <= vmin + 1e-9:
        return {k: 0.0 for k in d}
    return {k: (v - vmin) / (vmax - vmin + 1e-9) for k, v in d.items()}


def _rrf(scores: Dict[str, float], k: int) -> Dict[str, float]:
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    ranks = {pid: r + 1 for r, (pid, _) in enumerate(ordered)}
    return {pid: 1.0 / (k + r) for pid, r in ranks.items()}


def _best_per_post(scores: np.ndarray, chunk_post_ids: List[str]) -> Dict[str, float]:
    best: Dict[str, float] = {}
    for s, pid in zip(scores.tolist(), chunk_post_ids):
        if not pid:
            continue
        if (pid not in best) or (s > best[pid]):
            best[pid] = s
    return best


# --------------------
# Schemas
# --------------------
class Instance(BaseModel):
    text_input: Optional[str] = None

class PredictionRequest(BaseModel):
    instances: List[Instance]

class PredictionResponseItem(BaseModel):
    ranked_documents: List[str] = Field(default_factory=list)

class PredictionResponse(BaseModel):
    predictions: List[PredictionResponseItem]


# --------------------
# Startup: load models + features
# --------------------
@app.on_event("startup")
def _startup() -> None:
    global TXT_MODEL, TXT_CHUNK_EMB, TXT_CHUNK_POST_IDS
    global POST_IDS_ALL, POST_TITLES_ALL, IS_TITLE_MASK, IS_LEAD_MASK
    global TFIDF_CSR, TFIDF_VECTORIZER, BM25

    fdir = _features_dir()
    if not os.path.isdir(fdir):
        raise RuntimeError(f"FEATURES_DIR not found: {fdir}")

    # Load dense index
    idx_path = os.path.join(fdir, "text_chunks_index.npz")
    npz = np.load(idx_path, allow_pickle=True)
    TXT_CHUNK_EMB = npz["chunk_emb"].astype("float32")
    TXT_CHUNK_POST_IDS = npz["chunk_post_ids"].tolist()
    POST_IDS_ALL = npz["post_ids"].tolist()
    POST_TITLES_ALL = npz["post_titles"].tolist()
    IS_TITLE_MASK = npz["is_title"].astype(bool) if "is_title" in npz.files else np.zeros((TXT_CHUNK_EMB.shape[0],), bool)
    IS_LEAD_MASK = npz["is_lead"].astype(bool) if "is_lead" in npz.files else np.zeros((TXT_CHUNK_EMB.shape[0],), bool)

    # Load lexical indexes
    tfidf_path = os.path.join(fdir, "tfidf_chunks_csr.npz")
    vec_path = os.path.join(fdir, "tfidf_vectorizer.pkl")
    TFIDF_CSR = sparse.load_npz(tfidf_path)
    TFIDF_VECTORIZER = joblib.load(vec_path)

    bm25_path = os.path.join(fdir, "bm25.pkl")
    if os.path.exists(bm25_path):
        BM25 = joblib.load(bm25_path)
        logger.info("BM25 loaded.")
    else:
        logger.info("BM25 not found; will fall back to TF-IDF for lexical scoring.")

    # Load text model (Sentence-Transformers)
    model_name = os.environ.get("TEXT_MODEL", "BAAI/bge-small-en-v1.5")
    logger.info(f"Loading text model: {model_name}")
    TXT_MODEL = SentenceTransformer(model_name)

    # Warm-up
    try:
        _ = TXT_MODEL.encode(["query: warmup"], normalize_embeddings=True, convert_to_numpy=True)
    except Exception:
        pass

    try:
        meta_path = os.path.join(fdir, "posts_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                POSTS_META = json.load(f)
            logger.info("posts_meta.json loaded (%d entries).", len(POSTS_META))
        else:
            POSTS_META = {}
            logger.info("posts_meta.json not found; rich/title modes will be limited.")
    except Exception as e:
        POSTS_META = {}
        logger.warning("failed to load posts_meta.json: %s", e)

    logger.info("Startup complete.")


# --------------------
# Routes
# --------------------
@app.get("/")
def read_root():
    return {"hello": "world"}

@app.get(HEALTH_ENDPOINT_NAME, status_code=200)
def health():
    return {"status": "OK"}


@app.post(PREDICT_ENDPOINT_NAME, response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    mode: Optional[str] = Query(None, description = "Override RETURN_MODE: slug|title|rich")
    ) -> dict:
    if TXT_MODEL is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    predictions: List[PredictionResponseItem] = []

    # Prebind locals
    chunk_emb = TXT_CHUNK_EMB
    chunk_post_ids = TXT_CHUNK_POST_IDS
    title_mask = IS_TITLE_MASK
    lead_mask = IS_LEAD_MASK

    for i, instance in enumerate(request.instances):
        try:
            if not instance.text_input:
                predictions.append(PredictionResponseItem())
                continue

            # --- Dense ---
            q = f"query: {instance.text_input}"
            qv = TXT_MODEL.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0].astype("float32")
            scores_sem = (chunk_emb @ qv)
            if title_mask.any():
                scores_sem[title_mask] += 0.03
            if lead_mask.any():
                scores_sem[lead_mask] += 0.01
            sem_per_post = _best_per_post(scores_sem, chunk_post_ids)

            # --- Lexical --- (BM25 preferred; fallback to TF-IDF cosine)
            lex_per_post: Dict[str, float] = {}
            if BM25 is not None:
                analyzer = TFIDF_VECTORIZER.build_analyzer()  # reuse same analyzer
                tokens = analyzer(instance.text_input)
                scores_chunks = np.array(BM25.get_scores(tokens), dtype=np.float32)
                lex_per_post = _best_per_post(scores_chunks, chunk_post_ids)
            else:
                # TF-IDF cosine: project query, then max over chunks per post
                q_vec = TFIDF_VECTORIZER.transform([instance.text_input])  # (1 × vocab)
                # cosine with L2-normalized rows would be q_vec @ X.T / (||q||*||x||). For
                # simplicity, use raw dot since we only need ranking and vectorizer is fixed.
                scores = (q_vec @ TFIDF_CSR.T).A.ravel().astype(np.float32)
                lex_per_post = _best_per_post(scores, chunk_post_ids)

            # --- RRF fusion ---
            sem_rrf = _rrf(sem_per_post, RRF_K)
            lex_rrf = _rrf(lex_per_post, RRF_K)
            fused_ids = set(sem_rrf) | set(lex_rrf)
            fused = {pid: 0.5 * sem_rrf.get(pid, 0.0) + 0.5 * lex_rrf.get(pid, 0.0) for pid in fused_ids}

            ordered = [pid for pid, _ in sorted(fused.items(), key=lambda x: (-x[1], x[0]))][:K]

            return_mode = (mode or RETURN_MODE).lower()
            if return_mode not in {"slug", "title", "rich"}:
                return_mode = "slug"

            title_map = {pid: t for pid, t in zip(POST_IDS_ALL, POST_TITLES_ALL)} if POST_TITLES_ALL and POST_IDS_ALL else {}

            if return_mode == "slug":
                ranked = ordered  # raw filenames with hashes
                predictions.append(PredictionResponseItem(ranked_documents=ranked))

            elif return_mode == "title":
                ranked = [title_map.get(pid, pid) for pid in ordered]  # human-readable strings
                predictions.append(PredictionResponseItem(ranked_documents=ranked))

            elif return_mode == "title_para":
                meta = POSTS_META or {}
                items = []
                for pid in ordered[:K]:
                    m = meta.get(pid, {})
                    items.append({
                        "title": m.get("title", pid),
                        "first_paragraph": m.get("first_paragraph", ""),
                    })
                predictions.append({"ranked_documents": items})

            else:  # rich
                # Return objects; not using Pydantic schema to avoid breaking slug/title evaluator.
                rich_items = []
                meta = POSTS_META or {}
                for pid in ordered[:K]:
                    m = meta.get(pid, {})
                    rich_items.append({
                        "id": pid,
                        "title": m.get("title") or title_map.get(pid, pid),
                        "url": m.get("url", ""),
                        "snippet": m.get("snippet", ""),  # first ~80 words from your builder
                        "score": float(fused.get(pid, 0.0)),
                    })
                # Bypass the typed response model for this branch:
                predictions.append({"ranked_documents": rich_items})

        except Exception as e:
            logger.exception("Instance %d: prediction error: %s", i, e)
            predictions.append(PredictionResponseItem())

    if len(predictions) != len(request.instances):
        raise HTTPException(status_code=500, detail="Internal server error")

    return {"predictions": predictions}