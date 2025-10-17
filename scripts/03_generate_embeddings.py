#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate retrieval features (dense + TF-IDF + optional BM25) and per-post metadata.

Artifacts written to: artifacts/features/<HASH>/
  - text_chunks_index.npz
  - tfidf_chunks_csr.npz
  - tfidf_vectorizer.pkl
  - bm25.pkl               (optional)
  - meta.json
  - posts_meta.json        <-- {post_id: {title, url, snippet}}
  - chunk_texts.txt        <-- (optional via --save-texts)

Design goals
------------
- Logging-only (no prints), matching the style used in 01_*.
- Idempotent artifact directories via config hashing (default matches your current behavior).
- Robust path resolution: runs from repo root OR other working dirs.
- Self-contained chunking (does NOT rely on 01_* chunks).

Dependencies
------------
    pip install pandas numpy scikit-learn scipy joblib
    # optional
    pip install rank-bm25 sentence-transformers openai

Running
-------
    # defaults (fast; same behavior as your current script)
    python scripts/03_generate_retrieval_features.py --log-level INFO

    # examples (options do not change defaults unless specified)
    python scripts/03_generate_retrieval_features.py --min-df 2 --max-df 0.95
    python scripts/03_generate_retrieval_features.py --embedder openai --openai-model text-embedding-3-large
"""

from __future__ import annotations

# ----- stdlib -----
import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# ----- third-party -----
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

# optional
try:
    from rank_bm25 import BM25Okapi  # type: ignore
except Exception:
    BM25Okapi = None

# =========================
# Logging (match 01_*)
# =========================
logger = logging.getLogger(__name__)

def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )

def print_system_settings() -> None:
    logger.info("=== System Info ===")
    logger.info("cwd: %s", os.getcwd())
    logger.info("python: %s", sys.version.replace("\n", " "))
    logger.info("===================")

# =========================
# Repo-root discovery (robust paths)
# =========================
def _find_repo_root(start: Path, max_up: int = 6) -> Path:
    """
    Walk upward looking for a 'data/blogposts' folder (any subdir).
    Fallback to cwd if not found.
    """
    cur = start
    for _ in range(max_up):
        if (cur / "data" / "blogposts").exists():
            return cur
        cur = cur.parent
    return Path.cwd()

_THIS_FILE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DEFAULT_REPO_ROOT = _find_repo_root(Path.cwd())  # prefer where the user runs from

# =========================
# Text helpers
# =========================
def _normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def _sha1_dict(d: dict) -> str:
    payload = json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:10]

def iter_post_json_paths(posts_dir: Path) -> Iterable[Path]:
    yield from sorted(posts_dir.glob("*.json"))

def read_post_json(path: Path) -> Optional[dict]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning("Failed to read %s: %s", path, e)
        return None

def blocks_to_text(blocks: List[dict]) -> str:
    parts: List[str] = []
    for b in blocks or []:
        content = (b or {}).get("content")
        if isinstance(content, str) and content.strip():
            parts.append(_normalize_ws(content))
    return "\n\n".join(parts)

def simple_sentence_split(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if p.strip()]

def chunk_text(text: str, max_tokens=800, overlap_tokens=120, token_len_fn=None) -> List[str]:
    def est_tokens(s: str) -> int:
        if token_len_fn is None:
            # ~4 chars per token heuristic (keeps behavior same as your current script)
            return max(1, int(math.ceil(len(s) / 4.0)))
        return max(1, int(token_len_fn(s)))

    text = (text or "").strip()
    if not text:
        return []

    sents = simple_sentence_split(text)
    chunks, buf = [], []
    buf_tokens = 0

    for sent in sents:
        t = est_tokens(sent)

        if t > max_tokens:  # very long sentence -> split by words
            if buf:
                chunks.append(" ".join(buf).strip())
                buf, buf_tokens = [], 0
            words = sent.split()
            tok_per_word = max(1, int(math.ceil(t / max(1, len(words)))))
            step_words = max(1, int(max_tokens / tok_per_word))
            for i in range(0, len(words), step_words):
                piece = " ".join(words[i:i + step_words]).strip()
                if piece:
                    chunks.append(piece)
            continue

        if buf and (buf_tokens + t > max_tokens):
            chunks.append(" ".join(buf).strip())
            # overlap
            if overlap_tokens > 0:
                tail, tail_tok = [], 0
                for s in reversed(buf):
                    ts = est_tokens(s)
                    if tail_tok + ts > overlap_tokens:
                        break
                    tail.append(s); tail_tok += ts
                buf = list(reversed(tail))
                buf_tokens = sum(est_tokens(x) for x in buf)
            else:
                buf, buf_tokens = [], 0

        buf.append(sent); buf_tokens += t

    if buf:
        chunks.append(" ".join(buf).strip())
    return [c for c in chunks if c.strip()]

def make_lead_from_text(full_text: str, max_words: int) -> str:
    if not full_text:
        return ""
    words = " ".join([ln for ln in full_text.splitlines() if ln.strip()]).split()
    return " ".join(words[:max_words]).strip()

# =========================
# Embeddings
# =========================
def _lazy_sbert(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)

def _lazy_openai():
    from openai import OpenAI
    return OpenAI()

def embed_chunks_sbert(model_name: str, texts: List[str]) -> np.ndarray:
    model = _lazy_sbert(model_name)
    passages = [f"passage: {t}" for t in texts]
    vecs = model.encode(
        passages,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False)
    
    return vecs.astype("float32")

def embed_chunks_openai(
    model_name: str,
    texts: List[str],
    batch_size: int = 128,
    max_retries: int = 3,
    initial_backoff: float = 1.0,
) -> np.ndarray:
    """
    Batches through OpenAI embeddings with light retries on transient errors.
    Defaults keep behavior effectively the same; retries only occur on failures.
    """
    client = _lazy_openai()
    out: List[np.ndarray] = []
    n = len(texts)
    for i in range(0, n, batch_size):
        batch = texts[i:i + batch_size]
        attempt = 1
        backoff = initial_backoff
        while True:
            try:
                resp = client.embeddings.create(model=model_name, input=batch)
                arr = np.vstack([np.array(r.embedding, dtype=np.float32) for r in resp.data])
                arr /= (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
                out.append(arr)
                if (i // batch_size) % 10 == 0:
                    logger.info("Embedded %d/%d chunks...", min(i + batch_size, n), n)
                break
            except Exception as e:
                if attempt >= max_retries:
                    logger.error("OpenAI embedding failed on batch %d (giving up): %s", i // batch_size, e)
                    raise
                logger.warning("OpenAI embedding transient error (batch %d, attempt %d/%d): %s",
                               i // batch_size, attempt, max_retries, e)
                time.sleep(backoff)
                attempt += 1
                backoff *= 2.0
    return np.vstack(out).astype("float32")

# =========================
# Lexical features
# =========================
def build_tfidf(texts: List[str], ngram_min: int, ngram_max: int, min_df: float | int = 1, max_df: float = 1.0):
    if isinstance(min_df, float) and float(min_df).is_integer():
        min_df = int(min_df)
    vec = TfidfVectorizer(ngram_range=(ngram_min, ngram_max), min_df=min_df, max_df=max_df)
    X = vec.fit_transform(texts)
    return vec, X

def build_bm25(texts: List[str]):
    if BM25Okapi is None:
        return None
    return BM25Okapi([t.lower().split() for t in texts])

# =========================
# Config
# =========================
@dataclasses.dataclass
class BuildConfig:
    blog: str = "pg"                      # pg | ur
    posts_root: str = "data/blogposts"
    chunk_max_tokens: int = 800
    chunk_overlap_tokens: int = 120
    lead_words: int = 80
    embedder: str = "sbert"               # sbert | openai
    sbert_model: str = "BAAI/bge-small-en-v1.5"
    openai_model: str = "text-embedding-3-large"
    ngram_min: int = 1
    ngram_max: int = 2
    min_df: float | int = 1               # defaults preserve current behavior
    max_df: float = 1.0                   # defaults preserve current behavior
    use_bm25: bool = True
    artifacts_root: str = "artifacts/features"
    save_chunk_texts: bool = False
    stable_hash: bool = False             # optional: exclude local paths from hash (default False)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)

def _hash_for_output_dir(cfg: BuildConfig) -> str:
    """
    Compute the artifact directory hash.
    - By default, identical to your current approach (includes all fields).
    - If stable_hash=True, exclude paths so IDs are consistent across machines.
    """
    if not cfg.stable_hash:
        return _sha1_dict(cfg.as_dict())
    d = cfg.as_dict().copy()
    # Exclude local path fields for a machine-independent ID
    for k in ("posts_root", "artifacts_root"):
        d.pop(k, None)
    return _sha1_dict(d)

# =========================
# Pipeline
# =========================
def resolve_base_paths(repo_root: Path, posts_root: str, artifacts_root: str) -> Tuple[Path, Path]:
    """
    Robust resolution:
      - If a given path is absolute, use it.
      - If relative, resolve it against a discovered repo_root that has data/blogposts.
      - Works from repo root OR other working dirs.
    """
    pr = Path(posts_root)
    ar = Path(artifacts_root)
    if not pr.is_absolute():
        pr = (repo_root / pr).resolve()
    if not ar.is_absolute():
        ar = (repo_root / ar).resolve()
    return pr, ar

def make_output_dir(cfg: BuildConfig, artifacts_root: Path) -> Path:
    out = artifacts_root / _hash_for_output_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    return out

def load_posts_dataframe(posts_dir: Path) -> pd.DataFrame:
    rows: List[dict] = []
    for fp in iter_post_json_paths(posts_dir):
        data = read_post_json(fp)
        if not data:
            continue
        rows.append({
            "post_id": fp.stem,
            "title": _normalize_ws((data.get("title") or "").strip()),
            "url": (data.get("url") or "").strip(),
            "blocks": data.get("blocks", []) or [],
            "text": blocks_to_text(data.get("blocks", []) or []),
        })
    df = pd.DataFrame(rows, columns=["post_id", "title", "url", "blocks", "text"])
    if df.empty:
        logger.warning("No posts found in %s", posts_dir)
    return df

def chunk_post(title: str, body_text: str, cfg: BuildConfig):
    chunks, is_title, is_lead = [], [], []
    if title:
        chunks.append(title); is_title.append(1); is_lead.append(0)
    lead = make_lead_from_text(body_text, cfg.lead_words)
    if lead:
        chunks.append(lead); is_title.append(0); is_lead.append(1)
    body_chunks = chunk_text(body_text, cfg.chunk_max_tokens, cfg.chunk_overlap_tokens, None)
    chunks.extend(body_chunks)
    is_title.extend([0]*len(body_chunks))
    is_lead.extend([0]*len(body_chunks))
    return chunks, is_title, is_lead

def run(cfg: BuildConfig) -> Path:
    # Resolve repo root and base paths
    repo_root = _find_repo_root(Path.cwd())
    posts_root_path, artifacts_root_path = resolve_base_paths(repo_root, cfg.posts_root, cfg.artifacts_root)
    posts_dir = posts_root_path / cfg.blog
    out_dir   = make_output_dir(cfg, artifacts_root_path)

    logger.info("Repo root        : %s", repo_root)
    logger.info("Input posts dir  : %s", posts_dir)
    logger.info("Output features  : %s", out_dir)

    df = load_posts_dataframe(posts_dir)
    if df.empty:
        raise SystemExit(2)

    # build chunks
    all_chunk_texts: List[str] = []
    all_chunk_post_ids: List[str] = []
    is_title_flags: List[int] = []
    is_lead_flags: List[int] = []
    post_ids: List[str] = []
    post_titles: List[str] = []

    t0 = time.perf_counter()
    for _, row in df.iterrows():
        pid, title, text = row["post_id"], row["title"], row["text"]
        chunks, f_title, f_lead = chunk_post(title, text, cfg)
        if not chunks:
            continue
        all_chunk_texts.extend(chunks)
        all_chunk_post_ids.extend([pid]*len(chunks))
        is_title_flags.extend(f_title)
        is_lead_flags.extend(f_lead)
        post_ids.append(pid)
        post_titles.append(title or pid)
    logger.info("Posts=%d | Chunks=%d | build_time=%.2fs",
                len(post_ids), len(all_chunk_texts), time.perf_counter()-t0)

    # dense embeddings
    if cfg.embedder == "openai":
        emb = embed_chunks_openai(cfg.openai_model, all_chunk_texts)
    else:
        emb = embed_chunks_sbert(cfg.sbert_model, all_chunk_texts)

    # save dense + meta arrays
    np.savez(
        out_dir / "text_chunks_index.npz",
        chunk_emb=emb.astype("float32"),
        chunk_post_ids=np.array(all_chunk_post_ids, dtype=object),
        is_title=np.array(is_title_flags, dtype=np.int8),
        is_lead=np.array(is_lead_flags, dtype=np.int8),
        post_ids=np.array(post_ids, dtype=object),
        post_titles=np.array(post_titles, dtype=object),
    )
    logger.info("Wrote dense index → %s", out_dir / "text_chunks_index.npz")

    # TF-IDF
    vec, X = build_tfidf(
        all_chunk_texts,
        cfg.ngram_min, cfg.ngram_max,
        cfg.min_df, cfg.max_df
    )
    sparse.save_npz(out_dir / "tfidf_chunks_csr.npz", X)
    joblib.dump(vec, out_dir / "tfidf_vectorizer.pkl")
    logger.info("Wrote TF-IDF     → %s", out_dir / "tfidf_chunks_csr.npz")
    logger.info("Saved vectorizer → %s", out_dir / "tfidf_vectorizer.pkl")
    logger.info("TF-IDF matrix shape: %s", tuple(X.shape))

    # BM25 (optional)
    if cfg.use_bm25:
        bm25 = build_bm25(all_chunk_texts)
        if bm25 is not None:
            joblib.dump(bm25, out_dir / "bm25.pkl")
            logger.info("Wrote BM25       → %s", out_dir / "bm25.pkl")
        else:
            logger.warning("BM25Okapi not installed; skipping BM25.")

    # meta.json
    meta = {
        "config": dataclasses.asdict(cfg),
        "counts": {"posts": int(len(post_ids)), "chunks": int(len(all_chunk_texts)), "dim": int(emb.shape[1])},
        "paths": {
            "repo_root": str(repo_root),
            "posts_dir": str(posts_dir),
            "artifacts_dir": str(out_dir),
        }
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote meta        → %s", out_dir / "meta.json")

    # posts_meta.json (title/url/snippet for UI + RAG)
    posts_meta: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        pid, title, url, text = row["post_id"], row["title"], row["url"], row["text"]
        snippet = " ".join((text or "").split()[:80])
        posts_meta[pid] = {"title": title or pid, "url": url or "", "snippet": snippet}
    (out_dir / "posts_meta.json").write_text(json.dumps(posts_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote posts_meta  → %s", out_dir / "posts_meta.json")

    # optional: save chunk texts for debugging/inspection
    if cfg.save_chunk_texts:
        (out_dir / "chunk_texts.txt").write_text("\n\n-----\n\n".join(all_chunk_texts), encoding="utf-8")
        logger.info("Saved chunk_texts → %s", out_dir / "chunk_texts.txt")

    return out_dir

# =========================
# CLI
# =========================

def _parse_min_df(val: str):
    """
    Accepts either an int count (>=1) or a float fraction in [0.0, 1.0].
    '2' -> 2 (int); '0.02' -> 0.02 (float); '2.0' -> 2 (int).
    """
    try:
        # if contains '.' or scientific notation, try float first
        if any(ch in val for ch in ('.', 'e', 'E')):
            f = float(val)
            if f.is_integer():
                i = int(f)
                if i < 1:
                    raise ValueError("min_df int must be >= 1")
                return i
            if not (0.0 <= f <= 1.0):
                raise ValueError("min_df float must be in [0.0, 1.0]")
            return f
        # plain integer
        i = int(val)
        if i < 1:
            raise ValueError("min_df int must be >= 1")
        return i
    except Exception as e:
        raise argparse.ArgumentTypeError(f"invalid --min-df '{val}': {e}")

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate embeddings + lexical features and posts_meta.json")

    # core options (unchanged defaults)
    p.add_argument("--blog", choices=["pg", "ur"], default="pg")
    p.add_argument("--posts-root", default="data/blogposts",
                   help="Base folder for blog JSON (absolute or relative to repo root).")
    p.add_argument("--artifacts-root", default="artifacts/features",
                   help="Output folder for artifacts (absolute or relative to repo root).")
    p.add_argument("--chunk-max-tokens", type=int, default=800)
    p.add_argument("--chunk-overlap-tokens", type=int, default=120)
    p.add_argument("--lead-words", type=int, default=80)
    p.add_argument("--embedder", choices=["sbert", "openai"], default="sbert")
    p.add_argument("--sbert-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--openai-model", default="text-embedding-3-large")
    p.add_argument("--ngram-min", type=int, default=1)
    p.add_argument("--ngram-max", type=int, default=2)
    p.add_argument("--no-bm25", action="store_true")
    p.add_argument("--save-texts", action="store_true")

    p.add_argument("--min-df", default="1", type=_parse_min_df,
               help="TF-IDF min_df (int>=1 or float in [0,1]). Examples: 2  |  0.02")
    p.add_argument("--max-df", default=1.0, type=float,
                   help="TF-IDF max_df (fraction). Default=1.0 (no filtering).")
    p.add_argument("--stable-hash", action="store_true",
                   help="If set, artifact IDs ignore local paths (consistent across machines).")
    p.add_argument("--log-level", default="INFO",
                   help="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).")

    return p.parse_args()

def main() -> None:
    a = parse_args()
    setup_logging(a.log_level)
    logger.info("Starting with args: %s", vars(a))
    print_system_settings()

    cfg = BuildConfig(
        blog=a.blog,
        posts_root=a.posts_root,
        artifacts_root=a.artifacts_root,
        chunk_max_tokens=a.chunk_max_tokens,
        chunk_overlap_tokens=a.chunk_overlap_tokens,
        lead_words=a.lead_words,
        embedder=a.embedder,
        sbert_model=a.sbert_model,
        openai_model=a.openai_model,
        ngram_min=a.ngram_min,
        ngram_max=a.ngram_max,
        min_df=a.min_df,
        max_df=a.max_df,
        use_bm25=not a.no_bm25,
        save_chunk_texts=a.save_texts,
        stable_hash=a.stable_hash,
    )
    out_dir = run(cfg)
    logger.info("DONE. Artifacts written to: %s", out_dir)

if __name__ == "__main__":
    main()
