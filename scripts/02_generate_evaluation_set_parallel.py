#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
02_generate_evaluation_set_parallel.py

Build evaluation queries for a blogpost retrieval task, with optional parallelism.

What this script does
---------------------
1) Loads blogposts from JSON files in a *relative* folder (default: ./data/blogposts/<auto>).
2) Extracts title + concatenated paragraph text from each post.
3) Uses the OpenAI API to generate three queries (short/medium/long) per post.
4) Tracks API cost using a simple model-alias table.
5) Resolves each post back to a stable on-disk filename by normalized key.
6) Writes incrementally to ./artifacts/evaluation_data_custom_<label>.jsonl,
   and also writes a per-run snapshot JSON + CSV (newly added rows only).

Key options
-----------
--concurrency N     Number of worker threads (default 1 = sequential)
--flush-every K     Append/flush results each time K posts complete (default 1)
--log-level LEVEL   Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

Design goals
------------
- Matches logging style of 01_generate_blogpost_dataset.py
- Parallel OpenAI calls via ThreadPoolExecutor (safe & simple)
- Single-writer to JSONL file (main thread only)
- No secret leakage; masked preview is logged only at DEBUG level

Dependencies
------------
    pip install openai pydantic pandas pyyaml

Running
-------
    python scripts/02_generate_evaluation_set_parallel.py --concurrency 6 --log-level INFO
"""

from __future__ import annotations

# ----- Standard library -----
import argparse
import concurrent.futures as futures
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Set

# ----- Third-party -----
import yaml
import pandas as pd
from pydantic import BaseModel, Field

# ----- OpenAI SDK (python ≥ 1.0) -----
from openai import OpenAI
from openai._exceptions import OpenAIError

# =========================
# Logging Config (match 01_*)
# =========================
logger = logging.getLogger(__name__)

def setup_logging(level: str = "INFO") -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s"
    )

# -----------------------------------------------------------------------------
# Repo root + defaults (adapter-agnostic)
# -----------------------------------------------------------------------------
def _find_repo_root(start: Path, max_up: int = 5) -> Path:
    """
    Walk up from `start` looking for 'data/blogposts' (any subdir), else return CWD.
    """
    cur = start
    for _ in range(max_up):
        candidate = cur / "data" / "blogposts"
        if candidate.is_dir():
            return cur
        cur = cur.parent
    return Path.cwd()

_THIS_FILE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
REPO_ROOT = _find_repo_root(_THIS_FILE_DIR)

def _pick_default_blog_subdir(root: Path) -> Path:
    """
    Choose a sensible default subdir under data/blogposts:
      1) 'pg' if exists and non-empty
      2) 'ur' if exists and non-empty
      3) the first non-empty subdir alphabetically
      4) else, fallback to 'data/blogposts' itself (may be empty)
    """
    base = root / "data" / "blogposts"
    if not base.is_dir():
        return base

    def non_empty(p: Path) -> bool:
        return p.is_dir() and any(p.glob("*.json"))

    pg = base / "pg"
    ur = base / "ur"
    if non_empty(pg):
        return pg
    if non_empty(ur):
        return ur

    subdirs = sorted([p for p in base.iterdir() if p.is_dir()])
    for sd in subdirs:
        if non_empty(sd):
            return sd
    return base

DEFAULT_BLOG_DIR = _pick_default_blog_subdir(REPO_ROOT)
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DEFAULT_SECRETS_PATH = REPO_ROOT / ".secrets.yaml"

# -----------------------------------------------------------------------------
# Model alias + pricing (decoupled)
# -----------------------------------------------------------------------------
DEFAULT_MODEL_ALIAS = "gpt-5-nano"
MODEL_COSTS_USD_PER_MTOK = {
    "gpt-5-nano": {"realmodel": "gpt-5-nano-2025-08-07", "input": 0.05, "output": 0.40},
    "gpt-5-mini": {"realmodel": "gpt-5-mini-2025-08-07", "input": 0.25, "output": 2.00},
    "gpt-5":      {"realmodel": "gpt-5-2025-08-07",       "input": 1.25, "output": 10.00},
}
REALMODEL_TO_ALIAS = {v["realmodel"]: k for k, v in MODEL_COSTS_USD_PER_MTOK.items()}

# -----------------------------------------------------------------------------
# Data Models (Pydantic)
# -----------------------------------------------------------------------------
class QueryTriple(BaseModel):
    query_short: str = Field(..., description="~12–15 words; one sentence or phrase.")
    query_medium: str = Field(..., description="~20–45 words; 1–2 sentences/phrases.")
    query_long: str = Field(..., description="~60–150 words; 3–6 sentences/phrases.")

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def _derive_label(blog_dir: Path, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    return (blog_dir.name or "data")

def load_api_key(
    env_var: str = "OPENAI_API_KEY",
    secrets_path: Path = DEFAULT_SECRETS_PATH,
    secrets_key: str = "OPENAI_API_KEY",
) -> Tuple[str, str]:
    """
    Returns (api_key, source_description)
    """
    key = os.getenv(env_var)
    if key:
        return key.strip(), f"environment variable: {env_var}"
    if secrets_path.is_file():
        with secrets_path.open("r") as f:
            secrets = yaml.safe_load(f) or {}
        key = secrets.get(secrets_key)
        if key:
            return key.strip(), f"secrets file: {secrets_path} (key: {secrets_key})"
    raise RuntimeError(
        f"OpenAI API key not found. Set env var '{env_var}' or put it in {secrets_path} under '{secrets_key}'."
    )

def normalize_key(s: str) -> str:
    s = str(s or "")
    s = os.path.splitext(s)[0]
    s = s.lower()
    return re.sub(r"[^a-z0-9]+", "", s)

def iter_blog_files(blog_dir: Path) -> Iterable[Path]:
    yield from sorted(blog_dir.glob("*.json"))

def read_blog_json(path: Path) -> Optional[dict]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning("Failed to read %s: %s", path, e)
        return None

def extract_text_from_blocks(blocks: List[dict]) -> str:
    """
    Concatenate paragraph text (type == 'P'); tolerant of 'content'/'text' key names.
    """
    paragraphs: List[str] = []
    for b in blocks or []:
        if (b or {}).get("type") == "P":
            text = b.get("content") or b.get("text") or ""
            if text:
                paragraphs.append(text)
    return "\n\n".join(paragraphs)

def load_blogposts_to_df(blog_dir: Path) -> pd.DataFrame:
    records: List[dict] = []
    for path in iter_blog_files(blog_dir):
        data = read_blog_json(path)
        if not data:
            continue
        title = (data.get("title") or "").strip()
        text = extract_text_from_blocks(data.get("blocks", []))
        records.append({
            "title": title,
            "text": text,
            "source_path": path.name,
            "norm_filename": normalize_key(path.name),
            "norm_title": normalize_key(title),
        })
    df = pd.DataFrame.from_records(records, columns=["title", "text", "source_path", "norm_filename", "norm_title"])
    if df.empty:
        logger.warning("No blogposts found in %s", blog_dir)
    return df

def resolve_filename_maps(df: pd.DataFrame) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    from collections import defaultdict
    by_filename, by_title = defaultdict(list), defaultdict(list)
    for _, row in df.iterrows():
        by_filename[row["norm_filename"]].append(row["source_path"])
        if row["norm_title"]:
            by_title[row["norm_title"]].append(row["source_path"])
    return dict(by_filename), dict(by_title)

def resolve_filename_from_norm(norm_key: str, by_filename: Dict[str, List[str]], by_title: Dict[str, List[str]]) -> Optional[str]:
    if norm_key in by_filename and by_filename[norm_key]:
        return sorted(by_filename[norm_key])[0]
    if norm_key in by_title and by_title[norm_key]:
        return sorted(by_title[norm_key])[0]
    return None

def calc_response_cost_usd(response) -> float:
    model_name = getattr(response, "model", None) or getattr(response, "model_dump", lambda: {})().get("model")
    usage = getattr(response, "usage", None)
    if not model_name or not usage:
        return 0.0
    in_toks = getattr(usage, "input_tokens", None)
    out_toks = getattr(usage, "output_tokens", None)
    if in_toks is None or out_toks is None:
        in_toks = getattr(usage, "prompt_tokens", 0)
        out_toks = getattr(usage, "completion_tokens", 0)
    alias = REALMODEL_TO_ALIAS.get(model_name)
    if not alias:
        return 0.0
    pricing = MODEL_COSTS_USD_PER_MTOK[alias]
    input_cost = (in_toks or 0) * 1e-6 * pricing["input"]
    output_cost = (out_toks or 0) * 1e-6 * pricing["output"]
    return float(input_cost + output_cost)

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def load_existing_query_ids(jsonl_path: Path) -> Set[str]:
    existing: Set[str] = set()
    if not jsonl_path.is_file():
        return existing
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                qid = obj.get("query_id")
                if qid:
                    existing.add(qid)
            except json.JSONDecodeError:
                continue
    return existing

def append_records_jsonl(jsonl_path: Path, records: List[dict]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

# -----------------------------------------------------------------------------
# LLM prompting
# -----------------------------------------------------------------------------
def build_prompt(title: str, text: str) -> str:
    return f"""
You are helping to build synthetic evaluation queries for a content retrieval system. Given a blogpost, generate three distinct queries that would clearly have THIS blogpost as the single most relevant result. Be specific to the post; do NOT use the exact title.

Return JSON ONLY like:
{{
  "query_short":  "one sentence/phrase, ~12-15 words",
  "query_medium": "1-2 sentences/phrases, ~20-45 words",
  "query_long":   "3-6 sentences/phrases, ~60-150 words"
}}

Blogpost title: {title}
Blogpost text:
{text}
""".strip()

def generate_queries_from_post(
    client: OpenAI,
    model_alias: str,
    title: str,
    text: str,
    max_retries: int = 3,
    retry_sleep_seconds: float = 2.0,
) -> Tuple[Optional[QueryTriple], Optional[object]]:
    real_model = MODEL_COSTS_USD_PER_MTOK[model_alias]["realmodel"]
    prompt = build_prompt(title, text)

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.responses.parse(
                model=real_model,
                input=[{"role": "user", "content": prompt}],
                text_format=QueryTriple,
            )
            return response.output_parsed, response
        except OpenAIError as e:
            last_err = e
        except Exception as e:
            last_err = e
        if attempt < max_retries:
            time.sleep(retry_sleep_seconds)

    logger.error("Failed to generate queries for '%s...' after %d attempts: %s", title[:60], max_retries, last_err)
    return None, None

# -----------------------------------------------------------------------------
# Records & Builders
# -----------------------------------------------------------------------------
@dataclass
class EvalRecord:
    query_id: str
    query_type: str  # 'text'
    query_content: str
    relevant_doc_title: str
    matched_filename: Optional[str] = None
    exists: bool = False

def records_to_dataframe(records: List[EvalRecord]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in records])

def write_outputs(
    df_out: pd.DataFrame,
    artifacts_dir: Path,
    json_name: str,
    csv_name: str,
) -> Tuple[Path, Path]:
    ensure_dir(artifacts_dir)
    json_path = artifacts_dir / json_name
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(df_out.to_dict(orient="records"), f, indent=2, ensure_ascii=False)
    csv_path = artifacts_dir / csv_name
    df_out.to_csv(csv_path, index=False)
    return json_path, csv_path

def build_eval_records_sequential(
    df: pd.DataFrame,
    client: OpenAI,
    model_alias: str,
    jsonl_out: Path,
) -> Tuple[List[EvalRecord], float]:
    eval_records: List[EvalRecord] = []
    total_cost = 0.0
    by_filename, by_title = resolve_filename_maps(df)
    existing_qids = load_existing_query_ids(jsonl_out)
    t0 = time.perf_counter()

    for i, row in df.iterrows():
        title = row["title"]
        text = row["text"]

        norm_file = normalize_key(row["source_path"])
        norm_title = normalize_key(title)
        norm_key = norm_file or norm_title or "untitled"

        target_qids = {
            "custom_short":  f"custom_short_{norm_key}",
            "custom_medium": f"custom_medium_{norm_key}",
            "custom_long":   f"custom_long_{norm_key}",
        }

        missing_labels = [lbl for lbl, qid in target_qids.items() if qid not in existing_qids]
        if not missing_labels:
            logger.info("[%d/%d] '%s...' | SKIP (all queries present)", i+1, len(df), title[:50])
            continue

        parsed, raw = generate_queries_from_post(client, model_alias, title, text)
        if raw is not None:
            total_cost += calc_response_cost_usd(raw)

        if not parsed:
            logger.error("[%d/%d] '%s...' | ERROR (no parse) | total≈$%.4f", i+1, len(df), title[:50], total_cost)
            continue

        matched_filename = resolve_filename_from_norm(norm_key, by_filename, by_title)
        exists = matched_filename is not None

        label_to_text = {
            "custom_short":  parsed.query_short,
            "custom_medium": parsed.query_medium,
            "custom_long":   parsed.query_long,
        }

        post_records: List[dict] = []
        for lbl in missing_labels:
            qid = target_qids[lbl]
            post_records.append(
                EvalRecord(
                    query_id=qid,
                    query_type="text",
                    query_content=label_to_text[lbl],
                    relevant_doc_title=title,
                    matched_filename=matched_filename,
                    exists=exists,
                ).__dict__
            )

        if post_records:
            append_records_jsonl(jsonl_out, post_records)
            eval_records.extend(EvalRecord(**r) for r in post_records)
            for r in post_records:
                existing_qids.add(r["query_id"])

        elapsed = time.perf_counter() - t0
        logger.info(
            "[%d/%d] '%s...' | wrote %d new | time: %6.2fs | last_cost≈$%.4f | total≈$%.4f",
            i+1, len(df), title[:50], len(post_records), elapsed,
            calc_response_cost_usd(raw), total_cost
        )

    return eval_records, total_cost

# ---------- Parallel helpers ----------
def _worker_generate_for_row(
    row_idx_title_text_normkey: Tuple[int, str, str, str],
    model_alias: str,
    by_filename: Dict[str, List[str]],
    by_title: Dict[str, List[str]],
    existing_qids_snapshot: Set[str],
    client_kwargs: Dict[str, Optional[str]],
) -> Tuple[int, str, List[dict], float]:
    """
    Worker: builds queries for a single row if any are missing.
    Returns: (row_index, title, post_records_jsonable, last_cost)
    """
    i, title, text, norm_key = row_idx_title_text_normkey
    try:
        client = OpenAI(**client_kwargs)  # client per worker
        target_qids = {
            "custom_short":  f"custom_short_{norm_key}",
            "custom_medium": f"custom_medium_{norm_key}",
            "custom_long":   f"custom_long_{norm_key}",
        }
        missing_labels = [lbl for lbl, qid in target_qids.items() if qid not in existing_qids_snapshot]
        if not missing_labels:
            return i, title, [], 0.0

        parsed, raw = generate_queries_from_post(client, model_alias, title, text)
        last_cost = 0.0
        if raw is not None:
            last_cost = calc_response_cost_usd(raw)
        if not parsed:
            return i, title, [], last_cost

        matched_filename = resolve_filename_from_norm(norm_key, by_filename, by_title)
        exists = matched_filename is not None
        label_to_text = {
            "custom_short":  parsed.query_short,
            "custom_medium": parsed.query_medium,
            "custom_long":   parsed.query_long,
        }
        post_records = []
        for lbl in missing_labels:
            qid = target_qids[lbl]
            post_records.append(
                EvalRecord(
                    query_id=qid,
                    query_type="text",
                    query_content=label_to_text[lbl],
                    relevant_doc_title=title,
                    matched_filename=matched_filename,
                    exists=exists,
                ).__dict__
            )
        return i, title, post_records, last_cost
    except Exception:
        # Swallow in worker; main thread will log generic warning if needed.
        return i, title, [], 0.0

def build_eval_records_parallel(
    df: pd.DataFrame,
    client_kwargs: Dict[str, Optional[str]],
    model_alias: str,
    jsonl_out: Path,
    max_workers: int = 4,
    flush_every: int = 1,
) -> Tuple[List[EvalRecord], float]:
    """
    Parallel variant:
      - Builds a snapshot of work to do.
      - Submits tasks for rows with any missing queries.
      - Appends results incrementally (main thread) to JSONL.
    """
    eval_records: List[EvalRecord] = []
    total_cost = 0.0

    by_filename, by_title = resolve_filename_maps(df)
    existing_qids = load_existing_query_ids(jsonl_out)

    # Prepare only rows that need generation
    tasks: List[Tuple[int, str, str, str]] = []
    for i, row in df.iterrows():
        title = row["title"]
        text = row["text"]
        norm_file = normalize_key(row["source_path"])
        norm_title = normalize_key(title)
        norm_key = norm_file or norm_title or "untitled"

        target_qids = {
            "custom_short":  f"custom_short_{norm_key}",
            "custom_medium": f"custom_medium_{norm_key}",
            "custom_long":   f"custom_long_{norm_key}",
        }
        missing = any(qid not in existing_qids for qid in target_qids.values())
        if missing:
            tasks.append((i, title, text, norm_key))
        else:
            logger.info("[%d/%d] '%s...' | SKIP (all queries present)", i+1, len(df), title[:50])

    if not tasks:
        return [], 0.0

    submitted = 0
    t0 = time.perf_counter()
    logger.info("Starting parallel generation: %d tasks | workers=%d", len(tasks), max_workers)

    with futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        existing_snapshot = set(existing_qids)  # snapshot for workers
        future_to_task = {
            ex.submit(
                _worker_generate_for_row,
                t, model_alias, by_filename, by_title, existing_snapshot, client_kwargs
            ): t for t in tasks
        }

        buffered_records: List[dict] = []
        for fut in futures.as_completed(future_to_task):
            i, title, post_records, last_cost = fut.result()
            submitted += 1
            total_cost += last_cost

            if post_records:
                buffered_records.extend(post_records)
                for r in post_records:
                    existing_qids.add(r["query_id"])
                logger.info(
                    "[%d/%d] '%s...' | wrote %d new | time: %6.2fs | last_cost≈$%.4f | total≈$%.4f",
                    i+1, len(df), title[:50], len(post_records),
                    time.perf_counter() - t0, last_cost, total_cost
                )
            else:
                logger.warning("[%d/%d] '%s...' | no new records (error or already complete)", i+1, len(df), title[:50])

            # Flush policy
            if flush_every > 0 and len(buffered_records) >= flush_every:
                append_records_jsonl(jsonl_out, buffered_records)
                eval_records.extend(EvalRecord(**r) for r in buffered_records)
                buffered_records.clear()

        # Final flush
        if buffered_records:
            append_records_jsonl(jsonl_out, buffered_records)
            eval_records.extend(EvalRecord(**r) for r in buffered_records)

    return eval_records, total_cost

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build evaluation queries for blogposts (parallel-capable).")
    p.add_argument(
        "--blog-dir",
        type=Path,
        default=DEFAULT_BLOG_DIR,
        help="Directory containing blogpost JSON files (default auto-detects a non-empty subdir of data/blogposts).",
    )
    p.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Output directory for generated files (default: ./artifacts at repo root).",
    )
    p.add_argument(
        "--model-alias",
        type=str,
        default=DEFAULT_MODEL_ALIAS,
        choices=list(MODEL_COSTS_USD_PER_MTOK.keys()),
        help="Which model alias to use (pricing table above).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optionally limit the number of blogposts processed (0 = no limit).",
    )
    p.add_argument(
        "--dataset-label",
        type=str,
        default=None,
        help="Suffix for output filenames, e.g. 'PG' or 'ur'. If omitted, derives from --blog-dir name.",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of parallel workers for API calls (1 = sequential).",
    )
    p.add_argument(
        "--flush-every",
        type=int,
        default=1,
        help="Append/flush results after this many completed posts (parallel mode).",
    )
    p.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).",
    )
    return p.parse_args(argv)

def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    logger.info("Starting run with args: %s", vars(args))

    label = _derive_label(args.blog_dir, args.dataset_label)
    api_key, key_source = load_api_key()
    logger.info("Loaded OpenAI API key from %s", key_source)
    if logging.getLogger().isEnabledFor(logging.DEBUG):
        logger.debug("Key preview: %s…%s (masked)", api_key[:4], api_key[-4:])

    client = OpenAI(
        api_key=api_key,
        project=os.getenv("OPENAI_PROJECT", None),
        organization=os.getenv("OPENAI_ORG", None),
    )

    df = load_blogposts_to_df(args.blog_dir)
    if df.empty:
        tried = Path(args.blog_dir).resolve()
        logger.error(
            "No blogposts found.\n  Looked in: %s\n  Expecting JSON files like: <repo>/data/blogposts/<blog>/*.json\n"
            "  If your data lives elsewhere, pass --blog-dir explicitly.",
            tried,
        )
        return 2

    if args.limit and args.limit > 0:
        df = df.head(args.limit)

    artifacts_dir = args.artifacts_dir
    ensure_dir(artifacts_dir)
    jsonl_path = artifacts_dir / f"evaluation_data_custom_{label}.jsonl"

    # Build (sequential or parallel)
    if args.concurrency and args.concurrency > 1:
        client_kwargs = dict(
            api_key=api_key,
            project=os.getenv("OPENAI_PROJECT", None),
            organization=os.getenv("OPENAI_ORG", None),
        )
        eval_records, total_cost = build_eval_records_parallel(
            df=df,
            client_kwargs=client_kwargs,
            model_alias=args.model_alias,
            jsonl_out=jsonl_path,
            max_workers=max(1, int(args.concurrency)),
            flush_every=max(1, int(args.flush_every)),
        )
    else:
        eval_records, total_cost = build_eval_records_sequential(
            df=df,
            client=client,
            model_alias=args.model_alias,
            jsonl_out=jsonl_path
        )

    # Per-run snapshot (only new rows from this run)
    if eval_records:
        df_out = records_to_dataframe(eval_records)
        json_path, csv_path = write_outputs(
            df_out,
            artifacts_dir,
            json_name=f"evaluation_data_custom_{label}.json",
            csv_name=f"evaluation_data_custom_{label}.csv",
        )
        logger.info("Snapshot written | JSON: %s | CSV: %s", json_path, csv_path)

    logger.info("Estimated API cost (this run): $%.4f", total_cost)
    logger.info("Done.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
