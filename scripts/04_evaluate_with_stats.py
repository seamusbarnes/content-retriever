"""
Evaluate the text-only blog post retrieval API (FastAPI).

Reports:
- Throughput (iterations/second)
- Latency mean ± 1 SD
- Pass rate, Hit@K, MRR@K
- Compact one-liner summary

Assumes the serving app exposes:
  GET  /health      -> {"status": "OK"}
  POST /predict     -> {"predictions": [{"ranked_documents": [<slug-or-title>, ...]}]}

Dataset format (artifacts/evaluation_data_custom.json):
  [
    {
      "query_id": "...",
      "query_type": "text",
      "query_content": "...",
      "relevant_doc_title": "Taste for Makers",
      "matched_filename": "2002_Taste_for_Makers_8b117786.json",
      "exists": true
    },
    ...
  ]
"""

import base64
import json
import argparse
import os
import time
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import requests
from requests.adapters import HTTPAdapter, Retry

# ----------------- Config -----------------
APP_URL = os.environ.get("APP_URL", "http://localhost:8080/predict")
HEALTH_URL = APP_URL.replace("/predict", "/health")

# New default path for your setup
EVAL_DEFAULT = "artifacts/evaluation_data_custom_pg.json"

DEFAULT_K = 3
TIMEOUT_S = 20
RETRY_TOTAL = 3
RETRY_BACKOFF = 0.5
THROTTLE_SLEEP = 0.0  # set >0 to be gentler on server
LOG_LEVEL = logging.INFO

# ----------------- Logging -----------------
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("evaluator")


# ----------------- HTTP session with retries -----------------
def make_session() -> requests.Session:
    s = requests.Session()
    retries = Retry(
        total=RETRY_TOTAL,
        backoff_factor=RETRY_BACKOFF,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


# ----------------- IO helpers -----------------
def load_eval_data(path: str) -> List[Dict[str, Any]]:
    p = path
    if not os.path.isfile(p) and p.endswith(".json"):
        alt = p[:-5] + ".jsonl"
        if os.path.isfile(alt):
            p = alt

    # JSONL?
    if p.endswith(".jsonl"):
        rows: List[Dict[str, Any]] = []
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                rows.append(json.loads(ln))
        return rows

    # JSON array
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("evaluation file must be a list of test cases or a JSONL file")
    return data


def valid_case(tc: Dict[str, Any]) -> bool:
    # Only require the fields we actually use now
    req = ("query_id", "query_type", "query_content")
    return all(k in tc and tc[k] for k in req)


# ----------------- Metrics -----------------
@dataclass
class SplitMetrics:
    durations: List[float] = field(default_factory=list)          # seconds
    reciprocal_ranks: List[float] = field(default_factory=list)   # includes 0
    hits_k: int = 0
    successes: int = 0
    total: int = 0

    def record(self, duration_s: float, rr: float, hit_k: bool, passed: bool) -> None:
        self.durations.append(duration_s)
        self.reciprocal_ranks.append(rr)
        self.total += 1
        if hit_k:
            self.hits_k += 1
        if passed:
            self.successes += 1

    def stats(self) -> Dict[str, Any]:
        n = len(self.durations)
        total_wall = float(np.sum(self.durations)) if n else 0.0
        mean = float(np.mean(self.durations)) if n else 0.0
        std = float(np.std(self.durations, ddof=1)) if n > 1 else 0.0
        it_s = (n / total_wall) if total_wall > 0 else 0.0
        mrr = float(np.mean(self.reciprocal_ranks)) if self.reciprocal_ranks else 0.0
        pass_rate = (self.successes / self.total) if self.total else 0.0
        hit_at_k = (self.hits_k / self.total) if self.total else 0.0
        return {
            "count": n,
            "total_wall_s": total_wall,
            "iters_per_sec": it_s,
            "latency_mean_s": mean,
            "latency_std_s": std,
            "mrr_at_k": mrr,
            "hit_at_k": hit_at_k,
            "pass_rate": pass_rate,
        }


# ----------------- Core eval helpers -----------------
def check_health(session: requests.Session) -> bool:
    try:
        r = session.get(HEALTH_URL, timeout=TIMEOUT_S)
        r.raise_for_status()
        j = r.json()
        ok = (j.get("status") == "OK")
        if ok:
            log.info("health check OK")
        else:
            log.warning("health check responded but status != OK: %s", j)
        return ok
    except Exception as e:
        log.error("health check failed: %s", e)
        return False


def build_payload(tc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    # Text-only payload for your new API
    if tc.get("query_type") != "text":
        return None
    content: str = tc["query_content"]
    return {"instances": [{"text_input": content}]}


def _strip_json_suffix(s: str) -> str:
    return s[:-5] if s.endswith(".json") else s


def _normalize_slug(s: str) -> str:
    # the server returns post_ids (slugs) like: 2002_Taste_for_Makers_8b117786
    return _strip_json_suffix(s).strip()


def _is_hit(
    ranked: List[str],
    target_slug: Optional[str],
    target_title: Optional[str],
    k: int,
) -> Tuple[bool, float]:
    """
    Accept a hit if either:
      - the target slug is in top-k (RETURN_MODE=slug), or
      - the target title is in top-k (RETURN_MODE=title)
    Returns (hit@k, reciprocal_rank)
    """
    topk = ranked[:k]
    # Try slug first
    if target_slug:
        if target_slug in topk:
            rank = ranked.index(target_slug) + 1
            return True, 1.0 / rank
    # Try title fallback
    if target_title:
        if target_title in topk:
            rank = ranked.index(target_title) + 1
            return True, 1.0 / rank
    return False, 0.0


def eval_one(session: requests.Session, tc: Dict[str, Any], k: int) -> Tuple[float, float, bool, bool]:
    """
    Returns: (duration_s, reciprocal_rank, hit_at_k, passed)
    """
    payload = build_payload(tc)
    if payload is None:
        return 0.0, 0.0, False, False

    # Prefer matched_filename (maps to your post_id/slug); fallback to title
    matched_filename = tc.get("matched_filename", "")
    target_slug = _normalize_slug(matched_filename) if matched_filename else None
    target_title = tc.get("relevant_doc_title") or None

    qid = tc["query_id"]

    start = time.perf_counter()
    try:
        resp = session.post(APP_URL, json=payload, timeout=TIMEOUT_S)
        resp.raise_for_status()
        j = resp.json()
    except requests.exceptions.RequestException as e:
        dur = time.perf_counter() - start
        log.error("test %s: request error: %s", qid, e)
        return dur, 0.0, False, False
    except json.JSONDecodeError:
        dur = time.perf_counter() - start
        log.error("test %s: invalid JSON response", qid)
        return dur, 0.0, False, False
    except Exception as e:
        dur = time.perf_counter() - start
        log.error("test %s: unexpected error: %s", qid, e)
        return dur, 0.0, False, False

    dur = time.perf_counter() - start

    preds = j.get("predictions", [])
    if not (preds and isinstance(preds, list) and isinstance(preds[0], dict)):
        log.error("test %s: invalid prediction schema: %s", qid, j)
        return dur, 0.0, False, False

    ranked: List[str] = preds[0].get("ranked_documents", []) or []
    hit_k, rr = _is_hit(ranked, target_slug, target_title, k)

    if hit_k:
        rank = ranked.index(target_slug if (target_slug in ranked) else target_title) + 1
        log.info("test %s: PASS (rank=%d, %.3fs)", qid, rank, dur)
        passed = True
    else:
        log.info(
            "test %s: FAIL (expected_slug='%s', expected_title='%s', top%d=%s, %.3fs)",
            qid, target_slug, target_title, k, ranked[:k], dur
        )
        passed = False

    if THROTTLE_SLEEP > 0:
        time.sleep(THROTTLE_SLEEP)
    return dur, rr, hit_k, passed


def print_block(title: str, s: Dict[str, Any], k: int) -> None:
    pct = lambda x: f"{x*100:5.1f}%"
    log.info("")
    log.info("=== %s ===", title)
    log.info("Count             : %d", s["count"])
    log.info("Throughput        : %.3f it/s", s["iters_per_sec"])
    log.info("Latency (mean±SD) : %.4f ± %.4f s", s["latency_mean_s"], s["latency_std_s"])
    log.info("Hit@%d            : %s", k, pct(s["hit_at_k"]))
    log.info("Pass rate         : %s", pct(s["pass_rate"]))
    log.info("MRR@%d            : %.4f", k, s["mrr_at_k"])


# ----------------- Main -----------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate text-only retrieval with richer stats")
    ap.add_argument(
        "--eval-path",
        default=EVAL_DEFAULT,
        help="Path to evaluation JSON (default: %(default)s)",
    )
    ap.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help="K for Hit@K and MRR@K (default: %(default)s)",
    )
    args = ap.parse_args()

    k = max(1, args.k)

    log.info("using evaluation dataset: %s", args.eval_path)

    try:
        raw = load_eval_data(args.eval_path)
    except Exception as e:
        log.error("failed to load evaluation data: %s", e)
        return

    # Filter/clean
    cases: List[Dict[str, Any]] = []
    for tc in raw:
        if not valid_case(tc):
            log.warning("skip incomplete test case: %s", tc)
            continue
        if tc.get("query_type") != "text":
            # text-only server: skip images if present
            continue
        cases.append(tc)

    if not cases:
        log.warning("no valid test cases")
        return

    log.info("starting: total=%d (text only) | K=%d | APP_URL=%s", len(cases), k, APP_URL)

    session = make_session()

    if not check_health(session):
        log.error("service unhealthy or unreachable at %s", HEALTH_URL)
        return

    metrics = SplitMetrics()
    wall_start = time.perf_counter()
    for tc in cases:
        dur, rr, hit_k, passed = eval_one(session, tc, k)
        metrics.record(dur, rr, hit_k, passed)
    wall_total = time.perf_counter() - wall_start

    # Summary
    stats = metrics.stats()
    log.info("")
    log.info("======== Evaluation Results (TEXT) ========")
    log.info("Wall time (all tests): %.3f s", wall_total)
    print_block("TEXT", stats, k)

    # One-liner
    log.info("")
    log.info(
        "ONE-LINER: it/s=%.3f | lat=%.4f±%.4f s | hit@%d=%.1f%% | pass=%.1f%% | MRR@%d=%.4f",
        stats["iters_per_sec"],
        stats["latency_mean_s"], stats["latency_std_s"],
        k, stats["hit_at_k"] * 100.0,
        stats["pass_rate"] * 100.0,
        k, stats["mrr_at_k"],
    )


if __name__ == "__main__":
    main()
