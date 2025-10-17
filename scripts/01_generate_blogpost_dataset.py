
# 01_generate_dataset_pedagogical.py
"""
Blogpost dataset generator.

## What this script does (pipeline overview)
1) Fetch the blog archive page and parse out all post entries (title, URL, date).
2) For each post:
   - Download the HTML (with polite retries and a small delay),
   - Parse the main content into simple, typed blocks (H1/H2/H3, P, LI, BLOCKQUOTE),
   - Build a JSON record (title, author, date, blocks),
   - Save to **data/blogposts/** with a deterministic filename so reruns are idempotent.
3) Load all per-post JSON files into a **pandas DataFrame** with useful derived columns:
   - full Markdown-ish `text` (from blocks),
   - `text_plain` (no Markdown hints),
   - `word_count`, `read_time_mins`, counts per block type, `publishDate`, `year`, `month`.
4) Run basic analysis and save plots/CSVs to **data/analysis/**.
5) Build an **embedding-ready chunks** dataset (overlapping windows) and save CSV + JSONL.

## Design goals
- **Pedagogical**: long names, descriptive docstrings, and instructive comments.
- **Idempotent**: deterministic filenames for per-post JSON; caching for HTML.
- **Polite scraping**: a custom User-Agent, bounded retries, a small delay.
- **Traceable**: keep original URL (optional to drop via DROP_URL).

## Installing dependencies
    pip install requests beautifulsoup4 pandas matplotlib tiktoken lxml html5lib

## Running
    python 01_generate_dataset.py

Notes:
- The CSS selectors used here are tuned to the UR archive today. If the site changes,
  adjust `find_archive_container`, `parse_archive_list`, and `choose_content_root`.
- We intentionally avoid clever abstractions so the control flow is obvious.
"""

from __future__ import annotations

# ----- Standard library imports -----
import sys, os, re, time, datetime, math, json, csv, hashlib, argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Callable

# ----- Tabular data imports -----
import pandas as pd

# ----- Logging imports -----
import logging

# ----- Plotting imports -----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----- Scraping imports
import requests
from urllib.parse import urljoin
from bs4 import BeautifulSoup, Tag, NavigableString

# ----- Tokenizer imports
import tiktoken

# =========================
# Runtime Config
# =========================
@dataclass
class RunConfig:
    request_timeout: int = 30
    request_delay: float = 1.0
    max_retries: int = 5
    words_per_min: int = 200
    save_archive_csv: bool = True
    save_aggregates: bool = False
    drop_url: bool = False

# =========================
# Logging Config
# =========================
logger = logging.getLogger(__name__)

def setup_logging(level: str = "INFO") -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s"
    )

# =============================================================
# Adapter Interface (Site-specific Logic)
# =============================================================
@dataclass
class ArchiveItem:
    title: str
    url: str
    date: Optional[str] = None

class SiteAdapter:
    """
    Strategy interface for a specific site or CMS.
    Implement: default_archive_url, parse_archive, choose_content_root, element_to_blocks.
    """
    key: str
    default_author: str = "Unknown"

    @property
    def default_archive_url(self) -> str:
        raise NotImplementedError

    def parse_archive(self, archive_html: str) -> List[ArchiveItem]:
        raise NotImplementedError

    def choose_content_root(self, soup: BeautifulSoup) -> Tag:
        raise NotImplementedError

    def element_to_blocks(self, el: Tag) -> List[Dict[str, str]]:
        raise NotImplementedError

# =============================================================
# Paul Graham Adapter
# =============================================================
class PaulGrahamAdapter(SiteAdapter):
    key = "pg"
    default_author = "Paul Graham"
    _HOST = "http://paulgraham.com/"
    _MONTHS = (
        "january","february","march","april","may","june",
        "july","august","september","october","november","december"
    )

    @property
    def default_archive_url(self) -> str:
        return "http://paulgraham.com/articles.html"

    def parse_archive(self, archive_html: str) -> List[ArchiveItem]:
        soup = make_soup(archive_html)
        items: List[ArchiveItem] = []
        for a in soup.select("a[href$='.html']"):
            href = a.get("href")
            if not href:
                continue
            title = a.get_text(strip=True)
            if not title or len(title) < 3:
                continue
            url = urljoin(self._HOST, href)
            items.append(ArchiveItem(title=title, url=url, date=None))
        # de-dup
        seen, deduped = set(), []
        for it in items:
            if it.url in seen:
                continue
            seen.add(it.url)
            deduped.append(it)
        return deduped

    def choose_content_root(self, soup: BeautifulSoup) -> Tag:
        node = soup.find("font")
        return node or (soup.body or soup)

    def element_to_blocks(self, el: Tag) -> List[Dict[str, str]]:
        text = el.get_text("\n")
        paras = [normalize_whitespace(p) for p in text.split("\n\n")]
        return [{"type": "P", "content": p} for p in paras if p]

    def extract_publish_date_text(self, soup: BeautifulSoup) -> Optional[str]:
        root = self.choose_content_root(soup)
        if not root:
            return None
        lines = [ln.strip() for ln in root.get_text("\n").splitlines() if ln.strip()]
        head = lines[:15]
        pat = re.compile(rf"\b({'|'.join(self._MONTHS)})\s+\d{{4}}\b", re.IGNORECASE)
        for ln in head:
            m = pat.search(ln)
            if m:
                return m.group(0)
        return None

# =============================================================
# Unqualified Reservations (UR) Adapter
# =============================================================
class URAdapter(SiteAdapter):
    key = "ur"
    default_author = "Moldbug"
    _HOST = "https://www.unqualified-reservations.org"

    @property
    def default_archive_url(self) -> str:
        return "https://www.unqualified-reservations.org/#archive"

    def _find_archive_container(self, soup: BeautifulSoup) -> Optional[Tag]:
        return soup.select_one("div.archive.section") or soup.select_one("div.archive.selection")

    def parse_archive(self, archive_html: str) -> List[ArchiveItem]:
        soup = make_soup(archive_html)
        container = self._find_archive_container(soup)
        if not container:
            raise RuntimeError("UR: archive container not found; site structure may have changed.")
        items: List[ArchiveItem] = []
        for li in container.select("li.post"):
            a = li.find("a")
            if not a or not a.get("href"):
                continue
            url = urljoin(self._HOST, a["href"].strip())
            title_tag = a.select_one(".title")
            title = title_tag.get_text(strip=True) if title_tag else a.get_text(strip=True)
            date_tag = a.select_one(".date")
            date = date_tag.get_text(strip=True) if date_tag else None
            items.append(ArchiveItem(title=title, url=url, date=date))
        return items

    def choose_content_root(self, soup: BeautifulSoup) -> Tag:
        preferred = [
            "article", "div.post", "div#content", "div.post-content",
            "div.entry-content", "main", "div.content",
        ]
        for sel in preferred:
            node = soup.select_one(sel)
            if node and normalize_whitespace(node.get_text()):
                return node
        # fallback: largest texty container not clearly chrome
        candidates = soup.select("article, main, div")
        best, best_len = None, -1
        for c in candidates:
            text = normalize_whitespace(c.get_text())
            classes = " ".join(c.get("class", []))
            if any(bad in classes for bad in ("nav", "footer", "header", "menu", "sidebar", "archive")):
                continue
            if len(text) > best_len:
                best, best_len = c, len(text)
        return best or (soup.body or soup)

    def element_to_blocks(self, el: Tag) -> List[Dict[str, str]]:
        blocks: List[Dict[str, str]] = []
        name = el.name.lower() if isinstance(el, Tag) and el.name else None
        if not name:
            return blocks
        if name in ("h1", "h2", "h3"):
            txt = normalize_whitespace(el.get_text(" "))
            if txt:
                blocks.append({"type": name.upper(), "content": txt})
            return blocks
        if name == "p":
            txt = normalize_whitespace(el.get_text(" "))
            if txt:
                blocks.append({"type": "P", "content": txt})
            return blocks
        if name == "blockquote":
            txt = normalize_whitespace(el.get_text(" "))
            if txt:
                blocks.append({"type": "BLOCKQUOTE", "content": txt})
            return blocks
        if name in ("ul", "ol"):
            for li in el.find_all("li", recursive=False):
                txt = normalize_whitespace(li.get_text(" "))
                if txt:
                    blocks.append({"type": "LI", "content": txt})
            return blocks
        for child in el.children:
            if isinstance(child, Tag):
                blocks.extend(self.element_to_blocks(child))
        return blocks

# =============================================================
# Adapter Registry + Selector
# =============================================================
ADAPTERS: Dict[str, SiteAdapter] = {
    "ur": URAdapter(),
    "pg": PaulGrahamAdapter(),
}

def get_adapter(blog_key: str) -> SiteAdapter:
    if blog_key not in ADAPTERS:
        raise ValueError(f"Unknown blog key: {list(ADAPTERS.keys())}")
    return ADAPTERS[blog_key]

# =============================================================
# CLI args and Per-blog Path Helpers
# =============================================================
def make_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Scrape a blog archive into per-post JSONs and analyses."
        )
    p.add_argument("--blog", choices=["ur", "pg"], default="pg")
    p.add_argument("--archive", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--drop-url", action="store_true")
    p.add_argument("--run-analysis", action="store_true")
    p.add_argument("--build-chunks", action="store_true")
    p.add_argument("--max-posts", type=int, default=None)
    p.add_argument("--request-timeout", type=int, default=30)
    p.add_argument("--delay", type=float, default=1.0)
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--log-level", default="INFO")

    return p.parse_args()

def blog_paths(blog_key: str):
    base = Path("data")
    out = {
        "DATA_DIR": base,
        "CACHE_DIR": base / "html_cache",  # shared
        "PER_POST_DIR": base / "blogposts" / blog_key,
        "ANALYSIS_DIR": base / "analysis" / blog_key,
        "ARCHIVE_CSV": base / f"{blog_key}_archive.csv",
        "POSTS_JSONL": base / f"{blog_key}_posts.jsonl",
        "POSTS_JSON":  base / f"{blog_key}_posts_pretty.json",
    }
    for d in [out["DATA_DIR"], out["CACHE_DIR"], out["PER_POST_DIR"], out["ANALYSIS_DIR"]]:
        d.mkdir(parents=True, exist_ok=True)
    return out

# =========================
# Helpers (System/Debug)
# =========================
def print_system_settings() -> None:
    logger.info("=== System Info ===")
    logger.info("sys.executable: %s", sys.executable)
    logger.info("sys.version: %s", sys.version.replace("\n", " "))
    logger.info("os.getcwd(): %s", os.getcwd())
    logger.info("===================")


# =========================
# Helpers (General / I/O)
# =========================
def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def cache_path_for_url(url: str, cache_dir: Path) -> Path:
    return cache_dir / f"{sha1(url)}.html"

# =========================
# Helpers (Networking)
# =========================
def make_session() -> requests.Session:
    header_user_agent = (
        "UR-Archive-Scraper/1.0 (+https://github.com/yourname) requests/2.x; educational use"
    )
    s = requests.Session()
    s.headers.update({"User-Agent": header_user_agent})
    return s

def fetch_html(
    url: str,
    session: Optional[requests.Session],
    use_cache: bool,
    cache_dir: Path,
    cfg: RunConfig
) -> str:
    path = cache_path_for_url(url, cache_dir)
    if use_cache and path.exists():
        return path.read_text(encoding="utf-8", errors="ignore")

    last_exception: Optional[Exception] = None
    for attempt in range(1, cfg.max_retries + 1):
        try:
            time.sleep(cfg.request_delay)
            resp = (session or make_session()).get(url, timeout=cfg.request_timeout)
            resp.raise_for_status()
            html = resp.text
            path.write_text(html, encoding="utf-8", errors="ignore")
            return html
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            last_exception = e
            time.sleep(cfg.request_delay * (2 ** (attempt - 1)))
    raise last_exception  # type: ignore[misc]

# =========================
# Helpers (Parsing primitives)
# =========================
def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()

def make_soup(html: str) -> BeautifulSoup:
    for parser in ("lxml", "html5lib", "html.parser"):
        try:
            return BeautifulSoup(html, parser)
        except Exception:
            continue
    raise RuntimeError("No HTML parser available. Install lxml or html5lib, or rely on 'html.parser'.")

def slugify_filename(text: str, max_len: int = 120) -> str:
    text = normalize_whitespace(text or "") or "untitled"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-") or "untitled"
    if len(stem) > max_len:
        stem = stem[:max_len].rstrip("._-")
    return stem

def stable_post_stem(title: str, url: str, publish_date: Optional[str]) -> str:
    slug = slugify_filename(title or "untitled")
    url_id = sha1(url)[:8] if url else "noid"
    date_part = ""
    if publish_date:
        date_part = re.sub(r"[^0-9\-]", "", publish_date)[:10]
    parts = [p for p in (date_part, slug, url_id) if p]
    return "_".join(parts)

def write_post_file(
    rec: dict,
    per_post_dir: Path,
    overwrite: bool,
    drop_url: bool
) -> Tuple[Path, bool]:
    per_post_dir.mkdir(parents=True, exist_ok=True)
    data = dict(rec)
    if drop_url:
        data.pop("url", None)
    stem = stable_post_stem(
        title=data.get("title", "untitled"),
        url=rec.get("url", ""),
        publish_date=data.get("publishDate", ""),
    )
    out_path = per_post_dir / f"{stem}.json"
    if out_path.exists() and not overwrite:
        return out_path, False
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return out_path, True

# =========================
# Metadata helpers
# =========================
def guess_author(soup: BeautifulSoup, adapter: SiteAdapter) -> str:
    """Guess the author using common HTML patterns and meta tags; fallback to adapter.default_author."""
    for sel, attr in [
        ('meta[name="author"]', "content"),
        ('meta[property="article:author"]', "content"),
        ('a[rel="author"]', None),
        ('span.author', None),
        ('div.author', None),
    ]:
        tag = soup.select_one(sel)
        if not tag:
            continue
        if attr:
            val = tag.get(attr)
            if val and normalize_whitespace(val):
                return normalize_whitespace(val)
        else:
            txt = normalize_whitespace(tag.get_text(" "))
            if txt:
                return txt
    return adapter.default_author

def probe_publish_date(soup: BeautifulSoup) -> Optional[str]:
    selectors = [
        'meta[property="article:published_time"]',
        'meta[name="date"]',
        'time[datetime]',
        'time.published',
        'span.date',
        'div.date',
    ]
    for sel in selectors:
        tag = soup.select_one(sel)
        if not tag:
            continue
        if tag.name == "meta":
            val = tag.get("content")
            if val and normalize_whitespace(val):
                return normalize_whitespace(val)
        if tag.name == "time":
            dt = tag.get("datetime")
            if dt and normalize_whitespace(dt):
                return normalize_whitespace(dt)
            txt = normalize_whitespace(tag.get_text(" "))
            if txt:
                return txt
        txt = normalize_whitespace(tag.get_text(" "))
        if txt:
            return txt
    return None

# =========================
# Build final JSON record
# =========================
def build_post_json(
    url: str,
    html: str,
    adapter: SiteAdapter,
    title_hint: Optional[str],
    date_hint: Optional[str],
    words_per_min: int
) -> Dict:
    soup = make_soup(html)

    # Title
    title = title_hint
    if not title:
        h1 = soup.find("h1")
        if h1:
            t = normalize_whitespace(h1.get_text(" "))
            if t:
                title = t
    if not title and soup.title and soup.title.string:
        title = normalize_whitespace(soup.title.string)

    # Author
    author = guess_author(soup, adapter)

    # Content
    root = adapter.choose_content_root(soup)
    blocks = adapter.element_to_blocks(root)

    # Read-time
    word_count = sum(len(b["content"].split()) for b in blocks if "content" in b)
    read_time = f"{max(1, math.ceil(word_count / float(words_per_min)))} min read"

    # Publish date
    publish_date = date_hint or probe_publish_date(soup)
    if not publish_date and isinstance(adapter, PaulGrahamAdapter):
        publish_date = adapter.extract_publish_date_text(soup)

    return {
        "title": title or "Untitled",
        "author": author,
        "readTime": read_time,
        "publishDate": publish_date if publish_date else "",
        "url": url,
        "blocks": blocks,
    }

# =========================
# Writers
# =========================
def save_archive_csv(rows: List[ArchiveItem], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["title", "url", "date"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"title": r.title, "url": r.url, "date": r.date})

def write_jsonl(records: List[Dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def write_pretty_json(records: List[Dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

# =========================
# Scraper Orchestrator
# =========================
def scrape_all(
    adapter: SiteAdapter,
    archive_url: Optional[str],
    paths: Dict[str, Path],
    overwrite: bool,
    cfg: RunConfig,
    max_posts: Optional[int] = None
) -> List[Dict]:
    session = make_session()
    archive_url = archive_url or adapter.default_archive_url
    archive_html = fetch_html(archive_url, session, True, paths["CACHE_DIR"], cfg)
    archive_rows = adapter.parse_archive(archive_html)
    logger.info("[%s] Found %d posts in archive.", adapter.key, len(archive_rows))

    if cfg.save_archive_csv:
        save_archive_csv(archive_rows, paths["ARCHIVE_CSV"])
        logger.info("Wrote archive CSV → %s", paths["ARCHIVE_CSV"])

    records: List[Dict] = []
    start = time.perf_counter()
    total = len(archive_rows)

    rows_iter = archive_rows if max_posts is None else archive_rows[:max_posts]
    total = len(rows_iter)
    for i, item in enumerate(rows_iter, start=1):
        try:
            html = fetch_html(item.url, session=session, use_cache=True, cache_dir=paths["CACHE_DIR"], cfg=cfg)
            rec  = build_post_json(
                url=item.url, html=html, adapter=adapter,
                title_hint=item.title, date_hint=item.date,
                words_per_min=cfg.words_per_min
            )
            path, wrote = write_post_file(rec, per_post_dir=paths["PER_POST_DIR"], overwrite=overwrite, drop_url=cfg.drop_url)
            records.append(rec)

            elapsed = time.perf_counter() - start
            ips = (i / elapsed) if elapsed > 0 else 0.0
            status = "wrote" if wrote else "skip (exists)"
            rel = path.relative_to(paths["DATA_DIR"])
            logger.info("[%d/%d] %s: %s → %s | %.2f it/s", i, total, status, item.title, rel, ips)

        except Exception as exc:
            elapsed = time.perf_counter() - start
            ips = (i / elapsed) if elapsed > 0 else 0.0
            logger.warning("[%d/%d] FAILED: %s (%s) :: %s | %.2f it/s", i, total, item.title, item.url, exc, ips)


    if cfg.save_aggregates and records:
        write_jsonl(records, paths["POSTS_JSONL"])
        write_pretty_json(records, paths["POSTS_JSON"])
        logger.info("Wrote JSONL -> %s", paths["POSTS_JSON"])
        logger.info("Wrote JSON -> %s", paths["POSTS_JSON"])
    return records

# =========================
# Blocks → Text + DataFrame
# =========================
def blocks_to_text(blocks: List[Dict], sep: str = "\n\n") -> str:
    out: List[str] = []
    for b in blocks or []:
        t = (b.get("type") or "").upper()
        c = (b.get("content") or "").strip()
        if not c:
            continue
        if t == "H1":
            out.append(f"# {c}")
        elif t == "H2":
            out.append(f"## {c}")
        elif t == "H3":
            out.append(f"### {c}")
        elif t == "BLOCKQUOTE":
            q = "\n".join([f"> {line}" if line.strip() else line for line in c.splitlines()])
            out.append(q)
        elif t == "LI":
            out.append(f"- {c}")
        else:
            out.append(c)
    text = sep.join(out)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text

def word_count_from_blocks(blocks: List[Dict]) -> int:
    return sum(len((b.get("content") or "").split()) for b in (blocks or []))

def block_type_counts(blocks: List[Dict]) -> Dict[str, int]:
    wanted = ("P", "BLOCKQUOTE", "H1", "H2", "H3", "LI")
    counts = {t: 0 for t in wanted}
    for b in blocks or []:
        t = (b.get("type") or "").upper()
        if t in counts:
            counts[t] += 1
    return counts

def parse_minutes_from_label(label: Optional[str]) -> Optional[int]:
    if not label:
        return None
    m = re.search(r"(\d+)\s*min", str(label))
    return int(m.group(1)) if m else None

def load_posts_df(per_post_dir: Path, words_per_min: int) -> pd.DataFrame:
    records: List[Dict] = []
    files = sorted(per_post_dir.glob("*.json"))
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            rec = json.load(f)

        title = (rec.get("title") or "").strip()
        author = (rec.get("author") or "").strip()
        url = (rec.get("url") or "").strip()
        publish_date_raw = (rec.get("publishDate") or "").strip()
        blocks = rec.get("blocks", []) or []

        text = blocks_to_text(blocks)
        wc = len(text.split()) if text else word_count_from_blocks(blocks)

        read_time_label = rec.get("readTime")
        read_time_mins = parse_minutes_from_label(read_time_label)
        if read_time_mins is None:
            read_time_mins = max(1, math.ceil(wc / float(words_per_min)))

        btc = block_type_counts(blocks)
        text_plain = blocks_to_plaintext(blocks)

        records.append({
            "post_id": fp.stem,
            "file": fp.name,
            "title": title,
            "author": author,
            "url": url,
            "publishDate_raw": publish_date_raw,
            "text": text,
            "text_plain": text_plain,
            "word_count": wc,
            "read_time_mins": read_time_mins,
            "n_blocks": len(blocks),
            "n_P": btc["P"],
            "n_BLOCKQUOTE": btc["BLOCKQUOTE"],
            "n_H1": btc["H1"],
            "n_H2": btc["H2"],
            "n_H3": btc["H3"],
            "n_LI": btc["LI"],
        })

    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df["publishDate"] = pd.to_datetime(df["publishDate_raw"], errors="coerce", utc=True)
        df["month"] = df["publishDate"].dt.tz_localize(None).dt.to_period("M").astype(str)
        df["year"]  = df["publishDate"].dt.year
    else:
        df = pd.DataFrame(columns=[
            "post_id","file","title","author","url","publishDate_raw","text",
            "word_count","read_time_mins","n_blocks","n_P","n_BLOCKQUOTE","n_H1","n_H2","n_H3","n_LI",
            "publishDate","month","year"
        ])
    return df

# =========================
# Analysis helpers (EDA)
# =========================
def series_stats(s: pd.Series) -> pd.DataFrame:
    s = s.dropna()
    if s.empty:
        return pd.DataFrame([{
            "count": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"),
            "p05": float("nan"), "p25": float("nan"), "p50": float("nan"),
            "p75": float("nan"), "p95": float("nan"), "max": float("nan")
        }])
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    out = {
        "count": int(s.count()),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)) if s.count() > 1 else float("nan"),
        "min": float(s.min()),
        "p05": float(q.loc[0.05]),
        "p25": float(q.loc[0.25]),
        "p50": float(q.loc[0.5]),
        "p75": float(q.loc[0.75]),
        "p95": float(q.loc[0.95]),
        "max": float(s.max()),
    }
    return pd.DataFrame([out])

def save_histogram(series: pd.Series, bins: int, title: str, xlabel: str, outfile: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    series.dropna().plot(kind="hist", bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outfile)
    plt.close()
    logger.info("Saved figure → %s", outfile)

def run_analysis(df: pd.DataFrame, analysis_dir: Path) -> None:
    analysis_dir.mkdir(parents=True, exist_ok=True)
    if df.empty:
        logger.info("DataFrame is empty; nothing to analyze")
        return

    wc_stats = series_stats(df["word_count"])
    rt_stats = series_stats(df["read_time_mins"])
    wc_stats.to_csv(analysis_dir / "words_per_post_stats.csv", index=False)
    rt_stats.to_csv(analysis_dir / "read_time_minutes_stats.csv", index=False)
    logger.info("Saved stats CSVs.")

    save_histogram(df["word_count"], 50, "Words per blogpost", "Words", analysis_dir / "hist_words_per_post.png")
    save_histogram(df["read_time_mins"], 40, "Estimated read time (minutes)", "Minutes", analysis_dir / "hist_read_time_minutes.png")

    has_years = ("year" in df.columns) and df["year"].notna().any()
    if has_years:
        by_year = df.dropna(subset=["year"]).groupby("year", dropna=True)["title"].count().sort_index()
        if not by_year.empty:
            plt.figure(figsize=(9, 4.5))
            by_year.plot(kind="bar")
            plt.title("Posts per year")
            plt.xlabel("Year")
            plt.ylabel("# Posts")
            plt.grid(True, axis="y")
            plt.tight_layout()
            plt.savefig(analysis_dir / "posts_per_year.png")
            plt.close()
            logger.info("Saved figure -> %s", analysis_dir/"posts_per_year.png")

        avg_words = df.dropna(subset=["year"]).groupby("year", dropna=True)["word_count"].mean().sort_index()
        if not avg_words.empty:
            plt.figure(figsize=(9, 4.5))
            avg_words.plot()
            plt.title("Average words per post by year")
            plt.xlabel("Year")
            plt.ylabel("Avg. words")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(analysis_dir / "avg_words_per_year.png")
            plt.close()
            logger.info("Saved figure → %s", analysis_dir / "avg_words_per_year.png")

    df.to_csv(analysis_dir / "posts_summary.csv", index=False)
    logger.info("Wrote summary CSV → %s", analysis_dir / "posts_summary.csv")

# =========================
# Blocks → Plaintext
# =========================
def blocks_to_plaintext(blocks: List[Dict[str, str]], sep: str = "\n\n") -> str:
    return sep.join(
        normalize_whitespace(b.get("content", ""))
        for b in (blocks or [])
        if b.get("content")
    ).strip()

# =========================
# Chunking for embeddings
# =========================
def get_tokenizer_or_none() -> Optional[Callable[[str], int]]:
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return lambda s: len(enc.encode(s))
    except Exception:
        return None

def estimate_tokens(text: str, token_len_fn: Optional[Callable[[str], int]]) -> int:
    if token_len_fn:
        return token_len_fn(text)
    return max(1, int(math.ceil(len(text) / 4.0)))

def simple_sentence_split(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if p.strip()]

def chunk_text(
    text: str,
    max_tokens: int = 800,
    overlap_tokens: int = 120,
    token_len_fn: Optional[Callable[[str], int]] = None
) -> List[str]:
    if not text:
        return []
    sents = simple_sentence_split(text)
    chunks: List[str] = []
    buf: List[str] = []
    current_tokens = 0

    def tokens_of(s: str) -> int:
        return estimate_tokens(s, token_len_fn)

    for sent in sents:
        sent_tokens = tokens_of(sent)
        if sent_tokens > max_tokens:
            if buf:
                chunks.append(" ".join(buf).strip())
                buf, current_tokens = [], 0
            words = sent.split()
            approx_tok_per_word = max(1, int(math.ceil(sent_tokens / max(1, len(words)))))
            step = max(1, int(max_tokens / approx_tok_per_word))
            for i in range(0, len(words), step):
                chunks.append(" ".join(words[i:i+step]))
            continue

        if current_tokens + sent_tokens > max_tokens and buf:
            chunks.append(" ".join(buf).strip())
            if overlap_tokens > 0:
                tail: List[str] = []
                tail_tokens = 0
                for s in reversed(buf):
                    t = tokens_of(s)
                    if tail_tokens + t > overlap_tokens:
                        break
                    tail.append(s)
                    tail_tokens += t
                buf = list(reversed(tail))
                current_tokens = sum(tokens_of(s) for s in buf)
            else:
                buf = []
                current_tokens = 0

        buf.append(sent)
        current_tokens += sent_tokens

    if buf:
        chunks.append(" ".join(buf).strip())
    return [c for c in chunks if c.strip()]

def make_chunks_df(
    posts_df: pd.DataFrame,
    max_tokens: int = 800,
    overlap_tokens: int = 120,
) -> pd.DataFrame:
    token_len_fn = get_tokenizer_or_none()
    rows: List[Dict] = []
    for _, r in posts_df.iterrows():
        post_id = r["post_id"]
        title = r["title"]
        url = r.get("url", "")
        publish_date = r.get("publishDate")
        text = r["text"] or ""
        pieces = chunk_text(text=text, max_tokens=max_tokens, overlap_tokens=overlap_tokens, token_len_fn=token_len_fn)
        for idx, ch in enumerate(pieces):
            rows.append({
                "post_id": post_id,
                "chunk_index": idx,
                "chunk_id": f"{post_id}:{idx:04d}",
                "title": title,
                "url": url,
                "publishDate": publish_date,
                "text": ch,
                "n_tokens_est": estimate_tokens(ch, token_len_fn),
                "n_chars": len(ch),
            })
    return pd.DataFrame(rows)

def save_chunks(chunks_df: pd.DataFrame, analysis_dir: Path, blog_key: str) -> None:
    csv_path  = analysis_dir / f"{blog_key}_post_chunks.csv"
    jsonl_path = analysis_dir / f"{blog_key}_post_chunks.jsonl"
    chunks_df.to_csv(csv_path, index=False)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for _, row in chunks_df.iterrows():
            d = row.to_dict()
            v = d.get("publishDate")
            if isinstance(v, pd.Timestamp):
                d["publishDate"] = None if pd.isna(v) else v.isoformat()
            elif isinstance(v, datetime.datetime):
                d["publishDate"] = v.isoformat()
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    logger.info("Wrote chunks CSV -> %s", csv_path)
    logger.info("Wrote chunks JSONL -> %s", jsonl_path)

# =========================
# Code Execution Entry Point
# =========================
def main() -> None:
    args = make_args()
    setup_logging(args.log_level)
    logger.info("Starting run with args: %s", vars(args))

    print_system_settings()

    adapter = get_adapter(args.blog)
    paths = blog_paths(adapter.key)
    cfg = RunConfig(
        request_timeout=args.request_timeout,
        request_delay=args.delay,
        max_retries=args.max_retries,
        drop_url=args.drop_url,
    )

    records = scrape_all(adapter=adapter, archive_url=args.archive, paths=paths, overwrite=args.overwrite, cfg=cfg)

    if args.run_analysis or args.build_chunks:
        df = load_posts_df(per_post_dir=paths["PER_POST_DIR"], words_per_min=cfg.words_per_min)
        logging.info("Loaded %d posts for blog '%s'", len(df), adapter.key)
        
        if args.run_analysis and not df.empty:
            run_analysis(df, paths["ANALYSIS_DIR"])
        
        if args.build_chunks and not df.empty:
            chunks_df = make_chunks_df(df, max_tokens=800, overlap_tokens=120)
            logging.info("Built %d chunks from %d posts.", len(chunks_df), len(df))
            save_chunks(chunks_df, paths["ANALYSIS_DIR"], adapter.key)

    logger.info("\nDone.")

if __name__ == "__main__":
    main()