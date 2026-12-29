#!/usr/bin/env python3
"""Weekly papers digest: HF Daily Papers + arXiv, filtered by roadmap phase.

Usage:
    uv run python scripts/papers_digest.py                 # 7 days, ending lag_days ago
    uv run python scripts/papers_digest.py --end 2026-12-03 --dry-run

Writes papers/inbox/YYYY-WW.md (ISO year and week of the window's end date).
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
import yaml

log = logging.getLogger("papers_digest")

HF_URL = "https://huggingface.co/api/daily_papers"
ARXIV_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
USER_AGENT = "ai-lab-papers-digest/0.1"


@dataclass
class Paper:
    arxiv_id: str
    title: str
    summary: str
    sources: set[str] = field(default_factory=set)
    upvotes: int = 0
    categories: list[str] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"https://arxiv.org/abs/{self.arxiv_id}"


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _strip_version(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id)


def parse_hf(items: list[dict[str, Any]]) -> list[Paper]:
    papers = []
    for item in items:
        p = item.get("paper") or {}
        if not p.get("id"):
            continue
        papers.append(
            Paper(
                arxiv_id=_strip_version(p["id"]),
                title=_clean(p.get("title") or item.get("title", "")),
                summary=_clean(p.get("summary") or item.get("summary", "")),
                sources={"hf"},
                upvotes=int(p.get("upvotes") or 0),
            )
        )
    return papers


def parse_arxiv(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.iter(f"{ATOM}entry"):
        raw_id = entry.findtext(f"{ATOM}id", "")
        arxiv_id = _strip_version(raw_id.rsplit("/abs/", 1)[-1])
        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=_clean(entry.findtext(f"{ATOM}title", "")),
                summary=_clean(entry.findtext(f"{ATOM}summary", "")),
                sources={"arxiv"},
                categories=[c.get("term", "") for c in entry.findall(f"{ATOM}category")],
            )
        )
    return papers


def fetch_hf(session: requests.Session, start: dt.date, end: dt.date) -> list[Paper]:
    papers: list[Paper] = []
    day = start
    while day <= end:
        resp = session.get(HF_URL, params={"date": day.isoformat()}, timeout=30)
        resp.raise_for_status()
        papers.extend(parse_hf(resp.json()))
        day += dt.timedelta(days=1)
    return papers


def fetch_arxiv(
    session: requests.Session, cfg: dict[str, Any], start: dt.date, end: dt.date
) -> list[Paper]:
    cats = " OR ".join(f"cat:{c}" for c in cfg["categories"])
    span = f"[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"
    query = f"({cats}) AND submittedDate:{span}"
    page_size, delay = int(cfg["page_size"]), float(cfg["delay_seconds"])
    limit = int(cfg["max_results"])
    papers: list[Paper] = []
    offset, retries = 0, 0
    # arXiv sometimes returns short or empty pages mid-query: page by totalResults, retry empties.
    while offset < limit:
        if offset or retries:
            time.sleep(delay)
        params = {
            "search_query": query,
            "start": offset,
            "max_results": page_size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        resp = session.get(ARXIV_URL, params=params, timeout=60)
        resp.raise_for_status()
        total = parse_total(resp.text)
        page = parse_arxiv(resp.text)
        if not page and offset < total and retries < 3:
            retries += 1
            continue
        papers.extend(page)
        retries = 0
        offset += page_size
        if offset >= total:
            break
    return papers


def parse_total(xml_text: str) -> int:
    root = ET.fromstring(xml_text)
    found = root.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
    return int(found) if found and found.isdigit() else 0


def merge(papers: list[Paper]) -> list[Paper]:
    by_id: dict[str, Paper] = {}
    for p in papers:
        if p.arxiv_id in by_id:
            seen = by_id[p.arxiv_id]
            seen.sources |= p.sources
            seen.upvotes = max(seen.upvotes, p.upvotes)
            seen.categories = seen.categories or p.categories
            seen.summary = seen.summary or p.summary
        else:
            by_id[p.arxiv_id] = p
    return list(by_id.values())


def _pattern(keyword: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-]){re.escape(keyword)}(?![\w-])", re.IGNORECASE)


def score(
    paper: Paper, keywords: list[tuple[str, re.Pattern[str]]], title_weight: int
) -> tuple[int, list[str]]:
    """Each keyword counts once: title_weight if it is in the title, 1 if only in the abstract."""
    total, hits = 0, []
    for kw, rx in keywords:
        if rx.search(paper.title):
            total += title_weight
        elif rx.search(paper.summary):
            total += 1
        else:
            continue
        hits.append(kw)
    return total, hits


def classify(
    papers: list[Paper],
    phases: dict[str, list[str]],
    exclude: list[str],
    min_score: int,
    title_weight: int = 1,
    single_phase: bool = False,
) -> dict[str, list[tuple[Paper, list[str]]]]:
    """Return {phase: [(paper, matched keywords)]}, best first.

    With single_phase, a paper goes only to its highest-scoring phase (ties: first in config order).
    """
    excl = [_pattern(k) for k in exclude]
    compiled = {ph: [(k, _pattern(k)) for k in kws] for ph, kws in phases.items()}
    scored: dict[str, list[tuple[int, Paper, list[str]]]] = {ph: [] for ph in phases}
    for p in papers:
        if any(rx.search(f"{p.title} {p.summary}") for rx in excl):
            continue
        matches = []
        for phase, kws in compiled.items():
            s, hits = score(p, kws, title_weight)
            if s >= min_score:
                matches.append((s, phase, hits))
        if single_phase and matches:
            best = max(s for s, _, _ in matches)
            matches = [next(m for m in matches if m[0] == best)]
        for s, phase, hits in matches:
            scored[phase].append((s, p, hits))
    out: dict[str, list[tuple[Paper, list[str]]]] = {}
    for phase, items in scored.items():
        items.sort(key=lambda t: (t[0], "hf" in t[1].sources, t[1].upvotes), reverse=True)
        out[phase] = [(p, hits) for _, p, hits in items]
    return out


def render(
    grouped: dict[str, list[tuple[Paper, list[str]]]],
    start: dt.date,
    end: dt.date,
    max_per_phase: int,
    totals: dict[str, int],
) -> str:
    year, week, _ = end.isocalendar()
    lines = [
        f"# Papers digest {year}-W{week:02d}",
        "",
        f"Window: {start.isoformat()} → {end.isoformat()} · "
        f"fetched: arXiv {totals['arxiv']}, HF Daily {totals['hf']}, unique {totals['unique']}",
        "",
        "Move what you want to read to `papers/queue.md`.",
        "",
    ]
    for phase, items in grouped.items():
        lines.append(f"## {phase} ({len(items)})")
        lines.append("")
        if not items:
            lines += ["_Nothing this week._", ""]
            continue
        for paper, hits in items[:max_per_phase]:
            badge = f" · 🤗 {paper.upvotes}" if "hf" in paper.sources else ""
            lines.append(f"- [ ] [{paper.title}]({paper.url}){badge} — _{', '.join(hits)}_")
        if len(items) > max_per_phase:
            lines.append(f"- … {len(items) - max_per_phase} more not shown")
        lines.append("")
    return "\n".join(lines)


def window(
    cfg: dict[str, Any], today: dt.date, end: dt.date | None = None
) -> tuple[dt.date, dt.date]:
    """First and last day to fetch. Without an explicit end, stop lag_days before today."""
    end = end or today - dt.timedelta(days=int(cfg["lag_days"]))
    return end - dt.timedelta(days=int(cfg["window_days"]) - 1), end


def output_path(out_dir: Path, end: dt.date) -> Path:
    year, week, _ = end.isocalendar()
    return out_dir / f"{year}-{week:02d}.md"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/papers.yaml")
    ap.add_argument(
        "--end", type=dt.date.fromisoformat, help="last day of window (default: lag_days ago)"
    )
    ap.add_argument("--dry-run", action="store_true", help="print instead of writing the file")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    start, end = window(cfg, dt.date.today(), args.end)

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    arxiv = fetch_arxiv(session, cfg["arxiv"], start, end)
    hf = fetch_hf(session, start, end) if cfg["hf_daily"]["enabled"] else []
    papers = merge(arxiv + hf)
    log.info("arxiv=%d hf=%d unique=%d", len(arxiv), len(hf), len(papers))

    grouped = classify(
        papers,
        cfg["phases"],
        cfg.get("exclude", []),
        int(cfg["min_score"]),
        title_weight=int(cfg.get("title_weight", 1)),
        single_phase=bool(cfg.get("single_phase", False)),
    )
    totals = {"arxiv": len(arxiv), "hf": len(hf), "unique": len(papers)}
    text = render(grouped, start, end, int(cfg["max_per_phase"]), totals)
    if args.dry_run:
        print(text)
        return 0
    path = output_path(Path(cfg["output_dir"]), end)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    log.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
