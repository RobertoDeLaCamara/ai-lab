import datetime as dt
import importlib.util
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"

_spec = importlib.util.spec_from_file_location("papers_digest", ROOT / "scripts/papers_digest.py")
pd = importlib.util.module_from_spec(_spec)
sys.modules["papers_digest"] = pd  # dataclasses need the module registered
_spec.loader.exec_module(pd)


def test_parse_arxiv_fixture():
    papers = pd.parse_arxiv((FIX / "arxiv.xml").read_text())
    assert len(papers) == 3
    assert all(p.title and p.summary and "v" not in p.arxiv_id[-2:] for p in papers)
    assert all(p.sources == {"arxiv"} for p in papers)


def test_parse_hf_fixture():
    papers = pd.parse_hf(json.loads((FIX / "hf_daily.json").read_text()))
    assert len(papers) == 3
    assert papers[0].title.startswith("EmbodiVerse")
    assert all(p.sources == {"hf"} for p in papers)


def test_merge_dedups_and_keeps_upvotes():
    a = pd.Paper("2612.00001", "T", "S", {"arxiv"}, categories=["cs.LG"])
    b = pd.Paper("2612.00001", "T", "", {"hf"}, upvotes=7)
    (m,) = pd.merge([a, b])
    assert m.sources == {"arxiv", "hf"} and m.upvotes == 7 and m.categories == ["cs.LG"]


def test_classify_word_boundaries_and_exclude():
    papers = [
        pd.Paper("1", "A world model for robots", "latent dynamics", {"arxiv"}),
        pd.Paper("2", "Agentic tool use", "we study agents", {"arxiv"}),
        pd.Paper("3", "Malware agent", "agent for malware", {"arxiv"}),
        pd.Paper("4", "Reagent chemistry", "reagents only", {"arxiv"}),
    ]
    phases = {"world": ["world model", "latent dynamics"], "agents": ["agent", "agentic"]}
    out = pd.classify(papers, phases, exclude=["malware"], min_score=1)
    assert [p.arxiv_id for p, _ in out["world"]] == ["1"]
    assert {p.arxiv_id for p, _ in out["agents"]} == {"2"}  # 3 excluded, 4 is not a word match
    assert out["world"][0][1] == ["world model", "latent dynamics"]


def test_render_and_output_path(tmp_path):
    p = pd.Paper("2612.00001", "Mamba goes big", "", {"hf"}, upvotes=3)
    grouped = {"4 · New architectures": [(p, ["Mamba"])], "6 · World models": []}
    end = dt.date(2026, 12, 3)
    md = pd.render(grouped, end - dt.timedelta(days=6), end, 5, {"arxiv": 1, "hf": 1, "unique": 1})
    assert md.startswith("# Papers digest 2026-W49")
    assert "[Mamba goes big](https://arxiv.org/abs/2612.00001) · 🤗 3" in md
    assert "_Nothing this week._" in md
    assert pd.output_path(tmp_path, end).name == "2026-49.md"


def test_weekly_windows_leave_arxiv_time_and_no_gaps(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/papers.yaml").read_text(encoding="utf-8"))
    monday = dt.date(2027, 1, 4)
    start, end = pd.window(cfg, monday)
    assert (start, end) == (dt.date(2026, 12, 24), dt.date(2026, 12, 30))
    assert pd.output_path(tmp_path, end).name == "2026-53.md"  # does not overwrite week 52
    next_start, _ = pd.window(cfg, monday + dt.timedelta(days=7))
    assert next_start == end + dt.timedelta(days=1)


def test_explicit_end_ignores_the_lag():
    cfg = {"window_days": 7, "lag_days": 5}
    end = dt.date(2026, 12, 27)
    assert pd.window(cfg, dt.date(2026, 12, 28), end) == (dt.date(2026, 12, 21), end)


def test_config_is_valid_and_excludes_security():
    cfg = yaml.safe_load((ROOT / "configs/papers.yaml").read_text())
    assert set(cfg["arxiv"]["categories"]) == {"cs.LG", "cs.CL"}
    assert len(cfg["phases"]) == 9
    assert {"malware", "intrusion detection", "network traffic"} <= set(cfg["exclude"])


def test_parse_total_fixture():
    assert pd.parse_total((FIX / "arxiv.xml").read_text()) == 2104


def test_score_weights_title_over_abstract():
    kws = [(k, pd._pattern(k)) for k in ["world model", "JEPA"]]
    p = pd.Paper("1", "A world model", "trained with JEPA", {"arxiv"})
    assert pd.score(p, kws, title_weight=2) == (3, ["world model", "JEPA"])
    assert pd.score(p, kws, title_weight=1) == (2, ["world model", "JEPA"])


def test_classify_min_score_drops_abstract_only_mentions():
    papers = [
        pd.Paper("1", "Sepsis prediction", "we discuss reproducibility", {"arxiv"}),
        pd.Paper("2", "Reproducibility of ML", "", {"arxiv"}),
    ]
    out = pd.classify(papers, {"setup": ["reproducibility"]}, [], min_score=2, title_weight=2)
    assert [p.arxiv_id for p, _ in out["setup"]] == ["2"]


def test_classify_single_phase_picks_best_then_config_order():
    papers = [
        pd.Paper("1", "Linear attention at scale", "attention", {"arxiv"}),
        pd.Paper("2", "Agents", "world model", {"arxiv"}),
    ]
    phases = {
        "llm": ["attention"],
        "arch": ["linear attention", "state space model"],
        "agents": ["agents"],
        "world": ["agents"],
    }
    out = pd.classify(papers, phases, [], min_score=1, title_weight=2, single_phase=True)
    # 1: llm and arch both score 2 -> tie goes to the first phase in config order
    assert [p.arxiv_id for p, _ in out["llm"]] == ["1"] and out["arch"] == []
    assert [p.arxiv_id for p, _ in out["agents"]] == ["2"] and out["world"] == []
    multi = pd.classify(papers, phases, [], min_score=1, title_weight=2)
    assert len(multi["arch"]) == 1 and len(multi["world"]) == 1


def test_config_phases_match_roadmap():
    """Same numbers in the same order, and each pair of titles shares a word (Agents = Agents)."""
    cfg = yaml.safe_load((ROOT / "configs/papers.yaml").read_text(encoding="utf-8"))
    roadmap = (ROOT / "docs/roadmap.md").read_text(encoding="utf-8")
    expected = re.findall(r"^## Phase (\d+) · (.+)$", roadmap, re.MULTILINE)
    actual = [tuple(name.split(" · ", 1)) for name in cfg["phases"]]
    assert [n for n, _ in actual] == [n for n, _ in expected]
    for (_, digest_title), (_, roadmap_title) in zip(actual, expected, strict=True):
        assert set(digest_title.lower().split()) & set(roadmap_title.lower().split())
    assert all(cfg["phases"].values()), "every phase needs keywords"
