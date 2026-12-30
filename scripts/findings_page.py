#!/usr/bin/env python3
"""Write docs/findings.md from the curriculum ontology: one line per finding of every finished
experiment.

The findings live in experiments/04-curriculum-ontology/curated.ttl; this page is generated from
them, so it cannot drift. A finding corrected by a later one is shown under the one that
corrects it.

Usage:
    uv run --no-sync python scripts/findings_page.py          # write docs/findings.md
    uv run --no-sync python scripts/findings_page.py --check  # exit 1 if it is out of date
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs/findings.md"
BUILD = REPO / "experiments/04-curriculum-ontology/build.py"

QUERY = """
PREFIX : <https://example.org/ai-lab/curriculum#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?phase ?phaseLabel ?position ?experiment ?finding ?corrected WHERE {
  ?exp :produced ?f ; :done true ; :inPhase ?phase ; :position ?position ; rdfs:label ?experiment .
  ?phase rdfs:label ?phaseLabel .
  ?f rdfs:label ?finding .
  FILTER NOT EXISTS { ?newer :corrects ?f }
  OPTIONAL { ?f :corrects ?old . ?old rdfs:label ?corrected }
}
"""

HEADER = """# Findings

What the lab has found so far: one line per finding, grouped by phase, with a link to the lesson
that explains it. A finding that was corrected by a later run is shown under the correction.

_Generated from the curriculum ontology
([`curated.ttl`](../experiments/04-curriculum-ontology/curated.ttl)) by `scripts/findings_page.py`.
Do not edit by hand: change `curated.ttl` and run the script._
"""


def _load_build():
    spec = importlib.util.spec_from_file_location("exp04_build", BUILD)
    assert spec is not None and spec.loader is not None, BUILD
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render(repo: Path = REPO) -> str:
    graph = _load_build().build_graph(repo)
    phases: dict[int, tuple[str, list[tuple[int, str, str, str | None]]]] = {}
    for row in graph.query(QUERY):
        match = re.search(r"phase-(\d+)$", str(row.phase))
        assert match, row.phase
        number = int(match[1])
        corrected = None if row.corrected is None else str(row.corrected)
        entry = (int(row.position), str(row.experiment), str(row.finding), corrected)
        phases.setdefault(number, (str(row.phaseLabel), []))[1].append(entry)

    lines = [HEADER]
    for number in sorted(phases):
        label, entries = phases[number]
        lines += [f"## Phase {number} · {label}", "", "| Experiment | Finding |", "|---|---|"]
        previous = None
        for _, experiment, finding, corrected in sorted(entries):
            lesson = f"[{experiment}](../experiments/{experiment}/README.md)"
            link = "" if experiment == previous else lesson
            previous = experiment
            text = finding if corrected is None else f"{finding}<br>_Corrects: {corrected}_"
            lines.append(f"| {link} | {text} |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if docs/findings.md is out of date")
    args = ap.parse_args()
    page = render()
    if args.check:
        if not PAGE.is_file() or PAGE.read_text("utf-8") != page:
            print("docs/findings.md is out of date: run scripts/findings_page.py", file=sys.stderr)
            return 1
        print("docs/findings.md is up to date")
        return 0
    PAGE.write_text(page, "utf-8")
    print(f"wrote {PAGE.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
