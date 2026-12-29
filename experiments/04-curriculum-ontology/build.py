#!/usr/bin/env python3
"""Build the curriculum graph, validate it with SHACL and answer the competency questions.

Usage:
    uv run --no-sync python experiments/04-curriculum-ontology/build.py [--question q2]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from pyshacl import validate
from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CUR = Namespace("https://example.org/ai-lab/curriculum#")
OPTIONAL = "_(optional)_"


def parse_roadmap(text: str) -> list[dict]:
    """One record per checkbox line: phase number and title, text, done, core."""
    items: list[dict] = []
    phase = None
    optional_phase = False
    for line in text.splitlines():
        if m := re.match(r"## Phase (\d+) · (.+)", line):
            phase, optional_phase = (int(m[1]), m[2]), False
        elif line.startswith("## "):
            phase = None
        elif line.startswith("_Optional phase._"):
            optional_phase = True
        elif phase and (m := re.match(r"- \[([ x])\] (.+)", line)):
            core = not optional_phase and OPTIONAL not in m[2]
            items.append({"phase": phase, "text": m[2], "done": m[1] == "x", "core": core})
    return items


def parse_queue(text: str) -> list[tuple[str, str]]:
    """(url, title) of every entry, without the commented examples."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    return [(m[2], m[1]) for m in re.finditer(r"^- \[Phase \d+\] (.+?) — (\S+)", text, re.M)]


def has_result(readme: str) -> bool:
    m = re.search(r"^## Result\n(.*?)(?=^## |\Z)", readme, re.M | re.S)
    body = m[1].strip() if m else ""
    return bool(body) and not body.startswith(("_Pending", "Numbers, plots and the MLflow"))


def build_graph(repo: Path = REPO) -> Graph:
    """Schema + curated data + what the repo already says. Fails if the two sources disagree."""
    g = Graph()
    g.parse(HERE / "ontology.ttl")
    g.parse(HERE / "curated.ttl")

    keys = {str(key): exp for exp, key in g.subject_objects(CUR.roadmapKey)}
    unused = set(keys)
    for position, item in enumerate(parse_roadmap((repo / "docs/roadmap.md").read_text("utf-8"))):
        matches = [k for k in keys if item["text"].startswith(k)]
        if len(matches) > 1 or (item["core"] and not matches):
            raise ValueError(f"{len(matches)} curated entries for roadmap line: {item['text']}")
        unused -= set(matches)
        exp = keys[matches[0]] if matches else CUR[f"exp-line-{position}"]
        number, title = item["phase"]
        phase = CUR[f"phase-{number}"]
        g.add((phase, RDF.type, CUR.Phase))
        g.add((phase, RDFS.label, Literal(title, lang="en")))
        name = re.split(r": ", item["text"].replace(OPTIONAL, ""), maxsplit=1)[0].strip()
        g.add((exp, RDF.type, CUR.Experiment))
        g.add((exp, RDFS.label, Literal(name, lang="en")))
        g.add((exp, CUR.inPhase, phase))
        g.add((exp, CUR.done, Literal(item["done"])))
        g.add((exp, CUR.core, Literal(item["core"])))
        g.add((exp, CUR.position, Literal(position)))
        readme = repo / "experiments" / name / "README.md"
        if readme.is_file():
            g.add((exp, CUR.hasResult, Literal(has_result(readme.read_text("utf-8")))))
    if unused:
        raise ValueError(f"curated keys that match no roadmap line: {sorted(unused)}")

    for url, title in parse_queue((repo / "papers/queue.md").read_text("utf-8")):
        g.add((URIRef(url), RDF.type, CUR.Paper))
        g.add((URIRef(url), RDFS.label, Literal(title, lang="en")))
    return g


def check(g: Graph) -> tuple[bool, str]:
    conforms, _, report = validate(g, shacl_graph=str(HERE / "shapes.ttl"), inference="none")
    return conforms, report


def answer(g: Graph, question: str) -> list[tuple]:
    rows = g.query((HERE / "queries" / f"{question}.rq").read_text("utf-8"))
    return [tuple(None if v is None else v.toPython() for v in row) for row in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", choices=[p.stem for p in sorted(HERE.glob("queries/*.rq"))])
    args = ap.parse_args()
    g = build_graph()
    print(f"{len(g)} triples")
    conforms, report = check(g)
    print("Q7, Q8 (SHACL): " + ("no errors" if conforms else report))
    for path in sorted(HERE.glob("queries/*.rq")):
        if args.question in (None, path.stem):
            print(f"\n{path.stem.upper()} {path.read_text('utf-8').splitlines()[0].lstrip('# ')}")
            rows = answer(g, path.stem)
            for row in rows or [("none",)]:
                print("  " + " | ".join("-" if v is None else str(v) for v in row))
    return 0 if conforms else 1


if __name__ == "__main__":
    sys.exit(main())
