#!/usr/bin/env python3
"""Compare the curriculum graph of experiment 04 with and without inference.

Usage:
    uv run --no-sync python experiments/05-ontology-reasoning/reason.py [--only r5]
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
import time
from collections import Counter
from functools import cache
from pathlib import Path

import owlrl
from rdflib import OWL, RDF, RDFS, XSD, BNode, Graph, Literal, URIRef

HERE = Path(__file__).resolve().parent
EXP04 = HERE.parent / "04-curriculum-ontology"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load("exp04_build", EXP04 / "build.py")
CUR = build.CUR
CLASSES = [CUR.Phase, CUR.Experiment, CUR.Concept, CUR.Paper, CUR.Finding]
QUESTIONS = ["q1", "q2", "q3", "q4", "q5", "q6", "q9"]
REGIMES = ["none", "rdfs", "owlrl", "owlrl+axioms"]
NEED_PATH = "(:requires/:buildsOn*)|(:covers/:buildsOn+)"
ERROR = URIRef("http://www.daml.org/2002/03/agents/agent-ont#error")  # how owlrl reports


def copy(g: Graph) -> Graph:
    new = Graph()
    for triple in g:
        new.add(triple)
    return new


class SameLiteral:
    """owlrl compares literals as Python values, so `true` equals `1` and "a" equals "a"@en.

    RDF says they are different values. Without this, RDFS inference duplicates answers.
    """

    @staticmethod
    def _literals_same_as(a, b):
        return (a.datatype, a.language, a.value) == (b.datatype, b.language, b.value)


class Rdfs(SameLiteral, owlrl.RDFS_Semantics):
    pass


class OwlRl(SameLiteral, owlrl.OWLRL_Semantics):
    pass


SEMANTICS = {
    "rdfs": Rdfs,
    "rdfs as shipped": owlrl.RDFS_Semantics,
    "owlrl": OwlRl,
    "owlrl+axioms": OwlRl,
}


def infer(g: Graph, regime: str) -> Graph:
    """A new graph with everything the regime derives."""
    g = copy(g)
    if regime == "none":
        return g
    if regime == "owlrl+axioms":
        g.parse(HERE / "axioms.ttl")
    owlrl.DeductiveClosure(SEMANTICS[regime]).expand(g)
    return g


def contradictions(g: Graph) -> list[str]:
    return sorted(str(o) for o in g.objects(None, ERROR))


def skipped_by_owlrl(g: Graph) -> list[str]:
    """Contradictions that OWL RL defines on literals (dt-diff, dt-not-type) and owlrl omits."""
    found = []
    for p in g.subjects(RDF.type, OWL.FunctionalProperty):
        for s in set(g.subjects(p, None)):
            values = {o for o in g.objects(s, p) if isinstance(o, Literal)}
            if len(values) > 1:
                found.append(f"{s} has {len(values)} different values of {p}")
    for p, datatype in g.subject_objects(RDFS.range):
        if str(datatype).startswith(str(XSD)):
            for o in set(g.objects(None, p)):
                if isinstance(o, Literal) and (o.datatype or XSD.string) != datatype:
                    found.append(f"{o!r} is not {datatype}")
    return sorted(found)


def answer_text(g: Graph, query: str) -> list[tuple]:
    return [tuple(None if v is None else v.toPython() for v in row) for row in g.query(query)]


def query_text(question: str) -> str:
    return (EXP04 / "queries" / f"{question}.rq").read_text("utf-8")


def simplified(question: str) -> str:
    """The query with the property path replaced by the inferred property."""
    text = query_text(question)
    if text.count(NEED_PATH) != 1:
        raise ValueError(f"{question} does not use the path once")
    return text.replace(NEED_PATH, ":needs")


@cache
def curriculum(regime: str) -> Graph:
    return infer(build.build_graph(), regime)


def r1() -> None:
    base = curriculum("none")
    for regime in (*REGIMES[1:], "rdfs as shipped"):
        g = curriculum(regime)
        changed = [q for q in QUESTIONS if build.answer(g, q) != build.answer(base, q)]
        print(f"  {regime:15} answers that change: {', '.join(changed) or 'none'}")
        for q in changed:
            before, after = Counter(build.answer(base, q)), Counter(build.answer(g, q))
            print(f"    {q}: {sum((after - before).values())} rows added, for example")
            print(f"      {next(iter(after - before), None)}")
            print(f"      {sum((before - after).values())} rows lost")
        conforms, report = build.check(g)
        violations = report.count("Focus Node")
        print(f"  {'':15} SHACL: {'valid' if conforms else f'{violations} violations'}")


def new_relations(base: Graph, g: Graph) -> list[tuple]:
    return [
        (s, p, o)
        for s, p, o in g
        if (s, p, o) not in base and str(p).startswith(str(CUR)) and not isinstance(o, Literal)
    ]


def categories(base: Graph, g: Graph) -> Counter:
    """New triples by kind."""
    count: Counter = Counter()
    for s, p, o in g:
        if (s, p, o) in base:
            continue
        ours = isinstance(s, URIRef) and not isinstance(o, BNode)
        if p == RDF.type and o in CLASSES:
            count["type in the curriculum"] += 1
        elif p == RDF.type and str(o).startswith(str(CUR)):
            count["type defined in axioms.ttl"] += 1
        elif ours and str(p).startswith(str(CUR)) and not isinstance(o, Literal):
            count["relation between things"] += 1
        elif str(p).startswith(str(CUR)):
            count["literal value"] += 1
        elif s == o:
            count["x related to itself"] += 1
        elif p == RDF.type and o in (RDFS.Resource, OWL.Thing, RDFS.Literal):
            count["everything is a thing"] += 1
        else:
            count["about the vocabulary"] += 1
    return count


def r2() -> None:
    base = curriculum("none")
    for regime in REGIMES[1:]:
        g = curriculum(regime)
        print(f"  {regime}: {len(base)} -> {len(g)} triples")
        for name, n in categories(base, g).most_common():
            print(f"    {n:5} {name}")
    relations = Counter(str(p).rpartition("#")[2] for _, p, _ in new_relations(base, g))
    print(f"    relations: {dict(relations)}")


def r3() -> None:
    base, g = curriculum("none"), curriculum("owlrl+axioms")
    for q in ("q2", "q3", "q5", "q9"):
        same = answer_text(g, simplified(q)) == build.answer(base, q)
        print(f"  {q} without * and +: {'same answer' if same else 'DIFFERENT'}")


def types(g: Graph) -> set[tuple]:
    return {(s, c) for c in CLASSES for s in g.subjects(RDF.type, c)}


def without_types(g: Graph) -> Graph:
    g = copy(g)
    for s, c in types(g):
        g.remove((s, RDF.type, c))
    return g


def recover_types(regime: str) -> dict[str, Counter]:
    truth = types(build.build_graph())
    stripped = without_types(build.build_graph())
    g = infer(stripped, regime)
    got = types(g)
    name = {c: str(c).rpartition("#")[2] for c in CLASSES}
    return {
        "recovered": Counter(name[c] for _, c in truth & got),
        "missing": Counter(name[c] for _, c in truth - got),
        "wrong": Counter(name[c] for _, c in got - truth),
    }


def r4() -> None:
    for regime in ("rdfs", "owlrl"):
        for outcome, count in recover_types(regime).items():
            print(f"  {regime:6} {outcome:10} {sum(count.values()):3}  {dict(count)}")
    broken = without_types(build.build_graph())
    broken.set((CUR["exp-tokenizer"], CUR.done, Literal("no")))
    for name, g in (("no types", broken), ("types from RDFS", infer(broken, "rdfs"))):
        print(f"  wrong value, {name}: SHACL {'accepted' if build.check(g)[0] else 'detected'}")


def planted() -> list[tuple[str, str, Graph]]:
    """The small graph of experiment 04 and its schema: valid, then with one error in each copy."""
    tests = load("exp04_tests", EXP04 / "test_curriculum_ontology.py")
    out = [("", "(valid data)", tests.SMALL)]
    out += [(old, new, tests.SMALL.replace(old, new)) for old, new in tests.PLANTED_ERRORS]
    graphs = []
    for old, new, text in out:
        g = Graph().parse(data=text, format="turtle")
        g.parse(EXP04 / "ontology.ttl")
        graphs.append((old, new, g))
    return graphs


def shacl_detects(regime: str, typed: bool = True) -> list[int]:
    """Positions in planted() of the graphs that SHACL rejects after inference."""
    graphs = [g if typed else without_types(g) for _, _, g in planted()]
    return [i for i, g in enumerate(graphs) if not build.check(infer(g, regime))[0]]


def r5() -> None:
    for typed in (True, False):
        found = {regime: len(shacl_detects(regime, typed)) for regime in REGIMES}
        print(f"  SHACL after inference, {'with' if typed else 'without'} types: {found}")
    for old, new, g in planted():
        print(f"  {old or '-'}  ->  {new or '(deleted)'}")
        print(f"    SHACL: {'accepted' if build.check(g)[0] else 'detected'}")
        for regime in ("owlrl", "owlrl+axioms"):
            found = contradictions(infer(g, regime))
            print(f"    {regime}: {found[0] if found else 'accepted'}")
        closed = infer(g, "owlrl+axioms")
        if skipped := skipped_by_owlrl(closed):
            print(f"    OWL RL, but not in owlrl: {skipped[0]}")
        if added := types(closed) - types(g):
            print(f"    inferred types: {sorted((str(s), str(c)) for s, c in added)}")
        results = set(closed.subject_objects(CUR.hasResult)) - set(g.subject_objects(CUR.hasResult))
        if results:
            print(f"    inferred results: {sorted((str(s), str(o)) for s, o in results)}")


READY_HYBRID = """
PREFIX : <https://example.org/ai-lab/curriculum#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?step ?experiment WHERE {
  ?exp :core true ; :done false ; :pathStep ?step ; :position ?position ; rdfs:label ?experiment .
  FILTER NOT EXISTS {
    ?exp :needs ?concept .
    FILTER NOT EXISTS { ?exp :covers ?concept }
    FILTER NOT EXISTS { ?concept a :CoveredConcept }
  }
} ORDER BY ?step ?position"""


def r6() -> None:
    base, g = curriculum("none"), curriculum("owlrl+axioms")
    covered = sorted(str(g.value(c, RDFS.label)) for c in g.subjects(RDF.type, CUR.CoveredConcept))
    print(f"  covered concepts, derived by OWL: {covered}")
    hybrid = answer_text(g, READY_HYBRID)
    print(f"  Q3 with OWL + NOT EXISTS: same answer = {hybrid == build.answer(base, 'q3')}")
    # Inference only adds. Q3 loses an answer when a fact is added, so OWL axioms cannot derive it.
    more = copy(base)
    more.add((CUR["exp-tokenizer"], CUR.requires, CUR.attention))
    lost = set(build.answer(base, "q3")) - set(build.answer(more, "q3"))
    print(f"  one more fact (Tokenizer requires attention) removes from Q3: {sorted(lost)}")


def synthetic(concepts: int, seed: int = 0) -> Graph:
    """Same shape as the curriculum: six levels, one or two prerequisites, one experiment each."""
    rng = random.Random(seed)
    g = Graph()
    g.parse(EXP04 / "ontology.ttl")
    phase = CUR["phase-1"]
    g.add((phase, RDF.type, CUR.Phase))
    per_level = concepts // 6
    for i in range(concepts):
        concept, exp, level = CUR[f"c{i}"], CUR[f"e{i}"], i // per_level
        g.add((concept, RDF.type, CUR.Concept))
        g.add((concept, RDFS.label, Literal(f"c{i}")))
        if level:
            first = (level - 1) * per_level
            for j in rng.sample(range(first, first + per_level), rng.choice((1, 2))):
                g.add((concept, CUR.buildsOn, CUR[f"c{j}"]))
        g.add((exp, RDF.type, CUR.Experiment))
        g.add((exp, RDFS.label, Literal(f"e{i}")))
        g.add((exp, CUR.inPhase, phase))
        g.add((exp, CUR.covers, concept))
        if level == 0:
            g.add((exp, CUR.hasResult, Literal(True)))
        for p, v in (
            (CUR.done, level == 0),
            (CUR.core, True),
            (CUR.pathStep, level),
            (CUR.position, i),
        ):
            g.add((exp, p, Literal(v)))
    return g


def timed(f, *args):
    start = time.perf_counter()
    result = f(*args)
    return result, time.perf_counter() - start


def r7(sizes: tuple[int, ...] = (30, 120, 480)) -> None:
    print("  concepts  regime         triples  infer (s)  Q3 (s)")
    for n in sizes:
        base = synthetic(n)
        for regime in REGIMES:
            g, seconds = timed(infer, base, regime)
            query = simplified("q3") if regime == "owlrl+axioms" else query_text("q3")
            _, query_seconds = timed(answer_text, g, query)
            print(f"  {n:8}  {regime:13} {len(g):8}  {seconds:9.2f}  {query_seconds:6.2f}")


PARTS = {"r1": r1, "r2": r2, "r3": r3, "r4": r4, "r5": r5, "r6": r6, "r7": r7}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=PARTS)
    args = ap.parse_args()
    for name, part in PARTS.items():
        if args.only in (None, name):
            print(f"\n{name.upper()} {part.__doc__ or ''}".rstrip())
            part()
    return 0


if __name__ == "__main__":
    sys.exit(main())
