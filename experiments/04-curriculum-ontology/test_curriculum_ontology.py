"""Tests for 04-curriculum-ontology: hand-written answers and planted errors."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("rdflib")
pytest.importorskip("pyshacl")

_spec = importlib.util.spec_from_file_location("exp04_build", Path(__file__).with_name("build.py"))
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)

PREFIXES = """
@prefix : <https://example.org/ai-lab/curriculum#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""
# a <- b <- c is a chain of concepts. Only a is covered by a finished experiment.
SMALL = (
    PREFIXES
    + """
:p a :Phase .
:a a :Concept ; rdfs:label "a" .
:b a :Concept ; rdfs:label "b" ; :buildsOn :a .
:c a :Concept ; rdfs:label "c" ; :buildsOn :b .
:x a :Concept ; rdfs:label "x" .
:ea a :Experiment ; rdfs:label "ea" ; :inPhase :p ; :done true ; :hasResult true ; :core true ;
    :pathStep 0 ; :position 0 ; :covers :a ; :produced :f1, :f2 .
:exp-graphrag a :Experiment ; rdfs:label "ec" ; :inPhase :p ; :done false ; :core true ;
    :pathStep 2 ; :position 1 ; :covers :c ; :requires :x .
:eb a :Experiment ; rdfs:label "eb" ; :inPhase :p ; :done false ; :core true ;
    :pathStep 1 ; :position 2 ; :covers :b .
:ex a :Experiment ; rdfs:label "ex" ; :inPhase :p ; :done false ; :core false ; :position 3
    ; :covers :x .
:p1 a :Paper ; rdfs:label "p1" ; :supports :eb .
:p2 a :Paper ; rdfs:label "p2" .
:f1 a :Finding ; rdfs:label "f1" .
:f2 a :Finding ; rdfs:label "f2" ; :corrects :f1 .
"""
)

# Also used by experiment 05.
PLANTED_ERRORS = [
    (":hasResult true", ":hasResult false"),  # Q7: done, but the result is empty
    (":hasResult true ;", ""),  # Q7: done, and nothing says whether there is a result
    ('rdfs:label "a" .', 'rdfs:label "a" ; :buildsOn :c .'),  # Q8: loop of three
    ('rdfs:label "x" .', 'rdfs:label "x" ; :buildsOn :x .'),  # Q8: concept that needs itself
    (":supports :eb", ":supports :b"),  # a paper that supports a concept
    (":requires :x", ":requires :typo"),  # concept that does not exist
    (":done false ; :core false", ':done "no" ; :core false'),  # wrong type
    ("; :covers :x .", "."),  # x can no longer be learned
    (":produced :f1, :f2", ":produced :f1"),  # finding without an experiment
]


@pytest.fixture
def small():
    return build.Graph().parse(data=SMALL, format="turtle")


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("q1", [(1, "eb"), (2, "ec")]),  # by step, not by position; ex is optional
        ("q2", [("b",), ("x",)]),  # b through the chain, x required directly; a is covered
        ("q3", [(1, "eb")]),
        ("q4", [("p1", "eb"), ("p2", None)]),
        ("q5", [("b", 1), ("x", 1)]),
        ("q6", [("f1", "f2")]),
        ("q9", [(2, "ec", "x")]),  # only an optional experiment covers x
    ],
)
def test_queries_give_the_expected_answer(small, question, expected):
    assert build.answer(small, question) == expected


def test_q9_compares_roadmap_order_within_a_step():
    same_step = SMALL.replace(":pathStep 1 ; :position 2", ":pathStep 2 ; :position 2")
    assert same_step != SMALL
    g = build.Graph().parse(data=same_step, format="turtle")
    assert build.answer(g, "q9") == [(2, "ec", "b"), (2, "ec", "x")]


def test_shacl_accepts_valid_data(small):
    conforms, report = build.check(small)
    assert conforms, report


@pytest.mark.parametrize(("old", "new"), PLANTED_ERRORS)
def test_shacl_detects_planted_errors(old, new):
    assert SMALL.count(old) == 1
    g = build.Graph().parse(data=SMALL.replace(old, new), format="turtle")
    assert not build.check(g)[0]


def test_real_curriculum_builds_and_is_valid():
    g = build.build_graph()
    conforms, report = build.check(g)
    assert conforms, report
    assert build.answer(g, "q1") and build.answer(g, "q2")
    assert build.answer(g, "q9") == [], "the roadmap puts an experiment before something it needs"


def test_parse_roadmap_reads_status_and_optional():
    text = (
        "## Path\n- [ ] ignored\n## Phase 1 · One\n- [x] A: x\n- [ ] B _(optional)_\n"
        "## Phase 2 · Two\n_Optional phase._ Goal\n- [ ] C\n"
    )
    got = [(i["phase"][0], i["done"], i["core"]) for i in build.parse_roadmap(text)]
    assert got == [(1, True, True), (1, False, False), (2, False, False)]


@pytest.mark.parametrize(
    ("readme", "expected"),
    [
        ("## Result\nIt works.\n## Next\n", True),
        ("## Result\n_Pending._\n## Next\n", False),
        ("## Result\n\n## Next\ntext", False),
        ("no section", False),
    ],
)
def test_has_result(readme, expected):
    assert build.has_result(readme) is expected
