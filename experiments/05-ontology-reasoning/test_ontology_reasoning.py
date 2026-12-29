"""Tests for 05-ontology-reasoning, on the small hand-written graph of experiment 04."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("owlrl")
pytest.importorskip("pyshacl")

_spec = importlib.util.spec_from_file_location(
    "exp05_reason", Path(__file__).with_name("reason.py")
)
reason = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reason)

CUR = reason.CUR
PLANTED = reason.planted()


@pytest.fixture
def small():
    return PLANTED[0][2]


def test_needs_follows_requires_and_chains(small):
    g = reason.infer(small, "owlrl+axioms")
    needs = {(s.split("#")[1], o.split("#")[1]) for s, o in g.subject_objects(CUR.needs)}
    assert needs == {
        ("exp-graphrag", "x"),
        ("exp-graphrag", "b"),
        ("exp-graphrag", "a"),
        ("eb", "a"),
    }


def test_covered_concepts(small):
    g = reason.infer(small, "owlrl+axioms")
    assert set(g.subjects(reason.RDF.type, CUR.CoveredConcept)) == {CUR.a}


@pytest.mark.parametrize("regime", reason.REGIMES[1:])
def test_inference_keeps_the_answers_and_the_input(small, regime):
    size = len(small)
    g = reason.infer(small, regime)
    assert len(small) == size < len(g)
    for q in reason.QUESTIONS:
        assert reason.build.answer(g, q) == reason.build.answer(small, q), q
    assert reason.build.check(g)[0]


@pytest.mark.parametrize("question", ["q2", "q3", "q5", "q9"])
def test_simplified_queries_give_the_same_answer(small, question):
    g = reason.infer(small, "owlrl+axioms")
    assert reason.answer_text(g, reason.simplified(question)) == reason.build.answer(
        small, question
    )


def test_types_are_recovered_from_domains_and_ranges():
    got = reason.recover_types("rdfs")
    assert got["recovered"] and not got["missing"] and not got["wrong"]


def test_planted_errors_that_owl_detects():
    def position(check):
        return [i for i, (_, _, g) in enumerate(PLANTED) if check(reason.infer(g, "owlrl+axioms"))]

    # 0 is the valid graph; the order is the one of PLANTED_ERRORS in experiment 04.
    assert position(reason.contradictions) == [3, 4, 5]
    assert position(reason.skipped_by_owlrl) == [1, 7]


def test_a_missing_result_is_invented_not_reported():
    g = reason.infer(PLANTED[2][2], "owlrl+axioms")
    assert not reason.contradictions(g)
    assert g.value(CUR.ea, CUR.hasResult).toPython() is True


def test_shacl_before_and_after_inference():
    everything = list(range(1, 10))
    assert reason.shacl_detects("none") == everything
    assert reason.shacl_detects("rdfs") == everything
    # 2 is the missing result, which the axioms fill in.
    assert reason.shacl_detects("owlrl+axioms") == [1, *range(3, 10)]


def test_without_types_shacl_needs_inference():
    assert reason.shacl_detects("none", typed=False) == []
    assert reason.shacl_detects("rdfs", typed=False) == list(range(1, 10))


def test_hybrid_q3(small):
    g = reason.infer(small, "owlrl+axioms")
    assert reason.answer_text(g, reason.READY_HYBRID) == reason.build.answer(small, "q3")


def test_synthetic_graph_is_valid_and_sized():
    g = reason.synthetic(12)
    assert reason.build.check(g)[0]
    assert len(set(g.subjects(CUR.covers, None))) == 12
