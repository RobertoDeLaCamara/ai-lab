"""docs/findings.md is generated from the curriculum ontology and must match it."""

import importlib.util
import re
from pathlib import Path

import pytest

pytest.importorskip("rdflib")
pytest.importorskip("pyshacl")

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("findings_page", ROOT / "scripts/findings_page.py")
assert _spec is not None and _spec.loader is not None
findings_page = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(findings_page)


@pytest.fixture(scope="module")
def page() -> str:
    return findings_page.render()


def test_committed_page_is_up_to_date(page):
    committed = (ROOT / "docs/findings.md").read_text("utf-8")
    assert committed == page, "docs/findings.md is out of date: run scripts/findings_page.py"


def test_corrected_findings_appear_only_under_their_correction(page):
    old = "cuDNN non-determinism moves accuracy by 0.044 pp on average"
    rows = [line for line in page.splitlines() if old in line]
    assert len(rows) == 1
    assert f"_Corrects: {old}_" in rows[0]
    assert rows[0].index("0.100 pp") < rows[0].index(old)


def test_explained_findings_name_their_cause_and_its_lesson(page):
    row = next(
        line for line in page.splitlines() if "embeddings stay close to their random" in line
    )
    assert "_Explained by: With embeddings shared with the output" in row
    assert "(../experiments/09-nanogpt-scaling/README.md)" in row


def test_every_link_points_to_an_existing_lesson(page):
    targets = re.findall(r"\]\(\.\./(experiments/[^)]+)\)", page)
    assert len(targets) >= 10
    for target in targets:
        assert (ROOT / target).is_file(), target
