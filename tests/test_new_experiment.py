import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sandbox(tmp_path: Path) -> Path:
    for d in ("scripts", "templates"):
        shutil.copytree(ROOT / d, tmp_path / d)
    (tmp_path / "experiments" / "00-hello-lab").mkdir(parents=True)
    return tmp_path


def _run(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(root / "scripts/new-experiment"), *args], capture_output=True, text=True
    )


def test_creates_lesson_from_template(tmp_path):
    root = _sandbox(tmp_path)
    r = _run(root, "03", "kv-cache")
    assert r.returncode == 0, r.stderr
    readme = (root / "experiments/03-kv-cache/README.md").read_text()
    assert readme.startswith("# 03 · kv-cache")
    assert "__" not in readme
    for section in (
        "Objective",
        "Prerequisites",
        "Setup",
        "Result",
        "What surprised me",
        "Build on it",
    ):
        assert f"## {section}" in readme
    assert "## Proposed exercise" in readme


def test_rejects_duplicate_number_and_bad_names(tmp_path):
    root = _sandbox(tmp_path)
    assert _run(root, "00", "again").returncode == 1
    assert _run(root, "3", "x").returncode == 2
    assert _run(root, "04", "Bad Name").returncode == 2
