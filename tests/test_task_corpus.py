"""Every task's template must match its hidden reference structurally.

Checks, per task under ColliderBench/tasks/: one template YAML, a reference
with the same filename under shared/<paper>/reference/, identical series
names and bin edges, an all-null template, a complete reference, and a
scoring/plot mode the evaluator supports.

Only structure is compared (counts, edges, names), so a failure never
prints reference values.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from ColliderBench.Evals import histograms

TASKS = Path(__file__).resolve().parents[1] / "ColliderBench" / "tasks"
TASK_DIRS = sorted(p.parent for p in TASKS.rglob("task.toml") if "shared" not in p.parts)

# Known corpus defects. strict=True: once fixed, the xfail turns into a
# failure so the entry gets removed.
KNOWN_INCOMPLETE_REFERENCES = {
    "secondary_tasks/validation/sus-16-046_val-Nobs": "reference values are all null",
}


def _ids(dirs):
    return [str(d.relative_to(TASKS)) for d in dirs]


def _load(task_dir: Path):
    cfg = tomllib.loads((task_dir / "task.toml").read_text())
    templates = sorted((task_dir / "template").glob("*.yaml"))
    assert len(templates) == 1, f"expected one template YAML, found {len(templates)}"
    reference = TASKS / "shared" / cfg["task"]["paper"] / "reference" / templates[0].name
    assert reference.is_file(), f"no reference named {templates[0].name}"
    return cfg, histograms.load_histogram(templates[0]), histograms.load_histogram(reference)


def test_corpus_is_discovered():
    assert len(TASK_DIRS) >= 70


@pytest.mark.parametrize("task_dir", TASK_DIRS, ids=_ids(TASK_DIRS))
def test_template_matches_reference_structure(task_dir):
    cfg, tmpl, ref = _load(task_dir)
    assert [s.name for s in tmpl.series] == [s.name for s in ref.series]
    assert len(tmpl.bins) == len(ref.bins), "template and reference bin counts differ"
    mismatched = [
        i
        for i, (a, b) in enumerate(zip(tmpl.bins, ref.bins, strict=True))
        if not histograms._same_bin(a, b)
    ]
    assert mismatched == [], "bin edges differ at these indices"
    for s in tmpl.series:
        assert len(s.values) == len(tmpl.bins)
        assert all(v is None for v in s.values), "template values must all be null"
    metrics = cfg.get("metrics", {})
    assert metrics.get("mode", "shape_norm") in {"shape", "yield", "shape_norm"}
    assert metrics.get("plot", "Events/bin") in {"Events", "Events/bin", "Events/GeV"}


@pytest.mark.parametrize(
    "task_dir",
    [
        pytest.param(
            d,
            marks=pytest.mark.xfail(strict=True, reason=KNOWN_INCOMPLETE_REFERENCES[k]),
        )
        if (k := str(d.relative_to(TASKS))) in KNOWN_INCOMPLETE_REFERENCES
        else d
        for d in TASK_DIRS
    ],
    ids=_ids(TASK_DIRS),
)
def test_reference_is_complete(task_dir):
    _cfg, _tmpl, ref = _load(task_dir)
    for s in ref.series:
        n_valid = histograms.count_valid(s.values)
        assert (n_valid, len(s.values)) == (len(ref.bins), len(ref.bins)), "missing values"
