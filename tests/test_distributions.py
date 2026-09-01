"""The reference distributions the site compares a patient against.

A percentile shown to a visitor is a claim about the population. These check the
claim is arithmetically true and that the small-subgroup guard actually fires.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DIST = ROOT / "site" / "distributions.json"

pytestmark = pytest.mark.skipif(
    not DIST.exists(), reason="run scripts/export_distributions.py first"
)


@pytest.fixture(scope="module")
def d():
    return json.loads(DIST.read_text())


def _pct_continuous(q, v):
    """Mirror of the browser's pctContinuous()."""
    q = np.asarray(q)
    if v <= q[0]:
        return 0.0
    if v >= q[-1]:
        return 100.0
    return float(np.searchsorted(q, v, side="left") / (len(q) - 1) * 100)


def _pct_discrete(values, counts, v):
    """Mirror of the browser's pctDiscrete(), mid-rank for ties."""
    values, counts = np.asarray(values), np.asarray(counts)
    total = counts.sum()
    below = counts[values < v].sum()
    at = counts[values == v].sum()
    return float((below + at / 2) / total * 100)


def test_subgroups_partition_the_cohort(d):
    named = [g for k, g in d["groups"].items() if k != "All"]
    assert sum(g["n"] for g in named) == d["groups"]["All"]["n"] == d["n_total"]


@pytest.mark.parametrize("name", ["All", "Female", "Male"])
def test_quantiles_are_monotonic_and_bounded(d, name):
    q = np.asarray(d["groups"][name]["prob"]["q"])
    assert np.all(np.diff(q) >= 0), "quantile array must be non-decreasing"
    assert 0.0 <= q[0] and q[-1] <= 1.0


@pytest.mark.parametrize("name", ["All", "Female", "Male"])
def test_the_median_lands_at_the_50th_percentile(d, name):
    """The percentile a visitor is shown has to be the real one."""
    q = d["groups"][name]["prob"]["q"]
    assert abs(_pct_continuous(q, q[len(q) // 2]) - 50) < 1.0
    for target in (10, 25, 75, 90, 99):
        v = q[int(target / 100 * (len(q) - 1))]
        assert abs(_pct_continuous(q, v) - target) < 1.5, f"{name} p{target} misplaced"


def test_hba1c_percentiles_are_exact_against_the_raw_column(d):
    """HbA1c is discrete, so the site's PMF must reproduce the real ranks."""
    from sugar.data import load_analysis
    df, _ = load_analysis()
    for name, sex in [("Female", "Female"), ("Male", "Male"), ("All", None)]:
        sub = df if sex is None else df[df.gender == sex]
        h = d["groups"][name]["hba1c"]
        truth = sub["HbA1c_level"].to_numpy()
        for v in (4.0, 5.0, 5.8, 6.5, 6.9, 9.0):
            expected = ((truth < v).sum() + (truth == v).sum() / 2) / len(truth) * 100
            assert abs(_pct_discrete(h["values"], h["counts"], v) - expected) < 1e-9


def test_a_subgroup_too_small_to_report_is_flagged(d):
    """gender='Other' has ~14 patients. Reporting a percentile from it would be
    noise dressed as a finding, so it must be marked unreliable."""
    other = d["groups"].get("Other")
    assert other is not None
    assert other["n"] < d["min_n"]
    assert other["reliable"] is False
    assert d["groups"]["Female"]["reliable"] and d["groups"]["Male"]["reliable"]
