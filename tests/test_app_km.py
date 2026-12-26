"""The web app's Kaplan-Meier tool against scikit-survival, and the rules its pages must keep."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sksurv.compare import compare_survival
from sksurv.nonparametric import kaplan_meier_estimator

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "public"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("k", [2, 3])
def test_curves_and_log_rank_match(k):
    rng = np.random.default_rng(k)
    g = np.arange(300) % k
    # Times rounded to 0.1 years, so many people share one.
    time = np.round(np.minimum(rng.exponential(5 + 2 * g), 10), 1)
    event = (time < 10) & (rng.random(300) < 0.7)
    csv = "time,event,group\n" + "\n".join(f"{t},{int(e)},{x}" for t, e, x in zip(time, event, g))
    r = subprocess.run(["node", str(ROOT / "scripts" / "run_app_km.mjs")], capture_output=True, text=True,
                       input=json.dumps({"csv": csv}))
    assert r.returncode == 0, r.stderr
    js = json.loads(r.stdout)
    for i, curve in enumerate(js["curves"]):
        m = g == i
        t, s, ci = kaplan_meier_estimator(event[m], time[m], conf_type="log-log")
        at = np.searchsorted(t, [p["time"] for p in curve[1:]])
        np.testing.assert_allclose([p["s"] for p in curve[1:]], s[at], atol=1e-9)
        np.testing.assert_allclose([[p["lo"] for p in curve[1:]], [p["hi"] for p in curve[1:]]], ci[:, at], atol=1e-6)
    y = np.array(list(zip(event, time)), dtype=[("event", bool), ("time", float)])
    chi2, p = compare_survival(y, g)
    assert js["test"]["chi2"] == pytest.approx(chi2, rel=1e-9)
    assert js["test"]["p"] == pytest.approx(p, rel=1e-6)


def run_km(csv):
    return subprocess.run(["node", str(ROOT / "scripts" / "run_app_km.mjs")], capture_output=True, text=True,
                          input=json.dumps({"csv": csv}), timeout=20)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("csv, message", [
    ("1,1\nInfinity,0\n3,1", "Line 2: time"),          # once froze the page
    ("abc,1,A\n2,1,A\n3,0,A", "Line 1: time"),         # once dropped as if it were a header
    ("time,event\n1,1\n\nx,0", "Line 4: time"),
    ("1,1\n2,yes", "Line 2: event"),
    ("time,event,group", "at least two rows"),
])
def test_rows_that_cannot_be_read_are_named(csv, message):
    r = run_km(csv)
    assert r.returncode != 0 and message in r.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_blank_lines_and_an_uninformative_group_change_nothing():
    rows = "1.5,1,A\n2,0,A\n4,1,A\n1.5,1,B\n2.5,1,B\n3,1,B\n"
    plain, spaced, early = (run_km(c) for c in (rows, rows.replace("\n", "\n\n"), rows + "0.5,0,C\n1,0,C\n"))
    plain, spaced, early = (json.loads(r.stdout)["test"] for r in (plain, spaced, early))
    assert spaced == plain
    # Everyone in group C left before the first death, so it adds no evidence and no degree of freedom.
    assert early["p"] == pytest.approx(plain["p"])


@pytest.mark.parametrize("page", ["index.html", "404.html"])
def test_pages_obey_the_content_security_policy(page):
    """_headers allows only files from this site: no inline code or styles, and nothing loaded from elsewhere."""
    html = (WEB / page).read_text()
    assert "default-src 'self'" in (WEB / "_headers").read_text()
    assert not re.search(r"<style|\sstyle=|\son\w+=|<script(?![^>]*\ssrc=)", html)
    files = re.findall(r'<(?:script|link|img)[^>]*\s(?:src|href)="([^"]+)"', html)
    assert files
    for f in files:
        assert f.startswith("/") and (WEB / f[1:]).is_file(), f
