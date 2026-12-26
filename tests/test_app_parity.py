"""The web app scores models in JavaScript. These tests hold it to the Python answer."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import BSpline

from sugar.detection import FULL, full_ada_score
from sugar.survival_ml import BINARY, NUMERIC, survival_from_risk, terms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "web" / "public" / "data"
RACES = ["Mexican American", "Other Hispanic", "Non-Hispanic White", "Non-Hispanic Black", "Other"]

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def random_people(n=200) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    flag = lambda: rng.integers(0, 2, n).astype(float)
    shared = {"age": rng.integers(20, 81, n).astype(float), "bmi": rng.uniform(14, 65, n), "male": flag(),
              "told_high_bp": flag(), "education": rng.integers(1, 5, n).astype(float),
              "income_ratio": rng.uniform(0, 5, n), "ethnicity": rng.choice(RACES, n)}
    status, smoke = rng.integers(0, 3, n), rng.integers(0, 3, n)
    survival = pd.DataFrame({**shared, "systolic_bp": rng.uniform(90, 200, n), "cholesterol": rng.uniform(90, 350, n),
                             "hdl": rng.uniform(20, 110, n), "hba1c": rng.uniform(4, 13, n),
                             "undiagnosed": status == 1, "diagnosed": status == 2, "former_smoker": smoke == 1,
                             "current_smoker": smoke == 2, "heart_or_stroke": flag(), "cancer": flag()})
    survival[["undiagnosed", "diagnosed", "former_smoker", "current_smoker"]] *= 1.0
    # Waist and BMI reach past the training range, where the splines must stay flat.
    screen = pd.DataFrame({**shared, "waist": rng.uniform(50, 200, n), "height": rng.uniform(140, 205, n),
                           "smoking": rng.integers(0, 3, n).astype(float), "family_history": flag(),
                           "gestational": flag(), "active": flag(), "leisure_active": flag()})
    survival.loc[rng.random(n) < 0.2, ["cholesterol", "income_ratio"]] = np.nan
    screen.loc[rng.random(n) < 0.2, ["waist", "education"]] = np.nan
    return survival, screen


@pytest.fixture(scope="module")
def scored():
    survival, screen = random_people()
    records = lambda d: json.loads(d.to_json(orient="records", double_precision=15))
    r = subprocess.run(["node", str(ROOT / "scripts" / "score_app_models.mjs")], capture_output=True, text=True,
                       input=json.dumps({"survival": records(survival), "detection": records(screen)}))
    assert r.returncode == 0, r.stderr
    return survival, screen, json.loads(r.stdout)


def test_survival_curves_match(scored):
    people, _, js = scored
    m = json.loads((DATA / "survival_model.json").read_text())
    x = terms(people[NUMERIC + BINARY + ["ethnicity"]], pd.Series(m["medians"]))
    risk = m["offset"] + sum(x[k] * v for k, v in m["coefficients"].items())
    np.testing.assert_allclose(js["survival"], survival_from_risk(risk, m["baseline_cumulative_hazard"]), rtol=1e-9)


def test_screening_risk_matches(scored):
    _, people, js = scored
    m = json.loads((DATA / "detection_model.json").read_text())
    assert set(m["curved"]) | set(m["linear"]) | {"ethnicity"} == set(FULL)
    score = m["intercept"] + people["ethnicity"].map(m["ethnicity"])
    for k, v in m["linear"].items():
        score += v["coef"] * people[k].fillna(v["median"])
    for k, v in m["curved"].items():
        z = (people[k].fillna(v["median"]) - v["mean"]) / v["scale"]
        z = z.clip(v["knots"][3], v["knots"][-4])
        score += BSpline(np.array(v["knots"]), np.array(v["coef"]), 3)(z)
    np.testing.assert_allclose(js["detection"], 1 / (1 + np.exp(-score)), rtol=1e-9)


def test_ada_points_match(scored):
    _, people, js = scored
    assert js["ada"] == full_ada_score(people).tolist()
