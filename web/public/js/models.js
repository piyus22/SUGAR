/** Scores both models in the browser. tests/test_app_parity.py checks these against Python. */

const known = (v) => v !== null && v !== undefined && !Number.isNaN(v);

/** Ten-year survival curve from the penalised Cox model. Gaps take the training median. */
export function survivalCurve(model, person) {
  const v = (name) => (known(person[name]) ? person[name] : model.medians[name]);
  const age = (v("age") - 50) / 10;
  const bmi = (v("bmi") - 28) / 10;
  const derived = {
    age_squared: age ** 2,
    bmi_squared: bmi ** 2,
    age_x_diagnosed: age * v("diagnosed"),
    age_x_current_smoker: age * v("current_smoker"),
    age_x_male: age * v("male"),
  };
  let risk = model.offset;
  for (const [name, coef] of Object.entries(model.coefficients)) {
    const x = name in derived ? derived[name]
      : name in model.medians ? v(name)
      : person.ethnicity ? Number(person.ethnicity === name) : model.ethnicity_share[name];
    risk += coef * x;
  }
  return model.baseline_cumulative_hazard.map((h) => Math.exp(-h * Math.exp(risk)));
}

/** Cubic B-spline basis at x (Cox-de Boor). Flat beyond the training range. */
function splineBasis(knots, x) {
  const degree = 3;
  const count = knots.length - degree - 1;
  const z = Math.min(Math.max(x, knots[degree]), knots[count]);
  // The knots carry on past both ends of the range, so exactly one interval holds z.
  let basis = Array.from({ length: knots.length - 1 }, (_, i) => Number(knots[i] <= z && z < knots[i + 1]));
  for (let d = 1; d <= degree; d++) {
    basis = basis.slice(0, -1).map((_, i) => {
      const left = knots[i + d] - knots[i];
      const right = knots[i + d + 1] - knots[i + 1];
      return (left ? ((z - knots[i]) / left) * basis[i] : 0)
        + (right ? ((knots[i + d + 1] - z) / right) * basis[i + 1] : 0);
    });
  }
  return basis;
}

/** Chance that someone never diagnosed has diabetes, without a blood test. */
export function undiagnosedRisk(model, person) {
  let score = model.intercept + model.ethnicity[person.ethnicity || "Not given"];
  for (const [name, m] of Object.entries(model.linear)) {
    score += m.coef * (known(person[name]) ? person[name] : m.median);
  }
  for (const [name, m] of Object.entries(model.curved)) {
    const x = ((known(person[name]) ? person[name] : m.median) - m.mean) / m.scale;
    splineBasis(m.knots, x).forEach((b, i) => { score += b * m.coef[i]; });
  }
  return 1 / (1 + Math.exp(-score));
}

/** American Diabetes Association risk test, 0 to 10 points. */
export function adaPoints(p) {
  const step = (x, cuts) => cuts.filter((c) => x >= c).length;
  return step(p.age, [40, 50, 60]) + step(p.bmi ?? 25, [25, 30, 40]) + p.male
    + (p.gestational || 0) + (p.family_history || 0) + (p.told_high_bp || 0) + (1 - p.active);
}
