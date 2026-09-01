/**
 * Browser-side scoring for the SUGAR screening model.
 *
 * Replicates, exactly, the fitted scikit-learn pipeline:
 *   ColumnTransformer(
 *     num = SimpleImputer(median) -> StandardScaler(),
 *     cat = SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown="ignore"),
 *   ) -> LGBMClassifier
 *
 * Column order out of the ColumnTransformer is the numeric block followed by the
 * one-hot block in category order; that is the model's input order and must not
 * be changed. Parity against Python is asserted in tests/test_web_parity.py.
 */

/** Build the 13-length feature vector the booster expects. */
export function buildFeatures(model, patient) {
  const { numeric, categorical } = model;
  const row = [];

  numeric.cols.forEach((col, i) => {
    let v = patient[col];
    if (v === null || v === undefined || v === "" || Number.isNaN(Number(v))) {
      v = numeric.impute_median[i];           // SimpleImputer(strategy="median")
    }
    v = Number(v);
    row.push((v - numeric.mean[i]) / numeric.scale[i]);  // StandardScaler
  });

  categorical.cols.forEach((col, i) => {
    let v = patient[col];
    if (v === null || v === undefined || v === "") {
      v = categorical.impute_most_frequent[i]; // SimpleImputer(strategy="most_frequent")
    }
    const cats = categorical.categories[i];
    // handle_unknown="ignore": an unrecognised level encodes to all zeros.
    for (const c of cats) row.push(String(v) === c ? 1 : 0);
  });

  return row;
}

/** Walk one LightGBM tree to its leaf. */
function walk(node, x) {
  while (node.v === undefined) {
    const val = x[node.f];
    let goLeft;
    if (val === null || val === undefined || Number.isNaN(val)) {
      goLeft = node.dl;                        // default_left
    } else {
      goLeft = node.d === "<=" ? val <= node.t : val === node.t;
    }
    node = goLeft ? node.l : node.r;
  }
  return node.v;
}

/** Sum of tree outputs, before the link function. */
export function rawScore(model, features) {
  let s = 0;
  for (const t of model.trees) s += walk(t, features);
  return s;
}

/** P(diabetes) for one patient — the equivalent of predict_proba(...)[0][1]. */
export function predictProba(model, patient) {
  const raw = rawScore(model, buildFeatures(model, patient));
  return 1 / (1 + Math.exp(-model.sigmoid * raw));
}

/** How the estimate moves as each field is varied alone (mirrors sensitivity_to_inputs). */
export function sensitivity(model, patient, sweeps) {
  const base = predictProba(model, patient);
  const out = [];
  for (const [field, values] of Object.entries(sweeps)) {
    for (const value of values) {
      const p = predictProba(model, { ...patient, [field]: value });
      out.push({ field, value: String(value), probability: p, delta: p - base });
    }
  }
  return out;
}
