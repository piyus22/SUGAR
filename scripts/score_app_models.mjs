/** Scores people with the web app's models, for tests/test_app_parity.py. */
import fs from "node:fs";
import { adaPoints, survivalCurve, undiagnosedRisk } from "../web/public/js/models.js";

const load = (f) => JSON.parse(fs.readFileSync(new URL(`../web/public/data/${f}.json`, import.meta.url)));
const { survival, detection } = JSON.parse(fs.readFileSync(0));
const cox = load("survival_model");
const logistic = load("detection_model");
console.log(JSON.stringify({
  survival: survival.map((p) => survivalCurve(cox, p)),
  detection: detection.map((p) => undiagnosedRisk(logistic, p)),
  ada: detection.map(adaPoints),
}));
