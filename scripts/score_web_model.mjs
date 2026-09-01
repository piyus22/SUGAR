/**
 * Score patients with a browser model, for parity testing.
 * Reads {"model":"model.json","patients":[...]} on stdin,
 * writes {"probabilities":[...]} on stdout.
 */
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { predictProba } from "../site/js/predict.js";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const { model: name, patients } = JSON.parse(fs.readFileSync(0, "utf8"));
const model = JSON.parse(fs.readFileSync(path.join(ROOT, "site", name), "utf8"));
process.stdout.write(JSON.stringify({ probabilities: patients.map(p => predictProba(model, p)) }));
