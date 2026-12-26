/** Runs the web app's Kaplan-Meier code on groups from stdin, for tests/test_app_km.py. */
import fs from "node:fs";
import { kaplanMeier, logRank, parse } from "../web/public/js/km.js";

const { csv } = JSON.parse(fs.readFileSync(0));
const groups = [...parse(csv).values()];
console.log(JSON.stringify({ curves: groups.map(kaplanMeier), test: logRank(groups) }));
