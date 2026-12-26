/** Kaplan-Meier curves for simulated or pasted data. Everything runs in the browser. */
import { drawChart, percent } from "./chart.js";

const $ = (s) => document.querySelector(s);
const CSS = ["s-none", "s-diagnosed", "s-undiagnosed"];

/** rows: [{ time, event }]. Returns the estimate at each death, with a 95% log-log interval. */
export function kaplanMeier(rows) {
  const sorted = [...rows].sort((a, b) => a.time - b.time);
  const steps = [{ time: 0, s: 1, lo: 1, hi: 1 }];
  let atRisk = sorted.length, s = 1, sum = 0;
  for (let i = 0; i < sorted.length;) {
    const { time } = sorted[i];
    let died = 0, left = 0;
    for (; i < sorted.length && sorted[i].time === time; i++) { left++; died += sorted[i].event; }
    if (died) {
      s *= 1 - died / atRisk;
      let lo = 0, hi = 0;
      if (atRisk > died) {
        sum += died / (atRisk * (atRisk - died));
        const width = (1.959964 * Math.sqrt(sum)) / Math.log(s);
        lo = s ** Math.exp(-width);
        hi = s ** Math.exp(width);
      }
      steps.push({ time, s, lo, hi });
    }
    atRisk -= left;
  }
  return steps;
}

/** Log-rank chi-square for two or three groups. groups: arrays of { time, event }. */
export function logRank(groups) {
  const times = [...new Set(groups.flat().filter((r) => r.event).map((r) => r.time))];
  const k = groups.length - 1;
  const diff = Array(k).fill(0);
  const v = Array.from({ length: k }, () => Array(k).fill(0));
  for (const t of times) {
    const n = groups.map((g) => g.filter((r) => r.time >= t).length);
    const d = groups.map((g) => g.filter((r) => r.time === t && r.event).length);
    const N = n.reduce((a, b) => a + b), D = d.reduce((a, b) => a + b);
    if (N < 2) continue;
    const c = (D * (N - D)) / (N - 1);
    for (let i = 0; i < k; i++) {
      diff[i] += d[i] - (D * n[i]) / N;
      for (let j = 0; j < k; j++) v[i][j] += c * (n[i] / N) * (Number(i === j) - n[j] / N);
    }
  }
  if (k === 1) {
    const chi2 = diff[0] ** 2 / v[0][0];
    return { chi2, p: erfc(Math.sqrt(chi2 / 2)) };
  }
  const det = v[0][0] * v[1][1] - v[0][1] ** 2;
  const chi2 = (diff[0] ** 2 * v[1][1] - 2 * diff[0] * diff[1] * v[0][1] + diff[1] ** 2 * v[0][0]) / det;
  return { chi2, p: Math.exp(-chi2 / 2) };
}

/** Complementary error function, relative error below 1.2e-7 (Numerical Recipes). */
function erfc(x) {
  const t = 1 / (1 + x / 2);
  const c = [-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807, -1.13520398, 1.48851587, -0.82215223, 0.17087277];
  return t * Math.exp(-x * x + c.reduceRight((sum, a) => a + t * sum, 0));
}

/** Read "time,event,group" lines. A header is optional, and so is the group. */
export function parse(text) {
  const lines = text.trim().split(/\r?\n/).map((l) => l.split(/[,;\t]/).map((c) => c.trim().replace(/^"|"$/g, "")));
  if (lines.length && Number.isNaN(Number(lines[0][0]))) lines.shift();
  if (lines.length < 2) throw new Error("Add at least two rows.");
  const groups = new Map();
  lines.forEach(([time, event, group = "All"], i) => {
    const t = Number(time);
    if (time === "" || !(t >= 0)) throw new Error(`Row ${i + 1}: time must be a number, 0 or more.`);
    if (event !== "0" && event !== "1") throw new Error(`Row ${i + 1}: event must be 1 (died) or 0 (still alive).`);
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push({ time: t, event: Number(event) });
  });
  if (groups.size > 3) throw new Error("Use three groups or fewer.");
  return groups;
}

/** Draw survival and drop-out times at constant rates that give the chosen ten-year risks. */
function simulate({ size, risk, dropout }, random = Math.random) {
  const wait = (share) => (share ? (-10 * Math.log(1 - random())) / -Math.log(1 - share / 100) : Infinity);
  return Array.from({ length: size }, () => {
    const death = wait(risk), left = Math.min(wait(dropout), 10);
    return { time: Math.round(Math.min(death, left) * 1000) / 1000, event: Number(death <= left) };
  });
}

const SAMPLE = `time,event,group
1.2,1,Treated
2.8,0,Treated
4.1,1,Treated
5.5,0,Treated
6.3,0,Treated
7.0,1,Treated
8.4,0,Treated
9.1,0,Treated
0.6,1,Control
1.1,1,Control
1.9,1,Control
2.5,0,Control
3.2,1,Control
4.4,1,Control
5.8,0,Control
7.7,1,Control`;

export function kmTool({ years, survival }) {
  const box = $("#kmplot");
  const input = $("#km-data");
  input.value = SAMPLE;
  let drawn = null;
  let sample = null;
  const mode = () => box.querySelector("[name=km-mode]:checked").value;
  const number = (id) => Number($(id).value);

  function nhanes() {
    const { curves } = survival[box.querySelector("[name=km-age]:checked").value];
    return { years, unit: "Years after the exam", p: NaN, ticks: [0, 5, 10, 15],
      series: curves.map((c, i) => ({ name: c.group, css: ["s-none", "s-undiagnosed", "s-diagnosed"][i], values: c.estimate, lo: c.lo, hi: c.hi, risk: c.at_risk })) };
  }
  function own(groups, unit) {
    const all = [...groups.values()];
    const longest = Math.max(...all.flat().map((r) => r.time)) || 1;
    const grid = Array.from({ length: 401 }, (_, i) => (i / 400) * longest);
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * longest);
    const names = [...groups.keys()];
    return { years: grid, unit, ticks, p: all.length > 1 ? logRank(all).p : NaN,
      series: all.map((rows, g) => {
        const steps = kaplanMeier(rows);
        const last = Math.max(...rows.map((r) => r.time));
        const seen = grid.filter((t) => t <= last + 1e-9).map((t) => steps.findLast((s) => s.time <= t + 1e-9));
        return { name: names[g], css: CSS[g], values: seen.map((s) => s.s), lo: seen.map((s) => s.lo), hi: seen.map((s) => s.hi),
          risk: ticks.map((t) => rows.filter((r) => r.time >= t - 1e-9).length), median: steps.find((s) => s.s <= 0.5)?.time };
      }) };
  }
  function compute() {
    $("#km-error").textContent = "";
    if (mode() === "nhanes") return nhanes();
    if (mode() === "own") return own(parse(input.value), "Time");
    for (const f of ["size", "risk-a", "risk-b", "dropout"]) {
      const e = $(`#km-${f}`);
      e.style.setProperty("--at", `${(100 * (e.value - e.min)) / (e.max - e.min)}%`);
      e.closest("label").querySelector("output").textContent = e.value + (f === "size" ? "" : "%");
    }
    // The same random numbers serve every slider position, so moving one shows its effect and not a new draw.
    sample ??= Array.from({ length: 2000 }, Math.random);
    let k = 0;
    const take = (offset) => { k = offset; return () => sample[k++ % sample.length]; };
    const [size, dropout] = [number("#km-size"), number("#km-dropout")];
    return own(new Map([["Group A", simulate({ size, dropout, risk: number("#km-risk-a") }, take(0))],
      ["Group B", simulate({ size, dropout, risk: number("#km-risk-b") }, take(1000))]]), "Years");
  }
  function draw() {
    box.querySelectorAll("[data-mode]").forEach((e) => { e.hidden = e.dataset.mode !== mode(); });
    try { drawn = compute(); } catch (error) { $("#km-error").textContent = error.message; return; }
    const { series, p } = drawn;
    $("#km-score").replaceChildren(...series.map((s) => tile(s.name, percent(s.values.at(-1)), s.css)),
      ...(Number.isNaN(p) ? [] : [tile("Log-rank p", p < 0.001 ? "<0.001" : p.toFixed(3), "")]));
    drawChart($("#km-chart"), { years: drawn.years, series, unit: drawn.unit, height: innerWidth < 640 ? 250 : 320,
      label: "Kaplan-Meier curves. The table below has the number at risk." });
    const head = row("th", ["At risk", ...drawn.ticks.map((t) => String(Number(t.toFixed(1))))]);
    $("#km-risk").replaceChildren(head, ...series.map((s) => row("td", [s.name, ...s.risk.map((n) => n.toLocaleString("en-US"))])));
  }
  function row(tag, cells) {
    const tr = document.createElement("tr");
    cells.forEach((c, i) => {
      const n = document.createElement(i ? tag : "th");
      n.textContent = c;
      tr.append(n);
    });
    return tr;
  }
  function tile(name, value, css) {
    const div = document.createElement("div");
    div.className = css || "plain";
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = value;
    div.append(dt, dd);
    return div;
  }
  box.addEventListener("input", draw);
  box.addEventListener("submit", (e) => e.preventDefault());
  $("#km-new").addEventListener("click", () => { sample = null; draw(); });
  $("#km-file").addEventListener("change", async (e) => { if (e.target.files[0]) { input.value = await e.target.files[0].text(); draw(); } });
  return draw;
}
