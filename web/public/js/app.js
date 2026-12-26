import { drawChart, percent } from "./chart.js";
import { adaPoints, survivalCurve, undiagnosedRisk } from "./models.js";

const $ = (s) => document.querySelector(s);
const load = async (name) => {
  const r = await fetch(`data/${name}.json`);
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  return r.json();
};
const CSS = { "No diabetes": "s-none", Undiagnosed: "s-undiagnosed", Diagnosed: "s-diagnosed" };
const phone = matchMedia("(max-width: 40rem)");

function node(tag, text = "", props = {}) {
  const n = Object.assign(document.createElement(tag), props);
  if (text !== "") n.textContent = text;
  return n;
}

/** rows: [[label, ...values]]. `keys` gives each row its line colour. */
function fillTable(table, columns, rows, keys = []) {
  const head = node("tr");
  head.append(...columns.map((c) => node("th", c, { scope: "col" })));
  const body = rows.map(([label, ...values], i) => {
    const tr = node("tr");
    const th = node("th", "", { scope: "row" });
    if (keys[i]) th.append(node("span", "", { className: `key ${keys[i]}` }));
    th.append(label);
    tr.append(th, ...values.map((v) => node("td", v)));
    return tr;
  });
  const thead = node("thead");
  const tbody = node("tbody");
  thead.append(head);
  tbody.append(...body);
  table.replaceChildren(thead, tbody);
}

const inches = (cm) => Math.round(cm / 2.54);
const SHOW = {
  height: (v) => `${v} cm, ${Math.floor(inches(v) / 12)}\u2032${inches(v) % 12}\u2033`,
  weight: (v) => `${v} kg, ${Math.round(v * 2.2046)} lb`,
};

/** Read a form as numbers, with blanks left undefined. */
function read(form) {
  const out = {};
  for (const f of form.elements) {
    if (!f.name) continue;
    if (f.type === "checkbox") out[f.name] = Number(f.checked);
    else if (f.value === "" || !f.checkValidity()) out[f.name] = undefined;
    else out[f.name] = Number.isNaN(Number(f.value)) ? f.value : Number(f.value);
    if (f.type === "range") {
      const o = f.closest("label").querySelector("output");
      o.textContent = o.dataset.as ? SHOW[o.dataset.as](f.value) : f.value + (o.dataset.unit ?? "");
    }
  }
  return out;
}

function survivalResults({ years, survival }) {
  const seg = $("#km-bands");
  survival.forEach((b, i) => {
    seg.append(
      node("input", "", { type: "radio", name: "band", id: `band-${i}`, value: i, checked: i === 0 }),
      node("label", b.band.replace("Age ", "").replace(" and over", " +"), { htmlFor: `band-${i}` }));
  });
  const draw = () => {
    const { band, curves } = survival[seg.querySelector(":checked").value];
    drawChart($("#km-chart"), {
      years,
      height: phone.matches ? 260 : Math.min(Math.max(innerHeight - 510, 290), 420),
      label: `Survival over 15 years by diabetes status. ${band}. The table below has the numbers.`,
      series: curves.map((c) => ({ name: c.group, css: CSS[c.group], values: c.estimate, lo: c.lo, hi: c.hi })),
    });
    const at = (c, t) => percent(c.estimate[years.indexOf(t)], 1);
    fillTable($("#km-table"), [band, "5 years", "10 years", "15 years", "Followed 10 years"],
      curves.map((c) => [c.group, at(c, 5), at(c, 10), at(c, 15), c.at_risk[2].toLocaleString("en-US")]),
      curves.map((c) => CSS[c.group]));
  };
  seg.addEventListener("change", draw);
  return draw;
}

function survivalTool(model) {
  const form = $("#cox-form");
  const years = [0, ...model.times];
  const draw = () => {
    const f = read(form);
    const person = (group) => ({
      ...f,
      undiagnosed: Number(group === "Undiagnosed"),
      diagnosed: Number(group === "Diagnosed"),
      former_smoker: Number(f.smoking === 1),
      current_smoker: Number(f.smoking === 2),
      hba1c: (group === f.group && f.hba1c) || model.hba1c_by_group[group],
    });
    const curve = (group) => [1, ...survivalCurve(model, person(group))];
    const series = [{ name: f.group === "No diabetes" ? "These answers" : "Same answers, no diabetes", css: "s-none", values: curve("No diabetes") }];
    if (f.group !== "No diabetes") series.unshift({ name: "These answers", css: "s-diagnosed", values: curve(f.group) });
    else series[0].css = "s-diagnosed";
    const alive = Math.round(100 * series[0].values.at(-1));
    const without = Math.round(100 * series.at(-1).values.at(-1));
    $("#cox-answer").textContent = `Of 100 people with these answers, about ${alive} are alive after ten years.`
      + (series.length > 1 ? ` With no diabetes and the rest unchanged, ${without}.` : "");
    $("#cox-live").textContent = `${alive} of 100 alive after ten years`;
    drawChart($("#cox-chart"), { years, series, step: false, height: 300, label: "Estimated survival over ten years. The table below has the numbers." });
    fillTable($("#cox-table"), ["Alive after", "1 year", "5 years", "10 years"],
      series.map((s) => [s.name, ...[1, 5, 10].map((t) => percent(s.values[years.indexOf(t)], 1))]),
      series.map((s) => s.css));
  };
  form.addEventListener("input", draw);
  form.addEventListener("submit", (e) => e.preventDefault());
  return draw;
}

function screeningTool(model) {
  const form = $("#screen-form");
  const draw = () => {
    const f = read(form);
    const female = f.male === 0;
    form.querySelector("[data-female]").hidden = !female;
    const bmi = f.weight / (f.height / 100) ** 2;
    const person = {
      ...f,
      bmi,
      waist: f.waist ?? model.waist_from_bmi.intercept + model.waist_from_bmi.bmi * bmi + model.waist_from_bmi.male * f.male,
      gestational: female ? f.gestational : 0,
      active: Number(f.activity !== "none"),
      leisure_active: Number(f.activity === "free"),
    };
    const risk = undiagnosedRisk(model, person);
    const points = adaPoints(person);
    $("#screen-risk").textContent = percent(risk, 1);
    $("#screen-live").textContent = `${percent(risk, 1)} chance of undiagnosed diabetes`;
    $("#screen-text").textContent = `Chance of diabetes nobody has diagnosed. The US average is ${percent(model.average_risk, 1)}.`;
    fillTable($("#screen-table"), ["Test", "Score", "Cut-off", "Blood test?"], [
      ["This model", percent(risk, 1), percent(model.cutoff, 1), risk >= model.cutoff ? "Yes" : "No"],
      ["ADA risk test", `${points} points`, "5 points", points >= 5 ? "Yes" : "No"],
    ]);
  };
  form.addEventListener("input", draw);
  form.addEventListener("submit", (e) => e.preventDefault());
  draw();
}

function modelTable({ models }) {
  const names = [...new Set(models.map((m) => m.model))];
  const get = (name, metric) => models.find((m) => m.model === name && m.metric === metric);
  const f = (v, d = 3) => v.toFixed(d);
  fillTable($("#models-table"), ["Model", "C-index", "95% interval", "AUC, 1 year", "AUC, 10 years", "Brier score", "Predicted / actual deaths"],
    names.map((n) => {
      const c = get(n, "c_index");
      return [n, f(c.estimate), `${f(c.lo)} to ${f(c.hi)}`, f(get(n, "auc_1y").estimate), f(get(n, "auc_10y").estimate),
        f(get(n, "integrated_brier").estimate, 4), f(get(n, "expected_over_observed").estimate, 2)];
    }));
  $("#models-table").tBodies[0].rows[names.indexOf("Penalised Cox")].className = "is-lead";
}

function framingBars({ framing }) {
  const why = {
    "Kaplan-Meier": ["Kaplan-Meier", "Everyone counts for as long as they were followed."],
    "Drop people with short follow-up": ["Drop the short follow-ups", "Removes survivors, keeps the deaths."],
    "Count them as alive": ["Call everyone else alive", "Assumes survival nobody saw."],
  };
  const NS = "http://www.w3.org/2000/svg";
  const rows = framing.filter((r) => r.group === "Diagnosed" && r.method in why);
  $("#framing-bars").replaceChildren(...rows.map((r) => {
    const box = node("div", "", { className: r.method === "Kaplan-Meier" ? "is-right" : "" });
    const dt = node("dt", why[r.method][0]);
    dt.append(node("b", percent(r.estimate, 1)));
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("aria-hidden", "true");
    const bar = document.createElementNS(NS, "rect");
    bar.setAttribute("width", percent(r.estimate / 0.4, 1));
    bar.setAttribute("height", "20");
    svg.append(bar);
    const dd = node("dd");
    dd.append(svg, why[r.method][1]);
    box.append(dt, dd);
    return box;
  }));
}

try {
  const [results, cox, detection] = await Promise.all(["results", "survival_model", "detection_model"].map(load));
  const redraws = [survivalResults(results), survivalTool(cox)];
  screeningTool(detection);
  modelTable(results);
  framingBars(results);
  let width = 0;
  new ResizeObserver(() => {
    if (document.body.clientWidth === width) return;
    width = document.body.clientWidth;
    redraws.forEach((draw) => draw());
  }).observe(document.body);
} catch (error) {
  console.error(error);
  for (const id of ["#km-chart", "#cox-chart"]) $(id).textContent = "The data did not load. Reload the page to try again.";
}
