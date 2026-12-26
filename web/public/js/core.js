import { drawChart, percent } from "./chart.js";
import { kmTool } from "./km.js";
import { adaPoints, survivalCurve, undiagnosedRisk } from "./models.js";

export const $ = (s) => document.querySelector(s);
const load = async (name) => {
  const r = await fetch(new URL(`../data/${name}.json`, import.meta.url));
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  return r.json();
};

function node(tag, text = "", props = {}) {
  const n = Object.assign(document.createElement(tag), props);
  if (text !== "") n.textContent = text;
  return n;
}

/** rows: [[label, ...values]]. */
function fillTable(table, columns, rows) {
  const head = node("tr");
  head.append(...columns.map((c) => node("th", c, { scope: "col" })));
  const body = rows.map(([label, ...values]) => {
    const tr = node("tr");
    tr.append(node("th", label, { scope: "row" }), ...values.map((v) => node("td", v)));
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
      f.style.setProperty("--at", `${(100 * (f.value - f.min)) / (f.max - f.min)}%`);
      const o = f.closest("label").querySelector("output");
      o.textContent = o.dataset.as ? SHOW[o.dataset.as](f.value) : f.value + (o.dataset.unit ?? "");
    }
  }
  return out;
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
    // Never a certain 0 or 100: a model cannot be that sure.
    const outOf100 = (s) => { const v = 100 * s.values.at(-1); return v < 0.5 ? "<1" : v > 99.5 ? ">99" : String(Math.round(v)); };
    const alive = outOf100(series[0]);
    const without = outOf100(series.at(-1));
    const score = (n, label, css) => {
      const box = node("div", "", { className: css });
      const dd = node("dd", n);
      dd.append(node("small", "/100"));
      box.append(node("dt", label), dd);
      return box;
    };
    $("#cox-answer").replaceChildren(score(alive, "Alive in 10 years", "s-diagnosed"),
      ...(series.length > 1 ? [score(without, "Without diabetes", "s-none")] : []));
    $("#cox-live").textContent = `${alive}/100 alive in 10 years`;
    drawChart($("#cox-chart"), { years, series, step: false, height: 300, label: "Estimated survival over ten years. The table below has the numbers." });
    fillTable($("#cox-table"), ["Alive after", "1 year", "5 years", "10 years"],
      series.map((s) => [s.name, ...[1, 5, 10].map((t) => percent(s.values[years.indexOf(t)], 1))]));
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
    $("#screen-live").textContent = `${percent(risk, 1)} risk`;
    $("#screen-text").textContent = risk >= model.cutoff ? "Risk of undiagnosed diabetes, above the blood test cut-off" : "Risk of undiagnosed diabetes, below the blood test cut-off";
    fillTable($("#screen-table"), ["Test", "Score", "Cut-off", "Blood test?"], [
      ["This model", percent(risk, 1), percent(model.cutoff, 1), risk >= model.cutoff ? "Yes" : "No"],
      ["ADA risk test", `${points} points`, "5 points", points >= 5 ? "Yes" : "No"],
    ]);
  };
  form.addEventListener("input", draw);
  form.addEventListener("submit", (e) => e.preventDefault());
  draw();
}

/** Load the data and start every working part. The home page picture gets the data first, then each change of size. */
export async function start({ data, resize }) {
  const [results, cox, detection] = await Promise.all(["results", "survival_model", "detection_model"].map(load));
  data(results);
  const charts = [survivalTool(cox), kmTool(results)];
  screeningTool(detection);
  const redraw = () => { charts.forEach((draw) => draw()); resize(); };
  let width = 0;
  new ResizeObserver(() => {
    if (document.body.clientWidth === width) return;
    width = document.body.clientWidth;
    redraw();
  }).observe(document.body);
  screens(redraw);
}

/** Three screens in one page: #home, #tool and #about. Charts are drawn when their screen opens. */
function screens(redraw) {
  const names = ["home", "tool", "about"];
  const show = () => {
    // A link within the page, such as Skip to content, is not a change of screen.
    if (document.body.dataset.screen && location.hash && !names.includes(location.hash.slice(1))) return;
    const name = names.includes(location.hash.slice(1)) ? location.hash.slice(1) : "home";
    for (const n of names) $(`#view-${n}`).hidden = n !== name;
    document.querySelectorAll(".nav nav a").forEach((a) => {
      if (a.hash === `#${name}`) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    document.body.dataset.screen = name;
    lenis?.scrollTo(0, { immediate: true, force: true });
    scrollTo(0, 0);
    redraw();
  };
  // Read from the tabs themselves, because a browser may restore the last one chosen when the page is reloaded.
  const tab = () => { for (const input of $("#tabs").elements) $(`#${input.value}`).hidden = !input.checked; };
  $("#tabs").addEventListener("change", () => { tab(); redraw(); });
  tab();
  addEventListener("hashchange", show);
  show();
}

let lenis = null;

export const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Lenis carries the scroll and GSAP owns the only animation frame loop. Touch keeps native scrolling. */
export function smoothScroll() {
  const { gsap, ScrollTrigger, Lenis } = window;
  gsap.registerPlugin(ScrollTrigger);
  if (calm) return;
  lenis = new Lenis({ autoRaf: false });
  lenis.on("scroll", ScrollTrigger.update);
  gsap.ticker.add((time) => lenis.raf(time * 1000));
  gsap.ticker.lagSmoothing(0);
}
