/** Survival chart: step or smooth lines, 95% bands, and a readout that follows the pointer or arrow keys. */

const NS = "http://www.w3.org/2000/svg";
const PAD = { top: 12, right: 48, bottom: 40, left: 52 };

function el(name, attrs = {}, parent) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  parent?.append(node);
  return node;
}

export const percent = (v, digits = 0) => `${(100 * v).toFixed(digits)}%`;

/** A time rounded to suit an axis that ends at `longest`: one decimal, or more when the whole axis is short. */
export const tidy = (t, longest) => Number(t.toFixed(Math.min(20, Math.max(1, 1 - Math.floor(Math.log10(longest / 4))))));

/** series: [{ name, css, values, lo?, hi? }], all on the same `years`. */
export function drawChart(box, { years, series, label, height = 300, step = true, unit = "Years after the exam" }) {
  const width = box.clientWidth;
  if (!width) return;
  const maxYear = years.at(-1);
  const x = (t) => PAD.left + (t / maxYear) * (width - PAD.left - PAD.right);
  const y = (v) => PAD.top + (1 - v) * (height - PAD.top - PAD.bottom);
  const path = (values, reverse = false) => {
    const points = [];
    values.forEach((v, i) => {
      if (step && i) points.push([x(years[i]), y(values[i - 1])]);
      points.push([x(years[i]), y(v)]);
    });
    if (reverse) points.reverse();
    return points.map((p) => p.map((n) => n.toFixed(1)).join(",")).join("L");
  };

  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", tabindex: 0, "aria-label": label });
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    el("line", { class: v ? "grid" : "axis", x1: PAD.left, x2: width - PAD.right, y1: y(v), y2: y(v) }, svg);
    el("text", { x: PAD.left - 8, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = percent(v);
  }
  const every = [1, 2, 5, 10].map((e) => e * 10 ** Math.floor(Math.log10(maxYear / 5))).find((e) => maxYear / e <= 5.0001);
  for (let t = 0; t <= maxYear * 1.0001; t += every) {
    el("text", { x: x(t), y: height - PAD.bottom + 18, "text-anchor": "middle" }, svg).textContent = tidy(t, maxYear).toLocaleString("en-US", { maximumFractionDigits: 20 });
  }
  el("text", { class: "unit", x: x(maxYear / 2), y: height - 4, "text-anchor": "middle" }, svg).textContent = unit;

  for (const s of series) {
    const g = el("g", { class: s.css }, svg);
    if (s.lo) el("path", { class: "area", d: `M${path(s.hi)}L${path(s.lo, true)}Z` }, g);
    el("path", { class: "line", d: `M${path(s.values)}` }, g);
  }

  // Value at the end of each line, nudged apart where two would touch.
  const ends = series.map((s) => ({ s, at: y(s.values.at(-1)) })).sort((a, b) => a.at - b.at);
  ends.forEach((e, i) => { if (i) e.at = Math.max(e.at, ends[i - 1].at + 16); });
  ends.reduceRight((below, e) => { e.at = Math.min(e.at, below); return e.at - 16; }, y(0));
  for (const e of ends) {
    el("text", { class: "end", x: width - PAD.right + 8, y: e.at + 4 }, svg).textContent = percent(e.s.values.at(-1));
  }

  const cross = el("g", { visibility: "hidden" }, svg);
  const rule = el("line", { class: "cross", y1: PAD.top, y2: height - PAD.bottom }, cross);
  const dots = series.map((s) => el("circle", { class: "dot", r: 5 }, el("g", { class: s.css }, cross)));
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  let at = -1;

  function show(i) {
    at = Math.min(Math.max(i, 0), years.length - 1);
    const px = x(years[at]);
    rule.setAttribute("x1", px);
    rule.setAttribute("x2", px);
    dots.forEach((d, k) => {
      const v = series[k].values[at];
      d.setAttribute("visibility", v === undefined ? "hidden" : "inherit");
      d.setAttribute("cx", px);
      if (v !== undefined) d.setAttribute("cy", y(v));
    });
    cross.setAttribute("visibility", "visible");
    tip.replaceChildren(`${unit === "Time" ? "Time" : "Year"} ${tidy(years[at], maxYear)}`, ...series.map((s) => {
      const row = document.createElement("div");
      const value = document.createElement("b");
      value.textContent = s.values[at] === undefined ? "ended" : percent(s.values[at], 1);
      row.append(value, ` ${s.name}`);
      return row;
    }));
    tip.hidden = false;
    tip.style.left = `${Math.max(0, Math.min(width - tip.offsetWidth, px > width / 2 ? px - tip.offsetWidth - 12 : px + 12))}px`;
    tip.style.top = `${height - PAD.bottom - tip.offsetHeight - 8}px`;
  }
  function hide() {
    cross.setAttribute("visibility", "hidden");
    tip.hidden = true;
    at = -1;
  }
  const gap = years[1] - years[0];
  const follow = (e) => {
    const t = ((e.clientX - svg.getBoundingClientRect().left - PAD.left) / (width - PAD.left - PAD.right)) * maxYear;
    show(Math.round((t - years[0]) / gap));
  };
  svg.addEventListener("pointermove", follow);
  svg.addEventListener("pointerdown", follow);
  // A finger leaves the chart as it lifts, so a tapped readout stays until the next tap elsewhere.
  svg.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") hide(); });
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (e) => {
    const move = { ArrowRight: 4, ArrowLeft: -4 }[e.key];
    if (e.key === "Escape") hide();
    if (!move) return;
    e.preventDefault();
    show(at < 0 ? 0 : at + move);
  });
  box.replaceChildren(svg, tip);
}
