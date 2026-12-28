import { $, calm, smoothScroll, start } from "./core.js";
import { place } from "./scene.js";

const { gsap, ScrollTrigger } = window;
// With reduced motion a computer shows a still picture. On a phone or tablet the charts still play, because without them
// half of the page is missing, but they follow the finger exactly: no entrance and no gliding on after it lifts.
const still = calm && !matchMedia("(hover: none) and (pointer: coarse)").matches;
const state = { sort: 0, year: 0, draw: 0, intro: calm ? 1 : 0, spin: 0.5 };
const lean = { x: 0, y: 0 };
let radii = null;
let scene = null;
let curves = null;
let frames = null;

/** Size the canvas and lay the scenes out for this screen. */
function layout() {
  const stage = $(".stage");
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w) return false;
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const words = $(".hero__words");
  frames = { w, h, dpr, ...place(w, h, words.offsetTop + words.offsetHeight, radii) };
  scene.resize(frames, FLOOR);
  labelled = "";
  axes();
  return true;
}

const FLOOR = 0.7;

function axes() {
  const { plot, w, h } = frames;
  const svg = $("#axes");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const parts = [];
  for (const v of [1, 0.9, 0.8, 0.7]) {
    const y = plot.y + ((1 - v) / (1 - FLOOR)) * plot.h;
    parts.push(`<line x1="${plot.x}" x2="${plot.x + plot.w}" y1="${y}" y2="${y}"/><text x="${plot.x - 10}" y="${y + 5}" text-anchor="end">${v * 100}%</text>`);
  }
  for (const t of [0, 5, 10]) parts.push(`<text x="${plot.x + (t / 10) * plot.w}" y="${plot.y + plot.h + 28}" text-anchor="middle">${t === 10 ? "10 years" : t}</text>`);
  svg.innerHTML = parts.join("");
}

let labelled = "";
const TAGS = [...document.querySelectorAll(".tag")];
function labels() {
  // Placing them makes the browser measure the page, so it waits for a change.
  const now = `${state.sort} ${state.year} ${state.draw}`;
  if (now === labelled) return;
  labelled = now;
  const { plot, spots } = frames;
  const quarter = Math.min(40, Math.floor(state.year * 4 + 1e-6));
  const show = Math.max(0, Math.min(1, state.sort * 8 - 7));
  TAGS.forEach((tag, g) => {
    const alive = curves[g].estimate[quarter];
    const charted = state.draw > 0.5;
    const bx = spots[g][0] - tag.offsetWidth / 2;
    const by = spots[g][1] + 10;
    const cx = plot.x + plot.w + 14;
    const cy = plot.y + ((1 - curves[g].estimate[40]) / (1 - FLOOR)) * plot.h - 22;
    tag.style.opacity = show * Math.max(0, Math.abs(2 * state.draw - 1) * 2 - 1);
    tag.style.transform = `translate(${charted ? cx : bx}px, ${charted ? cy : by}px)`;
    tag.style.textAlign = charted ? "left" : "center";
    const text = `${Math.round(100 * alive)}% alive`;
    if (tag.lastElementChild.textContent !== text) tag.lastElementChild.textContent = text;
  });
  const year = Math.floor(state.year + 1e-6);
  $("#clock").textContent = year ? `Year ${year}` : "Exam";
  $("#clock").style.left = `${state.year * 10}%`;
  $(".clock__fill").style.transform = `scaleX(${state.year / 10})`;
  $(".clock").style.opacity = show * Math.max(0, 1 - state.draw * 3);
  $("#axes").style.opacity = Math.max(0, state.draw * 2.5 - 1.5);
}

function paint(seconds = 0) {
  scene.paint(state, lean, seconds);
  labels();
}

/** Three.js is loaded on its own so the words and the tools never wait for it. */
async function begin(results) {
  curves = results.survival[0].curves;
  try {
    const { cells, RADII } = await import("./cells.js");
    radii = RADII;
    scene = cells($("#cells"), curves);
  } catch (error) {
    console.error("The home page picture could not be drawn.", error);
    document.documentElement.classList.add("is-still");
    return;
  }
  if (still) {
    document.documentElement.classList.add("is-still");
    if (layout()) paint();
    return;
  }
  layout();
  gsap.to(state, { intro: 1, duration: 1.6, ease: "power3.out" });
  const tl = gsap.timeline({ scrollTrigger: { trigger: "#story", start: "top top", end: "bottom bottom", scrub: calm ? true : 0.6 } });
  tl.to(state, { sort: 1, duration: 1.1, ease: "none" }, 0.35)
    .to(state, { year: 10, duration: 1.15, ease: "none" }, 2.15)
    .to(state, { draw: 1, duration: 0.9, ease: "none" }, 3.45)
    .to({}, { duration: 0.35 });
  const beats = gsap.utils.toArray(".beat > div");
  beats.forEach((beat, i) => {
    if (i) gsap.fromTo(beat, { autoAlpha: 0 }, { autoAlpha: 1, ease: "none", scrollTrigger: { trigger: beat.parentNode, start: "top top", end: "top -12%", scrub: true } });
    if (i < beats.length - 1) gsap.fromTo(beat, { autoAlpha: 1 }, { autoAlpha: 0, ease: "none", immediateRender: false, scrollTrigger: { trigger: beat.parentNode, start: "bottom 112%", end: "bottom bottom", scrub: true } });
  });
  // It leans a little towards the pointer.
  if (matchMedia("(hover: hover) and (pointer: fine)").matches) {
    const to = { x: gsap.quickTo(lean, "x", { duration: 1.2, ease: "power3" }), y: gsap.quickTo(lean, "y", { duration: 1.2, ease: "power3" }) };
    addEventListener("pointermove", (e) => { to.x((0.5 - e.clientX / innerWidth) * 0.22); to.y((e.clientY / innerHeight - 0.5) * 0.22); }, { passive: true });
  }
  // The cell turns once in ninety seconds, or thirty on a phone, and stops when it is out of sight.
  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe($(".stage"));
  gsap.ticker.add((time, delta) => {
    if (!visible || !frames) return;
    state.spin += (delta / 1000) * ((2 * Math.PI) / (frames.tall ? 30 : 90));
    paint(time);
  });
}

smoothScroll();
await start({
  data: begin,
  resize() { if (scene && layout()) paint(); ScrollTrigger.refresh(); },
});
