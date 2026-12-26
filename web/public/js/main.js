import { $, calm, smoothScroll, start } from "./core.js";
import { BLOOD, COLORS, place } from "./scene.js";

const { gsap, ScrollTrigger } = window;
const PEOPLE = [40762, 1464, 6023];
const RADII = PEOPLE.map((n) => Math.sqrt(n / PEOPLE[0]));

const VERTEX = `
attribute vec3 cell; attribute vec3 normal; attribute vec3 home; attribute vec3 curve; attribute vec3 tint; attribute vec3 info;
uniform vec2 size; uniform vec4 frameA; uniform vec4 frameB; uniform vec4 frameC; uniform float sort, year, draw, spin, dpr, intro;
varying vec4 color;
mat3 turn(float a, float b) { float c = cos(a), s = sin(a), d = cos(b), t = sin(b);
  return mat3(c, s * t, -s * d, 0., d, t, s, -c * t, c * d); }
void main() {
  float seed = info.x, death = info.y;
  float s = smoothstep(0., 1., clamp(sort * 1.5 - seed * .5, 0., 1.));
  float c = smoothstep(0., 1., clamp(draw * 1.6 - curve.z * .6, 0., 1.));
  // The red cell: turned, lit from the upper left, with perspective.
  mat3 m = turn(spin, .95);
  vec3 p = m * cell; vec3 n = m * normal;
  float light = pow(clamp(dot(n, normalize(vec3(-.45, .75, .55))), 0., 1.), 1.3);
  float front = smoothstep(-.12, .3, n.z);
  float persp = 1. / (1. - p.z * .28);
  vec2 a = frameA.xy + vec2(p.x, -p.y) * persp * frameA.z * (1. + (1. - intro) * (seed * .9 + .1));
  // Three flat groups, area in proportion to the number of people.
  vec2 b = frameB.xy + home.xy * frameB.z;
  float gone = smoothstep(death, death + 1.5, year) * s;
  b += vec2(sin(seed * 40.) * 14., (.25 + seed) * size.y * .42 * gone * gone) * gone;
  // The survival curves.
  vec2 k = vec2(frameC.x + curve.x * frameC.z, frameC.y + curve.y * frameC.w);
  vec2 at = mix(mix(a, b, s), k, c);
  at.y += sin(s * 3.1416) * (seed - .5) * size.y * .22 * (1. - c);
  gl_Position = vec4(at.x / size.x * 2. - 1., 1. - at.y / size.y * 2., 0., 1.);
  ${BLOOD}
  vec3 rgb = mix(blood, tint, max(s, c));
  float alpha = mix((.22 + .78 * front) * intro, .95 * (1. - gone * gone * gone), s);
  alpha = mix(alpha, .85, c);
  color = vec4(rgb * alpha, alpha);
  float px = mix((1.5 + light * 1.1) * persp * frameA.w, info.z * frameB.w, s);
  gl_PointSize = max(1., mix(px, info.z * .95 * max(1., frameA.w), c) * dpr);
}`;
const FRAGMENT = `precision mediump float; varying vec4 color;
void main() { float r = length(gl_PointCoord - .5); float a = smoothstep(.5, .36, r); gl_FragColor = color * a; }`;

/** Where every person sits in each scene. */
function people(curves) {
  const n = PEOPLE.reduce((a, b) => a + b);
  const out = Object.fromEntries(["cell", "normal", "home", "curve", "tint", "info"].map((k) => [k, new Float32Array(n * 3)]));
  let state = 7;
  const random = () => { state = (state * 1664525 + 1013904223) >>> 0; return state / 2 ** 32; };
  const thick = (r2) => Math.sqrt(Math.max(0, 1 - r2)) * (0.1036 + 1.0013 * r2 - 0.5614 * r2 * r2);
  const order = Uint32Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  let k = 0;
  PEOPLE.forEach((count, g) => {
    const alive = curves[g].estimate;
    const radius = Math.sqrt(count / PEOPLE[0]);
    for (let i = 0; i < count; i++, k++) {
      const at = k * 3;
      // Surface of a red blood cell (Evans and Fung, 1972), evenly covered by a golden-angle spiral.
      const j = order[k];
      const r2 = (j + 0.5) / n;
      const r = Math.sqrt(r2);
      const angle = j * 2.399963;
      const side = j % 2 ? 1 : -1;
      const z = thick(r2);
      const slope = (thick(Math.min(1, (r + 0.004) ** 2)) - thick((r - 0.004) ** 2)) / 0.008;
      const long = Math.hypot(slope, 1);
      out.cell.set([r * Math.cos(angle), side * z, r * Math.sin(angle)], at);
      out.normal.set([(-slope / long) * Math.cos(angle), side / long, (-slope / long) * Math.sin(angle)], at);
      const h = Math.sqrt((i + 0.5) / count) * radius;
      // A little scatter stops the spiral from making false patterns on screen.
      const loose = 0.0048;
      out.home.set([h * Math.cos(i * 2.399963) + (random() - 0.5) * loose, h * Math.sin(i * 2.399963) + (random() - 0.5) * loose, g], at);
      // The share who have died by each year follows the weighted Kaplan-Meier estimate.
      const u = random();
      let quarter = alive.findIndex((s) => 1 - s > u);
      const death = quarter < 0 || quarter > 40 ? 99 : Math.max(0, quarter / 4 - random() * 0.25);
      const t = random();
      const step = Math.floor(t * 40);
      out.curve.set([t, 1 - alive[step] - (alive[step + 1] - alive[step]) * (t * 40 - step) + (random() - 0.5) * 0.005, t], at);
      out.tint.set(COLORS[g], at);
      out.info.set([random(), death, [1.9, 2.5, 2.1][g]], at);
    }
  });
  return { n, out };
}

function cloud(canvas, curves) {
  const gl = canvas.getContext("webgl", { alpha: true, antialias: false, powerPreference: "high-performance" });
  if (!gl) return null;
  const program = gl.createProgram();
  for (const [type, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, text);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  gl.useProgram(program);
  const { n, out } = people(curves);
  const buffers = {};
  for (const [name, data] of Object.entries(out)) {
    buffers[name] = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffers[name]);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const place = gl.getAttribLocation(program, name);
    if (place < 0) continue;
    gl.enableVertexAttribArray(place);
    gl.vertexAttribPointer(place, 3, gl.FLOAT, false, 0, 0);
  }
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const uniform = (name) => gl.getUniformLocation(program, name);
  const u = Object.fromEntries(["size", "frameA", "frameB", "frameC", "sort", "year", "draw", "spin", "dpr", "intro"].map((k) => [k, uniform(k)]));
  return { gl, n, u, home: out.home, homeBuffer: buffers.home };
}

const state = { sort: 0, year: 0, draw: 0, intro: calm ? 1 : 0, spin: 0.5 };
let scene = null;
let curves = null;
let frames = null;

/** Size the canvas and lay the scenes out for this screen. */
function layout() {
  const stage = $(".stage");
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w) return false;
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const canvas = $("#cells");
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  scene.gl.viewport(0, 0, canvas.width, canvas.height);
  const words = $(".hero__words");
  frames = { w, h, dpr, ...place(w, h, words.offsetTop + words.offsetHeight, RADII) };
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

const TAGS = [...document.querySelectorAll(".tag")];
function labels() {
  const { plot, spots } = frames;
  const quarter = Math.min(40, Math.floor(state.year * 4 + 1e-6));
  const show = Math.max(0, Math.min(1, state.sort * 3 - 2));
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

function paint() {
  const { gl, u, n } = scene;
  const { w, h, dpr, A, B, plot } = frames;
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.uniform2f(u.size, w, h);
  gl.uniform4f(u.frameA, ...A);
  gl.uniform4f(u.frameB, ...B);
  gl.uniform4f(u.frameC, plot.x, plot.y, plot.w, plot.h / (1 - FLOOR));
  for (const k of ["sort", "year", "draw", "spin", "intro"]) gl.uniform1f(u[k], state[k]);
  gl.uniform1f(u.dpr, dpr);
  gl.drawArrays(gl.POINTS, 0, n);
  labels();
}

/** The groups sit differently on wide and narrow windows, so their places are added here and not baked in. */
function spreadHomes() {
  const { gl } = scene;
  const base = scene.home;
  const moved = new Float32Array(base.length);
  const off = frames.offsets;
  for (let i = 0; i < base.length; i += 3) {
    const g = base[i + 2];
    moved[i] = base[i] + off[g][0];
    moved[i + 1] = base[i + 1] + off[g][1];
    moved[i + 2] = g;
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, scene.homeBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, moved, gl.STATIC_DRAW);
}

function begin(results) {
  curves = results.survival[0].curves;
  scene = cloud($("#cells"), curves);
  if (!scene) { document.documentElement.classList.add("is-still"); return; }
  if (layout()) spreadHomes();
  if (calm) { document.documentElement.classList.add("is-still"); return; }
  gsap.to(state, { intro: 1, duration: 1.6, ease: "power3.out" });
  const tl = gsap.timeline({ scrollTrigger: { trigger: "#story", start: "top top", end: "bottom bottom", scrub: 0.6 } });
  tl.to(state, { sort: 1, duration: 1.1, ease: "none" }, 0.35)
    .to(state, { year: 10, duration: 1.15, ease: "none" }, 2.15)
    .to(state, { draw: 1, duration: 0.9, ease: "none" }, 3.45)
    .to({}, { duration: 0.35 });
  const beats = gsap.utils.toArray(".beat > div");
  beats.forEach((beat, i) => {
    if (i) gsap.fromTo(beat, { autoAlpha: 0 }, { autoAlpha: 1, ease: "none", scrollTrigger: { trigger: beat.parentNode, start: "top top", end: "top -12%", scrub: true } });
    if (i < beats.length - 1) gsap.fromTo(beat, { autoAlpha: 1 }, { autoAlpha: 0, ease: "none", immediateRender: false, scrollTrigger: { trigger: beat.parentNode, start: "bottom 112%", end: "bottom bottom", scrub: true } });
  });
  // The cell turns once in ninety seconds and stops when it is out of sight.
  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe($(".stage"));
  gsap.ticker.add((time, delta) => {
    if (!visible || !frames) return;
    state.spin += (delta / 1000) * ((2 * Math.PI) / 90);
    paint();
  });
}

smoothScroll();
await start({
  data: begin,
  resize() { if (scene && layout()) { spreadHomes(); paint(); } ScrollTrigger.refresh(); },
});
