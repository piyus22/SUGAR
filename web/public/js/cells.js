/** The home page picture, drawn with Three.js: a lit red blood cell that breaks into one point per person. */
import * as THREE from "./vendor/three.min.js";
import { BLOOD, COLORS } from "./scene.js";

const PEOPLE = [40762, 1464, 6023];
export const RADII = PEOPLE.map((n) => Math.sqrt(n / PEOPLE[0]));
const TILT = 0.72, ROLL = -0.3;   // leaning back and to one side, so the dimple and the rim both show
const NEAR = 1 / 0.28;   // camera distance, in cell radii
const CLOSE = 0.5, FAR = 20;   // what the camera can see, for the depth test
const PAPER = 0xf6f7f8;   // --color-paper

/** Half the thickness of a red blood cell at a squared radius (Evans and Fung, 1972). */
const thick = (r2) => Math.sqrt(Math.max(0, 1 - r2)) * (0.1036 + 1.0013 * r2 - 0.5614 * r2 * r2);

/** When each patch of the surface breaks off, 0 to 1. The solid cell and the points share it, so they part together. */
const LIFT = `float lift(vec3 p) {
  float v = sin(p.x * 4.1 + p.z * 2.3) + sin(p.z * 5.3 - p.x * 1.7 + 1.) + sin(p.x * 9.7 + p.y * 6. + p.z * 7.9) * .6;
  return clamp(v / 5.2 + .5, 0., 1.); }`;

const VERTEX = `
attribute vec3 home; attribute vec3 curve; attribute vec2 info;
uniform vec2 size; uniform vec4 frameA; uniform vec4 frameB; uniform vec4 frameC; uniform vec2 offsets[3]; uniform vec3 tints[3];
uniform mat3 turn; uniform float sort, year, draw, dpr, intro;
varying vec4 vColor;
${LIFT}
void main() {
  float seed = info.x, death = info.y;
  int g = int(home.z + .5);
  float leave = lift(position);
  float s = smoothstep(0., 1., clamp(sort * 1.5 - leave * .5, 0., 1.));
  float c = smoothstep(0., 1., clamp(draw * 1.6 - curve.z * .6, 0., 1.));
  // On the cell: turned and lit with it.
  vec3 p = turn * position; vec3 n = turn * normal;
  float light = pow(clamp(dot(n, normalize(vec3(-.45, .75, .55))), 0., 1.), 1.3);
  float front = smoothstep(.02, .35, n.z);
  float persp = 1. / (1. - p.z * .28);
  vec2 a = frameA.xy + vec2(p.x, -p.y) * persp * frameA.z;
  // Three flat groups, area in proportion to the number of people.
  vec2 b = frameB.xy + (home.xy + offsets[g]) * frameB.z;
  float gone = smoothstep(death, death + 1.5, year) * s;
  b += vec2(sin(seed * 40.) * 14., (.25 + seed) * size.y * .42 * gone * gone) * gone;
  // The survival curves.
  vec2 k = vec2(frameC.x + curve.x * frameC.z, frameC.y + curve.y * frameC.w);
  vec2 at = mix(mix(a, b, s), k, c);
  at.y += sin(s * 3.1416) * (seed - .5) * size.y * .22 * (1. - c);
  // On the whole cell a point has the depth of its patch, a touch nearer, so the rim hides those behind it. Loose, it is in front of everything.
  float away = ${NEAR.toFixed(4)} - p.z - .05;
  float depth = ${((FAR + CLOSE) / (FAR - CLOSE)).toFixed(5)} - ${((2 * FAR * CLOSE) / (FAR - CLOSE)).toFixed(5)} / away;
  gl_Position = vec4(at.x / size.x * 2. - 1., 1. - at.y / size.y * 2., mix(depth, -.99, smoothstep(0., .03, sort)), 1.);
  ${BLOOD}
  // Intact, the points are a fine grain on the surface. They take over where it breaks.
  float loose = smoothstep(leave - .16, leave, sort * 3. + (seed - .5) * .1) * smoothstep(0., .03, sort);
  vec3 grain = mix(blood * .8, vec3(.98, .62, .6), light) * mix(.45, 1., smoothstep(.05, .72, length(position.xz)));
  vec3 rgb = mix(mix(grain, blood, loose), tints[g], max(s, c));
  float alpha = mix(mix(.26 * front, .3 + .7 * front, loose) * intro, .95 * (1. - gone * gone * gone), s);
  alpha = mix(alpha, .85, c);
  vColor = vec4(rgb * alpha, alpha);
  float dot = g == 0 ? 1.9 : g == 1 ? 2.5 : 2.1;
  float px = mix((1.3 + light * .6 + loose * .6) * persp * frameA.w, dot * frameB.w, s);
  gl_PointSize = max(1., mix(px, dot * .95 * max(1., frameA.w), c) * dpr);
}`;
const FRAGMENT = `varying vec4 vColor;
void main() { float r = length(gl_PointCoord - .5); gl_FragColor = vColor * smoothstep(.5, .36, r); }`;

/** Where every person sits in each scene. */
function people(curves) {
  const n = PEOPLE.reduce((a, b) => a + b);
  const out = { position: new Float32Array(n * 3), normal: new Float32Array(n * 3), home: new Float32Array(n * 3), curve: new Float32Array(n * 3), info: new Float32Array(n * 2) };
  let state = 7;
  const random = () => { state = (state * 1664525 + 1013904223) >>> 0; return state / 2 ** 32; };
  const order = Uint32Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  let k = 0;
  PEOPLE.forEach((count, g) => {
    const alive = curves[g].estimate;
    for (let i = 0; i < count; i++, k++) {
      const at = k * 3;
      // Evenly covered by a golden-angle spiral, half on each side.
      const j = order[k];
      const r2 = Math.min(0.9999, Math.abs(j + 0.5 + (random() - 0.5) * 600) / n);
      const r = Math.sqrt(r2);
      const angle = j * 2.399963 + ((random() - 0.5) * 0.012) / r;
      const side = j % 2 ? 1 : -1;
      const slope = (thick(Math.min(1, (r + 0.004) ** 2)) - thick((r - 0.004) ** 2)) / 0.008;
      const long = Math.hypot(slope, 1);
      out.position.set([r * Math.cos(angle), side * thick(r2), r * Math.sin(angle)], at);
      out.normal.set([(-slope / long) * Math.cos(angle), side / long, (-slope / long) * Math.sin(angle)], at);
      const h = Math.sqrt((i + 0.5) / count) * RADII[g];
      // A little scatter stops the spiral from making false patterns on screen.
      const scatter = 0.0048;
      out.home.set([h * Math.cos(i * 2.399963) + (random() - 0.5) * scatter, h * Math.sin(i * 2.399963) + (random() - 0.5) * scatter, g], at);
      // The share who have died by each year follows the weighted Kaplan-Meier estimate.
      const u = random();
      const quarter = alive.findIndex((s) => 1 - s > u);
      const death = quarter < 0 || quarter > 40 ? 99 : Math.max(0, quarter / 4 - random() * 0.25);
      const t = random();
      const step = Math.floor(t * 40);
      out.curve.set([t, 1 - alive[step] - (alive[step + 1] - alive[step]) * (t * 40 - step) + (random() - 0.5) * 0.005, t], at);
      out.info.set([random(), death], k * 2);
    }
  });
  return out;
}

/** The cell as a solid: the thickness formula turned about its axis. */
function cellShape(around) {
  const profile = [];
  for (let i = 0; i <= 96; i++) {
    const t = -Math.PI / 2 + (Math.PI * i) / 96;
    const r = Math.max(0, Math.cos(t));
    profile.push(new THREE.Vector2(r, Math.sign(t) * thick(r * r)));
  }
  const shape = new THREE.LatheGeometry(profile, around);
  // Less light reaches the dimple.
  const at = shape.attributes.position, shade = new Float32Array(at.count * 3);
  for (let i = 0; i < at.count; i++) shade.fill(0.42 + 0.58 * THREE.MathUtils.smoothstep(Math.hypot(at.getX(i), at.getZ(i)), 0.05, 0.72), i * 3, i * 3 + 3);
  shape.setAttribute("color", new THREE.BufferAttribute(shade, 3));
  return shape;
}

const skin = () => new THREE.MeshPhysicalMaterial({
  vertexColors: true,
  color: 0x9c0a1e, roughness: 0.42, clearcoat: 0.35, clearcoatRoughness: 0.35,
  sheen: 0.2, sheenRoughness: 0.45, sheenColor: new THREE.Color(0xff7a78),
});

/** Small cells drifting either side of the name on wide windows: place across and down the window, then depth, size against the window and phase. */
const DRIFT = [[0.1, 0.2, -1.4, 0.13, 0.4], [0.07, 0.5, -3.2, 0.13, 2.1], [0.17, 0.41, -4.6, 0.12, 4.4],
  [0.91, 0.27, -1.8, 0.14, 1.2], [0.83, 0.42, -4.2, 0.12, 5.2], [0.935, 0.56, -3, 0.13, 3.3]];
/** On a phone they sit in the corners around the cell instead, so the second number runs from the tagline to the foot of the screen. */
const DRIFT_TALL = [[0.13, 0.1, -1.6, 0.22, 0.4], [0.88, 0.07, -2.8, 0.2, 1.2], [0.11, 0.92, -2.8, 0.2, 2.1], [0.86, 0.9, -1.5, 0.24, 3.3]];

export function cells(canvas, curves) {
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "high-performance" });
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 1, 10);
  scene.fog = new THREE.Fog(PAPER, 1, 10);
  scene.add(new THREE.HemisphereLight(0xffeceb, 0x7a2f3c, 1.25));
  const key = new THREE.DirectionalLight(0xffffff, 3.1);
  key.position.set(-0.45, 0.75, 0.55);
  const rim = new THREE.DirectionalLight(0xffc9c2, 1.1);
  rim.position.set(0.8, 0.1, -0.35);
  scene.add(key, rim);

  const crumble = { value: 0 };
  const material = skin();
  material.side = THREE.DoubleSide;
  material.fog = false;
  material.onBeforeCompile = (shader) => {
    shader.uniforms.crumble = crumble;
    shader.vertexShader = shader.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vRest;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvRest = position;");
    shader.fragmentShader = shader.fragmentShader.replace("#include <common>", `#include <common>\nvarying vec3 vRest; uniform float crumble;\n${LIFT}`)
      .replace("#include <clipping_planes_fragment>", `#include <clipping_planes_fragment>
if (crumble > 0.) {
  float grain = fract(sin(dot(floor(vRest * 150.), vec3(12.99, 78.23, 37.72))) * 43758.55);
  if (lift(vRest) + grain * .13 <= crumble * 1.13) discard;
}`);
  };
  const cell = new THREE.Mesh(cellShape(160), material);
  scene.add(cell);

  const small = new THREE.InstancedMesh(cellShape(48), skin(), DRIFT.length);
  small.frustumCulled = false;
  scene.add(small);

  const geometry = new THREE.BufferGeometry();
  for (const [name, data] of Object.entries(people(curves))) geometry.setAttribute(name, new THREE.BufferAttribute(data, name === "info" ? 2 : 3));
  const uniforms = {
    size: { value: new THREE.Vector2() }, frameA: { value: new THREE.Vector4() }, frameB: { value: new THREE.Vector4() }, frameC: { value: new THREE.Vector4() },
    offsets: { value: COLORS.map(() => new THREE.Vector2()) }, tints: { value: COLORS.map((c) => new THREE.Vector3(...c)) },
    turn: { value: new THREE.Matrix3() }, dpr: { value: 1 }, sort: { value: 0 }, year: { value: 0 }, draw: { value: 0 }, intro: { value: 0 },
  };
  const points = new THREE.Points(geometry, new THREE.ShaderMaterial({
    uniforms, vertexShader: VERTEX, fragmentShader: FRAGMENT, transparent: true, depthWrite: false,
    blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
  }));
  points.frustumCulled = false;
  scene.add(points);

  let frame = null;
  const pose = new THREE.Object3D();
  return {
    /** One world unit is one cell radius. The view is shifted so the cell sits where the layout puts it. */
    resize(next, floor) {
      frame = next;
      const { w, h, dpr, A, B, plot, offsets } = frame;
      renderer.setPixelRatio(dpr);
      renderer.setSize(w, h, false);
      camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(h / 2 / A[2] / NEAR));
      camera.aspect = w / h;
      camera.near = CLOSE;
      camera.far = FAR;
      camera.position.z = NEAR;
      camera.setViewOffset(w, h, w / 2 - A[0], h / 2 - A[1], w, h);
      scene.fog.near = NEAR;
      scene.fog.far = NEAR + 7;
      uniforms.size.value.set(w, h);
      uniforms.frameA.value.set(...A);
      uniforms.frameB.value.set(...B);
      uniforms.frameC.value.set(plot.x, plot.y, plot.w, plot.h / (1 - floor));
      uniforms.dpr.value = dpr;
      offsets.forEach((o, g) => uniforms.offsets.value[g].set(...o));
    },
    paint(state, lean, seconds) {
      for (const k of ["sort", "year", "draw", "intro"]) uniforms[k].value = state[k];
      const grown = 0.86 + 0.14 * state.intro;
      // The cell is round, so its turning hardly shows. A phone has no pointer to lean it, so there it rocks further and faster.
      const [rock, roll] = frame.tall ? [0.16 + Math.sin(seconds * 0.7) * 0.18, Math.sin(seconds * 0.53) * 0.24] : [Math.sin(seconds * 0.31) * 0.1, Math.sin(seconds * 0.23) * 0.09];
      cell.rotation.set(TILT + lean.y + rock, state.spin, ROLL + lean.x + roll);
      cell.updateMatrix();
      uniforms.turn.value.setFromMatrix4(cell.matrix);
      uniforms.frameA.value.z = frame.A[2] * grown;
      cell.scale.setScalar(grown);
      crumble.value = state.sort * 3;
      cell.visible = crumble.value < 1;
      small.visible = cell.visible && (frame.tall || (frame.w > 760 && frame.w > frame.h * 1.3));
      if (small.visible) {
        const leave = Math.min(1, crumble.value);
        const drift = frame.tall ? DRIFT_TALL : DRIFT;
        small.count = drift.length;
        drift.forEach(([x, y, z, size, phase], i) => {
          const deep = 1 - z / NEAR;
          const across = (x * frame.w - frame.A[0]) / frame.A[2], down = frame.tall ? frame.heroEnd + y * (frame.h - frame.heroEnd) : y * frame.h, up = (frame.A[1] - down) / frame.A[2];
          pose.position.set(across * deep * (1 + leave * 0.4) + Math.sin(seconds * 0.17 + phase) * 0.03, up * deep + Math.sin(seconds * 0.23 + phase * 2) * 0.05, z);
          pose.rotation.set(phase + seconds * 0.11, phase * 2 + seconds * 0.07, phase);
          pose.scale.setScalar(size * (Math.min(frame.w * 0.36, frame.h * 0.62) / frame.A[2]) * grown * (1 - leave) * state.intro);
          pose.updateMatrix();
          small.setMatrixAt(i, pose.matrix);
        });
        small.instanceMatrix.needsUpdate = true;
      }
      renderer.render(scene, camera);
    },
    info: renderer.info,
  };
}
