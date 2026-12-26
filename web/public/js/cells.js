/** The home page picture, drawn with Three.js: hemoglobin, which breaks into one point per person, among red blood cells. */
import * as THREE from "./vendor/three.min.js";
import { ribbons, scatter } from "./hemoglobin.js";
import { BLOOD, COLORS } from "./scene.js";

const PEOPLE = [40762, 1464, 6023];
export const RADII = PEOPLE.map((n) => Math.sqrt(n / PEOPLE[0]));
const TILT = 0.62;
const NEAR = 1 / 0.28;   // camera distance, in radii of the molecule
const PAPER = 0xf6f7f8;   // --color-paper

/** Half the thickness of a red blood cell at a squared radius (Evans and Fung, 1972). */
const thick = (r2) => Math.sqrt(Math.max(0, 1 - r2)) * (0.1036 + 1.0013 * r2 - 0.5614 * r2 * r2);

/** When each patch of the surface breaks off, 0 to 1. The solid and the points share it, so they part together. */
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
  // On the molecule: turned and lit with it.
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
  ${BLOOD}
  // Intact, the points are a fine grain on the surface. They take over where it breaks.
  float loose = smoothstep(leave - .16, leave, sort * 3. + (seed - .5) * .1) * smoothstep(0., .03, sort);
  // Points still on the molecule hide behind whatever is in front of them.
  float far = p.z - 1. / .28 + .012;
  float depth = -(projectionMatrix[2][2] * far + projectionMatrix[3][2]) / far;
  gl_Position = vec4(at.x / size.x * 2. - 1., 1. - at.y / size.y * 2., mix(depth, -1., smoothstep(.0, .06, s)), 1.);
  vec3 grain = mix(blood * .8, vec3(.98, .62, .6), light);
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
function people(curves, solid) {
  const n = PEOPLE.reduce((a, b) => a + b);
  const out = { home: new Float32Array(n * 3), curve: new Float32Array(n * 3), info: new Float32Array(n * 2) };
  let state = 7;
  const random = () => { state = (state * 1664525 + 1013904223) >>> 0; return state / 2 ** 32; };
  Object.assign(out, scatter(solid, n, random));
  let k = 0;
  PEOPLE.forEach((count, g) => {
    const alive = curves[g].estimate;
    for (let i = 0; i < count; i++, k++) {
      const at = k * 3;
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

/** A red blood cell: the thickness formula turned about its axis. */
function cellShape(around) {
  const profile = [];
  for (let i = 0; i <= 96; i++) {
    const t = -Math.PI / 2 + (Math.PI * i) / 96;
    const r = Math.max(0, Math.cos(t));
    profile.push(new THREE.Vector2(r, Math.sign(t) * thick(r * r)));
  }
  return new THREE.LatheGeometry(profile, around);
}

const skin = (color) => new THREE.MeshPhysicalMaterial({
  color, roughness: 0.42, clearcoat: 0.35, clearcoatRoughness: 0.35,
  sheen: 0.35, sheenRoughness: 0.45, sheenColor: new THREE.Color(0xff7a78),
});

/** Small cells drifting either side of the name, on wide windows only: place across and down the window, then depth, size and phase. */
const DRIFT = [[0.1, 0.2, -1.4, 0.13, 0.4], [0.045, 0.5, -3.2, 0.13, 2.1], [0.17, 0.41, -4.6, 0.12, 4.4],
  [0.91, 0.27, -1.8, 0.14, 1.2], [0.83, 0.42, -4.2, 0.12, 5.2], [0.965, 0.56, -3, 0.13, 3.3]];

export function cells(canvas, curves, shape) {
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
  const material = skin(0xffffff);
  material.vertexColors = true;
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
}`)
      // The far side pales, so the ribbons in front read first.
      .replace("#include <fog_fragment>", "gl_FragColor.rgb = mix(gl_FragColor.rgb, vec3(.965, .97, .98), smoothstep(3.3, 4.7, vViewPosition.z) * .62);");
  };
  const solid = ribbons(shape);
  const molecule = new THREE.Mesh(solid, material);
  scene.add(molecule);

  const small = new THREE.InstancedMesh(cellShape(48), skin(0x9c0a1e), DRIFT.length);
  small.frustumCulled = false;
  scene.add(small);

  const geometry = new THREE.BufferGeometry();
  for (const [name, data] of Object.entries(people(curves, solid))) geometry.setAttribute(name, new THREE.BufferAttribute(data, name === "info" ? 2 : 3));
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
    /** One world unit is one radius of the molecule. The view is shifted so it sits where the layout puts it. */
    resize(next, floor) {
      frame = next;
      const { w, h, dpr, A, B, plot, offsets } = frame;
      renderer.setPixelRatio(dpr);
      renderer.setSize(w, h, false);
      camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(h / 2 / A[2] / NEAR));
      camera.aspect = w / h;
      camera.near = 0.5;
      camera.far = 20;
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
      molecule.rotation.set(TILT + lean.y, state.spin, lean.x);
      molecule.updateMatrix();
      uniforms.turn.value.setFromMatrix4(molecule.matrix);
      uniforms.frameA.value.z = frame.A[2] * grown;
      molecule.scale.setScalar(grown);
      crumble.value = state.sort * 3;
      molecule.visible = crumble.value < 1;
      small.visible = molecule.visible && frame.w > 1000 && frame.w > frame.h * 1.3;
      if (small.visible) {
        const leave = Math.min(1, crumble.value);
        DRIFT.forEach(([x, y, z, size, phase], i) => {
          const deep = 1 - z / NEAR;
          const across = (x * frame.w - frame.A[0]) / frame.A[2], up = (frame.A[1] - y * frame.h) / frame.A[2];
          pose.position.set(across * deep * (1 + leave * 0.4) + Math.sin(seconds * 0.17 + phase) * 0.03, up * deep + Math.sin(seconds * 0.23 + phase * 2) * 0.05, z);
          pose.rotation.set(phase + seconds * 0.11, phase * 2 + seconds * 0.07, phase);
          pose.scale.setScalar(size * grown * (1 - leave) * state.intro);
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
