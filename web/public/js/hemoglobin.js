/** Hemoglobin as a ribbon drawing, from the measured positions in data/hemoglobin.json. */
import * as THREE from "./vendor/three.min.js";

const AROUND = 12;     // corners in a ribbon's cross-section
const STEPS = 7;       // slices for each residue
const ALPHA = [0.42, 0.005, 0.018], BETA = [0.7, 0.075, 0.075], HEME = [0.05, 0.008, 0.012], IRON = [0.75, 0.3, 0.03];   // linear colour

const at = (list, i) => new THREE.Vector3().fromArray(list, i * 3);
const curve = (a, b, c, d, t) => 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3);

export function ribbons({ chains, hemes, angstrom }) {
  const position = [], normal = [], color = [], index = [];

  chains.forEach(({ ca, o, helix }, c) => {
    const n = helix.length;
    const inside = (i) => Number(helix[Math.max(0, Math.min(n - 1, i))]);
    const spine = [], face = [];
    for (let i = 0; i < n; i++) {
      // Loops are smoothed a little. Helices keep their turns.
      const p = at(ca, i);
      if (i && i < n - 1 && !inside(i)) p.multiplyScalar(2).add(at(ca, i - 1)).add(at(ca, i + 1)).divideScalar(4);
      const f = at(o, i);
      if (i && f.dot(face[i - 1]) < 0) f.negate();
      spine.push(p);
      face.push(f);
    }
    const pick = (list, i) => list[Math.max(0, Math.min(n - 1, i))];
    const along = (list, i, t) => new THREE.Vector3(...["x", "y", "z"].map((k) => curve(pick(list, i - 1)[k], pick(list, i)[k], pick(list, i + 1)[k], pick(list, i + 2)[k], t)));
    const rows = (n - 1) * STEPS + 1;
    const first = position.length / 3;
    for (let row = 0; row < rows; row++) {
      const i = Math.min(n - 2, Math.floor(row / STEPS)), t = row / STEPS - i;
      const p = along(spine, i, t);
      const ahead = along(spine, i, t + 0.02).sub(along(spine, i, t - 0.02)).normalize();
      const wide = along(face, i, t);
      wide.addScaledVector(ahead, -wide.dot(ahead)).normalize();
      const thin = new THREE.Vector3().crossVectors(ahead, wide);
      const ease = t * t * (3 - 2 * t);
      const flat = inside(i) * (1 - ease) + inside(i + 1) * ease;
      const end = Math.min(1, Math.min(row, rows - 1 - row) / 5);
      const w = (0.55 + 0.95 * flat) * angstrom * Math.sqrt(end), h = (0.55 - 0.13 * flat) * angstrom * Math.sqrt(end);
      for (let k = 0; k < AROUND; k++) {
        const a = (k / AROUND) * 2 * Math.PI, x = Math.cos(a), y = Math.sin(a);
        position.push(...p.clone().addScaledVector(wide, x * w).addScaledVector(thin, y * h).toArray());
        normal.push(...new THREE.Vector3().addScaledVector(wide, x * h).addScaledVector(thin, y * w).normalize().toArray());
        color.push(...(c % 2 ? BETA : ALPHA));
        if (row < rows - 1) {
          const q = first + row * AROUND, next = (k + 1) % AROUND;
          index.push(q + k, q + next, q + k + AROUND, q + next, q + next + AROUND, q + k + AROUND);
        }
      }
    }
  });

  const add = (part, matrix, shade) => {
    part.applyMatrix4(matrix);
    const first = position.length / 3;
    position.push(...part.attributes.position.array);
    normal.push(...part.attributes.normal.array);
    for (let i = 0; i < part.attributes.position.count; i++) color.push(...shade);
    for (const i of part.index.array) index.push(first + i);
  };
  const up = new THREE.Vector3(0, 1, 0);
  for (const { xyz, iron, bonds } of hemes) {
    for (const [i, j] of bonds) {
      const a = at(xyz, i), b = at(xyz, j), gap = b.clone().sub(a);
      const turn = new THREE.Quaternion().setFromUnitVectors(up, gap.clone().normalize());
      add(new THREE.CylinderGeometry(0.3 * angstrom, 0.3 * angstrom, gap.length(), 7, 1, true), new THREE.Matrix4().compose(a.add(b).multiplyScalar(0.5), turn, new THREE.Vector3(1, 1, 1)), HEME);
    }
    for (let i = 0; i < xyz.length / 3; i++) add(new THREE.SphereGeometry((i === iron ? 1.15 : 0.32) * angstrom, i === iron ? 18 : 7, i === iron ? 12 : 5), new THREE.Matrix4().setPosition(at(xyz, i)), i === iron ? IRON : HEME);
  }

  const solid = new THREE.BufferGeometry();
  solid.setAttribute("position", new THREE.BufferAttribute(new Float32Array(position), 3));
  solid.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(normal), 3));
  solid.setAttribute("color", new THREE.BufferAttribute(new Float32Array(color), 3));
  solid.setIndex(index);
  return solid;
}

/** n random places on a surface, evenly by area. */
export function scatter(solid, n, random) {
  const p = solid.attributes.position.array, q = solid.attributes.normal.array, index = solid.index.array;
  const total = new Float64Array(index.length / 3);
  let sum = 0;
  for (let t = 0; t < total.length; t++) {
    const [a, b, c] = [0, 1, 2].map((k) => index[t * 3 + k] * 3);
    const [ux, uy, uz, vx, vy, vz] = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2], p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
    total[t] = sum += Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
  }
  const position = new Float32Array(n * 3), normal = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const goal = random() * sum;
    let low = 0, high = total.length - 1;
    while (low < high) { const mid = (low + high) >> 1; if (total[mid] < goal) low = mid + 1; else high = mid; }
    let u = random(), v = random();
    if (u + v > 1) { u = 1 - u; v = 1 - v; }
    const [a, b, c] = [0, 1, 2].map((k) => index[low * 3 + k] * 3);
    for (let k = 0; k < 3; k++) {
      position[i * 3 + k] = p[a + k] * (1 - u - v) + p[b + k] * u + p[c + k] * v;
      normal[i * 3 + k] = q[a + k] * (1 - u - v) + q[b + k] * u + q[c + k] * v;
    }
  }
  return { position, normal };
}
