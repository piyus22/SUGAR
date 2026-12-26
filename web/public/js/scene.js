/** Colours and layout of the point cloud. Every position is worked out from the window, so words and picture never meet. */
export const COLORS = [[0.33, 0.35, 0.42], [0.74, 0.5, 0.08], [0.76, 0.06, 0.17]];
export const BLOOD = `vec3 blood = mix(vec3(.4, .02, .09), vec3(.84, .14, .2), light);
  blood = mix(blood, vec3(.97, .66, .64), pow(light, 6.) * .8);`;

const CAPTION = 88;      // "Each fall is a death", above the groups
const LABEL = 62;        // a name and a percentage, under each group
const BUTTON = 52;

/** w, h: the window. heroEnd: where the name and tagline stop. radii: each group's radius against the largest. */
export function place(w, h, heroEnd, radii) {
  const foot = h * 0.07;
  const clock = foot + 56;
  const tall = w / h < 0.85;
  // Turned to any angle, the molecule stays within 0.95 radii above its centre and 1.09 below and to the sides.
  const below = heroEnd + 24, space = h - below;
  const cell = tall ? Math.min(w * 0.45, space / 2.1) : Math.min(w * 0.4, space / 1.45);
  const A = [w / 2, below + cell * 0.95 + (tall ? Math.max(0, space - cell * 2.04) * 0.4 : 0), cell, Math.max(tall ? 0.8 : 1, cell / 480)];

  // Groups stand on a shared line with their labels beneath. On a tall screen the largest has its own line.
  const half = 60, room = h - CAPTION - clock;
  let D, spots;
  if (tall) {
    D = Math.min(w * 0.36, (room - 2 * LABEL - 24) / (2 + 2 * radii[2]));
    const used = 2 * D + 2 * radii[2] * D + 2 * LABEL + 24;
    const first = CAPTION + (room - used) / 2 + 2 * D;
    const second = first + LABEL + 24 + 2 * radii[2] * D;
    spots = [[w / 2, first], [w * 0.74, second], [w * 0.26, second]];
  } else {
    D = Math.min(w * 0.19, (room - LABEL) / 2);
    const line = CAPTION + (room - LABEL - 2 * D) / 2 + 2 * D;
    const step = (g) => D + Math.max(radii[g] * D, half) + w * 0.05;
    spots = [[w / 2, line], [w / 2 + step(1), line], [w / 2 - step(2), line]];
  }
  const middle = spots[0][1] - D;
  const offsets = spots.map(([x, y], g) => [(x - w / 2) / D, (y - radii[g] * D - middle) / D]);

  const side = tall ? 146 : 150, left = tall ? 60 : Math.max(76, w * 0.16);
  const top = Math.max(48, h * 0.1);
  return {
    D, offsets, spots, A, B: [w / 2, middle, D, D / (tall ? 250 : 215)],
    plot: { x: left, y: top, w: w - left - Math.max(side, tall ? 0 : w * 0.16), h: h - top - foot - BUTTON - 64 },
  };
}
