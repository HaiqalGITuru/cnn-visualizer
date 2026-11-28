// Line icons for every shape class (used on the big screen, the 3D output labels and the tablet).
// Coordinates in a -1..1 box. Add a new icon here when you add a class in model.py.
const P = Math.PI;
const poly = (n, rot) => Array.from({ length: n + 1 }, (_, k) => [Math.cos(rot + 2 * P * k / n), Math.sin(rot + 2 * P * k / n)]);
const arc = (r, a0, a1, cx = 0, cy = 0, n = 48) =>
  Array.from({ length: n + 1 }, (_, t) => [cx + r * Math.cos(a0 + (a1 - a0) * t / n), cy + r * Math.sin(a0 + (a1 - a0) * t / n)]);

export const ICONS = {
  circle: [arc(0.85, 0, 2 * P)],
  square: [[[-0.75, -0.75], [0.75, -0.75], [0.75, 0.75], [-0.75, 0.75], [-0.75, -0.75]]],
  triangle: [poly(3, -P / 2).map(([x, y]) => [x * 0.95, y * 0.95 + 0.15])],
  rectangle: [[[-0.95, -0.5], [0.95, -0.5], [0.95, 0.5], [-0.95, 0.5], [-0.95, -0.5]]],
  right_triangle: [[[-0.75, -0.85], [-0.75, 0.75], [0.85, 0.75], [-0.75, -0.85]]],
  rhombus: [[[0, -0.95], [0.7, 0], [0, 0.95], [-0.7, 0], [0, -0.95]]],
  // diamond/gem: flat top, pointed bottom, with a crown line
  diamond: [[[-0.5, -0.6], [0.5, -0.6], [0.95, -0.15], [0, 0.85], [-0.95, -0.15], [-0.5, -0.6]],
            [[-0.95, -0.15], [0.95, -0.15]]],
  kite: [[[0, -0.95], [0.6, -0.4], [0, 0.95], [-0.6, -0.4], [0, -0.95]]],
  heart: [Array.from({ length: 61 }, (_, i) => {
    const t = 2 * P * i / 60;
    return [0.058 * 16 * Math.sin(t) ** 3,
      -0.058 * (13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)) - 0.15];
  })],
  semicircle: [[...arc(0.9, P, 2 * P, 0, 0.45, 32), [-0.9, 0.45]]],
  hexagon: [poly(6, 0).map(([x, y]) => [x * 0.9, y * 0.9])],
  star: [Array.from({ length: 6 }, (_, k) => [0.95 * Math.cos(-P / 2 + 4 * P * k / 5), 0.95 * Math.sin(-P / 2 + 4 * P * k / 5)])],
  zigzag: [[[-0.95, 0.4], [-0.55, -0.4], [-0.15, 0.4], [0.25, -0.4], [0.65, 0.4], [0.95, -0.2]]],
  moon: [[...arc(0.85, 0.75, 2 * P - 0.75), ...arc(0.62, 2 * P - 0.95, 0.95, 0.3)]],
  // cloud: three bumps on top, flat base
  cloud: [[...arc(0.3, P * 0.5, P * 1.5, -0.55, 0.1, 16), ...arc(0.42, P * 1.1, P * 1.9, -0.05, -0.15, 20),
           ...arc(0.32, P * 1.5, P * 2.5, 0.5, 0.08, 16), [-0.55, 0.4]]],
  sun: [arc(0.42, 0, 2 * P), ...Array.from({ length: 8 }, (_, k) => {
    const a = 2 * P * k / 8;
    return [[0.58 * Math.cos(a), 0.58 * Math.sin(a)], [0.92 * Math.cos(a), 0.92 * Math.sin(a)]];
  })],
  trapezoid: [[[-0.95, 0.55], [0.95, 0.55], [0.45, -0.55], [-0.45, -0.55], [-0.95, 0.55]]],
  parallelogram: [[[-0.95, 0.45], [0.45, 0.45], [0.95, -0.45], [-0.45, -0.45], [-0.95, 0.45]]],
  pentagon: [poly(5, -P / 2).map(([x, y]) => [x * 0.92, y * 0.92 + 0.08])],
  house: [[[-0.65, 0.9], [-0.65, 0], [0.65, 0], [0.65, 0.9], [-0.65, 0.9]], [[-0.85, 0.05], [0, -0.85], [0.85, 0.05]],
          [[-0.15, 0.9], [-0.15, 0.45], [0.15, 0.45], [0.15, 0.9]]],
};

// draw an icon on a 2D canvas (x, y = center; s = half size)
export function drawIcon(ctx, name, x, y, s, { color = '#fff', width = 0.09 } = {}) {
  const paths = ICONS[name];
  if (!paths) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1.5, s * width * 2);
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  for (const p of paths) {
    ctx.beginPath();
    p.forEach(([px, py], i) => (i ? ctx.lineTo(x + px * s, y + py * s) : ctx.moveTo(x + px * s, y + py * s)));
    ctx.stroke();
  }
  ctx.restore();
}

export function iconCanvas(name, size = 128, opts) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  drawIcon(c.getContext('2d'), name, size / 2, size / 2, size * 0.42, opts);
  return c;
}
