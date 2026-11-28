// Stroke-capturing canvas for S Pen, finger and mouse.
// What is sent to the server is the STROKES (lists of points), not an image, so the server
// renders them at exactly the resolution the model expects.

export function createStrokePad(cv, { width, height, guides = [], thickness = 0.02, onStroke, onActivity } = {}) {
  const ctx = cv.getContext('2d');
  cv.width = width;
  cv.height = height;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const strokes = [];          // [[x, y], ...] per stroke
  let cur = null, last = null, drawing = false, lastPenAt = -1e9;
  const lw = (p) => Math.min(width, height) * (thickness * 0.8 + thickness * 1.0 * p);

  const pos = (e) => {
    const r = cv.getBoundingClientRect();
    return {
      x: ((e.clientX - r.left) * cv.width) / r.width,
      y: ((e.clientY - r.top) * cv.height) / r.height,
      p: e.pointerType === 'pen' ? Math.max(0.15, e.pressure) : 0.5,
    };
  };

  function background() {
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.strokeStyle = 'rgba(127,212,255,.13)';
    ctx.lineWidth = 3;
    ctx.setLineDash([18, 18]);
    for (const g of guides) {
      ctx.beginPath();
      ctx.moveTo(40, cv.height * g);
      ctx.lineTo(cv.width - 40, cv.height * g);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.strokeStyle = ctx.fillStyle = '#fff';
  }

  function redraw() {
    background();
    ctx.lineWidth = lw(0.5);
    for (const s of strokes) {
      ctx.beginPath();
      s.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      if (s.length === 1) ctx.lineTo(s[0][0] + 0.1, s[0][1]);
      ctx.stroke();
    }
  }
  background();

  // Palm rejection: while the pen has been active (touching OR hovering over the screen) in the last
  // 1.5 seconds, finger/palm touches are ignored. After that fingers work again,
  // so users can still draw with a finger when the pen is not in use.
  const penActive = () => performance.now() - lastPenAt < 1500;
  for (const t of ['pointerover', 'pointermove', 'pointerdown']) {
    cv.addEventListener(t, (e) => { if (e.pointerType === 'pen') lastPenAt = performance.now(); }, true);
  }

  cv.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'touch' && penActive()) return;
    if (drawing) return;       // ignore a second finger
    try { cv.setPointerCapture(e.pointerId); } catch {}
    drawing = e.pointerId;
    last = pos(e);
    cur = [[Math.round(last.x), Math.round(last.y)]];
    strokes.push(cur);
    ctx.lineWidth = lw(last.p);
    ctx.beginPath();
    ctx.moveTo(last.x, last.y);
    ctx.lineTo(last.x + 0.1, last.y);
    ctx.stroke();
    onActivity?.();
  });

  cv.addEventListener('pointermove', (e) => {
    if (drawing === false || e.pointerId !== drawing) return;
    const evs = e.getCoalescedEvents?.() ?? [];
    for (const ev of evs.length ? evs : [e]) {
      const p = pos(ev);
      ctx.lineWidth = lw((p.p + last.p) / 2);
      ctx.beginPath();
      ctx.moveTo(last.x, last.y);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
      const q = cur[cur.length - 1];
      if (Math.hypot(p.x - q[0], p.y - q[1]) >= 3) cur.push([Math.round(p.x), Math.round(p.y)]);
      last = p;
    }
    onStroke?.(false);
  });

  const end = (e) => {
    if (drawing === false || e.pointerId !== drawing) return;
    drawing = false;
    onStroke?.(true);
    onActivity?.();
  };
  cv.addEventListener('pointerup', end);
  cv.addEventListener('pointercancel', end);

  return {
    strokes,
    clear() { strokes.length = 0; redraw(); },
    undo() { strokes.pop(); redraw(); },
    isEmpty: () => strokes.length === 0,
  };
}
