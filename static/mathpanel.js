// "Math" panel on the big screen: shows the REAL computation for the neuron the animation is working on
// (actual values from the server + the model's weights & biases), so viewers can see that every cube
// is just simple multiply-and-add.
const SUB = { conv1: 'input', conv2: 'conv1', conv3: 'conv2', conv4: 'conv3' };
const NAME = { conv1: 'Convolution 1', conv2: 'Convolution 2', conv3: 'Convolution 3', conv4: 'Convolution 4' };

const f2 = (v) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(2);
const cls = (v) => (v > 0.005 ? 'pos' : v < -0.005 ? 'neg' : 'zero');

function grid(vals, label) {
  // vals: 9 numbers (null = outside the image / padding)
  const cells = vals.map((v) => (v === null ? '<i class="pad">0</i>' : `<i class="${cls(v)}">${f2(v)}</i>`)).join('');
  return `<div class="m-grid"><div class="m-cap">${label}</div><div class="m-cells">${cells}</div></div>`;
}

const line = (k, v, extra = '') => `<div class="m-line${extra}"><span>${k}</span><b>${v}</b></div>`;

export class MathPanel {
  constructor(el, meta) {
    this.el = el;
    this.meta = meta;
    this.res = null;
    this.key = null;
    this.last = 0;
    this.shapes = meta.shapes;
  }

  start(res) {
    this.res = res;
    this.key = null;
    this.el.classList.toggle('on', !!res.raw);
  }

  hide() { this.el.classList.remove('on'); }

  // called by viz whenever a neuron starts computing; the panel changes at most every ~0.9 s so it stays readable
  compute(key, k, speed = 1) {
    if (!this.res?.raw) return;
    const now = performance.now();
    if (key === this.key && now - this.last < 900 / speed) return;
    this.key = key;
    this.last = now;
    const html = key === 'input' ? this.input(k)
      : SUB[key] ? this.conv(key, k)
      : key === 'flat' ? this.flat(k)
      : key === 'fc' ? this.dense(k)
      : key === 'out' ? this.output(k) : null;
    if (html) this.el.innerHTML = html;
  }

  result() {
    if (!this.res?.raw) return;
    const z = this.res.logits;
    const ez = z.map(Math.exp), S = ez.reduce((a, b) => a + b, 0);
    const rows = this.res.top.slice(0, 3).map((t) =>
      `<div class="m-row"><span>${t.label}</span><span>z = ${f2(z[t.index])}</span><span>e<sup>z</sup> = ${ez[t.index].toFixed(1)}</span><b>${(ez[t.index] / S * 100).toFixed(1)}%</b></div>`).join('');
    this.el.innerHTML = `
      <div class="m-head">Softmax · scores become probabilities</div>
      <div class="m-formula">p = e<sup>z</sup> ÷ Σ e<sup>z</sup></div>
      ${rows}
      ${line(`Σ e<sup>z</sup> (${z.length} shapes)`, S.toFixed(1), ' total')}
      <div class="m-note">The shape with the highest probability is the answer.</div>`;
  }

  // ---------------------------------------------------------------- per stage
  input(k) {
    const X = this.res.raw.input, [, H, W] = this.shapes.input;
    // pick an inked pixel near the animated position so the numbers are not all zero
    let p = k;
    for (let d = 0; d < X.length && X[p] < 0.2; d++) p = (k + d * 37) % X.length;
    const i = Math.floor(p / W), j = p % W, vals = [];
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const y = i + dy, x = j + dx;
      vals.push(y < 0 || x < 0 || y >= H || x >= W ? null : X[y * W + x]);
    }
    return `
      <div class="m-head">Input · 32 × 32 = 1,024 numbers</div>
      <div class="m-sub">Every pixel becomes one number: 0 = empty, 1 = full ink</div>
      <div class="m-row-grids">${grid(vals, `around pixel (${i}, ${j})`)}</div>`;
  }

  conv(key, k) {
    const src = SUB[key], [, H, W] = this.shapes[key], [Cs, Hs, Ws] = this.shapes[src];
    const c = Math.floor(k / (H * W)), i = Math.floor((k % (H * W)) / W), j = k % W;
    const X = this.res.raw[src], ker = this.meta.weights[key][c], b = this.meta.bias[key][c];
    // contribution of each input channel: Σ (input × weight) over the 3×3 window
    let best = 0, bestSum = -Infinity, total = 0, bestPatch = null;
    for (let ci = 0; ci < Cs; ci++) {
      let s = 0;
      const patch = [];
      for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
        const si = 2 * i + ky - 1, sj = 2 * j + kx - 1;     // stride 2, padding 1
        if (si < 0 || sj < 0 || si >= Hs || sj >= Ws) { patch.push(null); continue; }
        const x = X[(ci * Hs + si) * Ws + sj];
        patch.push(x);
        s += x * ker[ci][ky][kx];
      }
      total += s;
      if (Math.abs(s) > bestSum) { bestSum = Math.abs(s); best = ci; bestPatch = { patch, s }; }
    }
    const z = total + b, a = Math.max(0, z);
    const many = Cs > 1;
    return `
      <div class="m-head">${NAME[key]} · filter ${c + 1} · position (${i}, ${j})</div>
      <div class="m-sub">${many ? `${Cs} channels × 9 weights = ${Cs * 9} multiplications, then summed` : '9 multiplications, then summed'}</div>
      <div class="m-row-grids">
        ${grid(bestPatch.patch, many ? `input · channel ${best + 1}` : '3×3 input')}
        <div class="m-op">×</div>
        ${grid(ker[best].flat(), 'filter weights')}
      </div>
      ${line(many ? `Σ channel ${best + 1} (largest)` : 'Σ input × weight', f2(bestPatch.s))}
      ${many ? line(`Σ other ${Cs - 1} channels`, f2(total - bestPatch.s)) : ''}
      ${line('+ bias', f2(b))}
      ${line('z', f2(z), ' total')}
      ${line('ReLU: max(0, z)', f2(a), a > 0 ? ' hot' : ' off')}`;
  }

  flat(k) {
    const [C, H, W] = this.shapes.conv4;
    const c = Math.floor(k / (H * W)), i = Math.floor((k % (H * W)) / W), j = k % W;
    const v = this.res.raw.conv4[k];
    return `
      <div class="m-head">Flatten · number ${k + 1} of 128</div>
      <div class="m-sub">No computation: the ${C} × ${H} × ${W} block is simply laid out in one row</div>
      <div class="m-formula">x<sub>${k + 1}</sub> = conv4[filter ${c + 1}][${i}][${j}]</div>
      ${line(`x<sub>${k + 1}</sub>`, f2(v), ' total')}`;
  }

  // one dense neuron: z = Σ w·x + b, showing its largest terms
  weighted(W, x, b) {
    const terms = W.map((w, m) => ({ m, w, x: x[m], p: w * x[m] }));
    const total = terms.reduce((s, t) => s + t.p, 0);
    const top = [...terms].sort((a, c) => Math.abs(c.p) - Math.abs(a.p)).slice(0, 3);
    const rest = total - top.reduce((s, t) => s + t.p, 0);
    return { total, z: total + b, top, rest, n: W.length };
  }

  terms(r, sym) {
    return r.top.map((t) => line(`${f2(t.w)} × ${sym}<sub>${t.m + 1}</sub> (${f2(t.x)})`, f2(t.p))).join('')
      + line(`other ${r.n - r.top.length} terms`, f2(r.rest));
  }

  dense(k) {
    const r = this.weighted(this.meta.weights.fc[k], this.res.raw.conv4, this.meta.bias.fc[k]);
    const a = Math.max(0, r.z);
    return `
      <div class="m-head">Dense layer · neuron ${k + 1} of 64</div>
      <div class="m-formula">z = w<sub>1</sub>x<sub>1</sub> + w<sub>2</sub>x<sub>2</sub> + … + w<sub>128</sub>x<sub>128</sub> + b</div>
      ${this.terms(r, 'x')}
      ${line('+ bias', f2(this.meta.bias.fc[k]))}
      ${line('z', f2(r.z), ' total')}
      ${line('ReLU: max(0, z)', f2(a), a > 0 ? ' hot' : ' off')}`;
  }

  output(k) {
    const r = this.weighted(this.meta.weights.out[k], this.res.raw.fc, this.meta.bias.out[k]);
    const z = this.res.logits, ez = z.map(Math.exp), S = ez.reduce((a, b) => a + b, 0);
    return `
      <div class="m-head">Output · ${this.meta.classes[k].label}</div>
      <div class="m-formula">z = Σ<sub>64</sub> w·h + b &nbsp;→&nbsp; p = e<sup>z</sup> ÷ Σ e<sup>z</sup></div>
      ${this.terms(r, 'h')}
      ${line('+ bias', f2(this.meta.bias.out[k]))}
      ${line('score z', f2(r.z), ' total')}
      ${line(`probability = e<sup>${f2(z[k])}</sup> ÷ ${S.toFixed(1)}`, `${(ez[k] / S * 100).toFixed(1)}%`, ez[k] / S > 0.5 ? ' hot' : '')}`;
  }
}
