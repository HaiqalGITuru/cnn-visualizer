// Step-by-step visualization of the CNN PROCESS (inspired by okdalto/conv_visualizer, rewritten in Three.js).
//
// Every neuron = one white-framed cube. For each neuron in a convolution layer, a "filter"
// (a set of small cubes the size of the 3×3 window × all input channels) detaches from the previous layer and
// flies to that neuron's position; the new neuron appears when its filter arrives. Filter cube color = weight × input
// (blue-white = positive, purple = negative), so the bright parts are what is actually being "computed".
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { STAGES } from './timeline.js';
import { iconCanvas } from './icons.js';

const CELL = 1.5;           // spacing between neurons (space & channel) in convolution layers
const BOX = 0.95;           // size of a convolution neuron cube
const POOL = 16384;         // maximum number of filter cubes flying at once
const FLIGHT = { conv1: 0.8, conv2: 0.85, conv3: 0.85, conv4: 0.95, flat: 1.0, fc: 1.0, out: 1.1 };
const LIFT = { conv1: 2.5, conv2: 3.5, conv3: 4.5, conv4: 5, flat: 6, fc: 4, out: 4 };

const GEO = [
  { name: 'input', kind: 'grid', x0: 0, title: 'Input 32×32' },
  { name: 'conv1', kind: 'grid', x0: 20, title: 'Convolution 1 · 8 filters' },
  { name: 'conv2', kind: 'grid', x0: 48, title: 'Convolution 2 · 16 filters' },
  { name: 'conv3', kind: 'grid', x0: 88, title: 'Convolution 3 · 32 filters' },
  { name: 'conv4', kind: 'grid', x0: 152, title: 'Convolution 4 · 32 filters' },
  { name: 'flat', kind: 'row', x0: 214, spacing: 0.7, box: [0.5, 0.5, 0.5], title: 'Flatten 128' },
  { name: 'fc', kind: 'row', x0: 228, spacing: 1.2, box: [0.9, 0.9, 0.9], title: 'Dense 64' },
  { name: 'out', kind: 'out', x0: 244, spacing: 6, box: [1.6, 1, 1.6], title: 'Output' },
];
const SRC = { conv1: 'input', conv2: 'conv1', conv3: 'conv2', conv4: 'conv3', flat: 'conv4', fc: 'flat', out: 'fc' };

const easeInOutCirc = (x) => (x < 0.5 ? (1 - Math.sqrt(1 - (2 * x) ** 2)) / 2 : (Math.sqrt(1 - (-2 * x + 2) ** 2) + 1) / 2);

const C_LO = new THREE.Color(0x0a1420), C_MID = new THREE.Color(0x2c7fb8), C_HI = new THREE.Color(0xf2fbff);
function actColor(v, out) {
  return v < 0.5 ? out.copy(C_LO).lerp(C_MID, v * 2) : out.copy(C_MID).lerp(C_HI, (v - 0.5) * 2);
}

function textSprite(text, { px = 56, scale = 2.2, color = '#a9bccc' } = {}) {
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  const font = `600 ${px}px "Segoe UI", system-ui, sans-serif`;
  ctx.font = font;
  c.width = Math.ceil(ctx.measureText(text).width) + 20;
  c.height = Math.ceil(px * 1.35);
  ctx.font = font;
  ctx.fillStyle = '#fff';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 10, c.height / 2);
  return spriteFrom(c, scale, color);
}

function spriteFrom(canvas, scale, color = '#ffffff') {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, color, transparent: true, depthWrite: false, depthTest: false }));
  s.renderOrder = 10;
  s.scale.set((scale * canvas.width) / canvas.height, scale, 1);
  return s;
}

export class ProcessViz {
  constructor(el, meta, { speed = 1, onStage, onAnnounce, onCompute, autoCamera = true } = {}) {
    this.meta = meta;
    this.speed = speed;
    this.onStage = onStage;
    this.onAnnounce = onAnnounce;
    this.onCompute = onCompute;   // called whenever a neuron starts computing (for the math panel)
    this.autoCamera = autoCamera;
    this.clock = new THREE.Clock();
    this.lastInteract = -1e9;
    this.flights = [];
    this.res = null;
    this.wmax = {};
    for (const [k, w] of Object.entries(meta.weights)) this.wmax[k] = Math.max(1e-6, ...w.flat(3).map(Math.abs));

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x05070a);
    this.scene.fog = new THREE.Fog(0x05070a, 160, 420);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 2000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.addEventListener('start', () => { this.lastInteract = this.clock.getElapsedTime(); });
    this.renderer.domElement.addEventListener('dblclick', () => { this.lastInteract = -1e9; });

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.composer.addPass(new UnrealBloomPass(new THREE.Vector2(256, 256), 0.6, 0.45, 0.6));
    this.composer.addPass(new OutputPass());

    this.build();
    this.setGoal(this.overview(), true);
    this.idle();

    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      if (!w || !h) return;
      this.renderer.setSize(w, h);
      this.composer.setSize(w, h);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    };
    new ResizeObserver(resize).observe(el);
    resize();
    this.renderer.setAnimationLoop(() => this.tick());
  }

  // ------------------------------------------------------------------ neuron layout
  build() {
    const { shapes } = this.meta;
    let N = 0;
    this.layers = {};
    for (const g of GEO) {
      const shape = shapes[g.name];
      const n = shape.reduce((a, b) => a * b, 1);
      this.layers[g.name] = { ...g, shape, n, off: N };
      N += n;
    }
    this.N = N;
    this.pos = new Float32Array(N * 3);
    this.size = new Float32Array(N * 3);
    this.val = new Float32Array(N);
    this.rev = new Float32Array(N);    // visibility target (0/1)
    this.cur = new Float32Array(N);    // current visibility (animated)

    for (const L of Object.values(this.layers)) {
      const { off, shape } = L;
      if (L.kind === 'grid') {
        const [C, H, W] = shape;
        for (let c = 0; c < C; c++) for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
          const k = off + (c * H + i) * W + j;   // same order as PyTorch flatten()
          this.pos.set([L.x0 + c * CELL, ((H - 1) / 2 - i) * CELL, (j - (W - 1) / 2) * CELL], k * 3);
          this.size.set([L.name === 'input' ? 0.6 : BOX, BOX, BOX], k * 3);
        }
        L.center = new THREE.Vector3(L.x0 + ((C - 1) * CELL) / 2, 0, 0);
        L.top = (H * CELL) / 2;
      } else {
        // many classes -> tighten the output row so it still fits on screen (13 classes = spacing 6)
        if (L.kind === 'out') L.spacing = Math.min(6, 80 / L.n);
        for (let k = 0; k < L.n; k++) {
          this.pos.set([L.x0, 0, (k - (L.n - 1) / 2) * L.spacing], (off + k) * 3);
          this.size.set(L.box, (off + k) * 3);
        }
        L.center = new THREE.Vector3(L.x0, 0, 0);
        L.top = L.kind === 'out' ? 14 : 2;
      }
      const t = textSprite(L.title);
      t.position.set(L.center.x, L.top + 4, 0);
      this.scene.add(t);
    }

    const geo = new THREE.BoxGeometry(1, 1, 1);
    // neuron: colored fill + white frame (back faces of a slightly larger cube, okdalto's technique)
    this.mesh = new THREE.InstancedMesh(geo, new THREE.MeshBasicMaterial({ color: 0xffffff }), this.N);
    this.mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(this.N * 3), 3);
    this.outline = new THREE.InstancedMesh(geo, new THREE.MeshBasicMaterial({
      color: 0xdff4ff, side: THREE.BackSide, transparent: true, opacity: 0.32, depthWrite: false }), this.N);
    // flying filters: glowing cubes (additive)
    this.pool = new THREE.InstancedMesh(geo, new THREE.MeshBasicMaterial({
      color: 0xffffff, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }), POOL);
    this.pool.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(POOL * 3), 3);
    for (const m of [this.mesh, this.outline, this.pool]) {
      m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      m.frustumCulled = false;
      this.scene.add(m);
    }
    this.pool.count = 0;

    // shape icon under every output neuron
    const out = this.layers.out;
    this.icons = this.meta.classes.map((c, k) => {
      const s = spriteFrom(iconCanvas(c.name, 128), Math.min(3.6, out.spacing * 0.85), '#5d6e7e');
      s.position.set(out.x0, -3.2, this.pos[(out.off + k) * 3 + 2]);
      this.scene.add(s);
      return s;
    });
  }

  // ------------------------------------------------------------------ camera per stage
  goalFor(key) {
    const L = this.layers;
    const mid = (a, b) => L[a].center.clone().lerp(L[b].center, 0.5);
    const at = {
      input: [L.input.center, 72], conv1: [mid('input', 'conv1'), 76], conv2: [mid('conv1', 'conv2'), 66],
      conv3: [mid('conv2', 'conv3'), 82], conv4: [mid('conv3', 'conv4'), 84], flat: [mid('conv4', 'flat'), 105],
      fc: [mid('flat', 'fc'), 100], out: [L.out.center.clone().add(new THREE.Vector3(-6, 3, 0)), 78], result: [L.out.center.clone().add(new THREE.Vector3(0, 4, 0)), 66],
    }[key];
    // final stages are viewed from the front-right so the dense row does not cover the output
    const dir = (key === 'out' || key === 'result' ? new THREE.Vector3(0.5, 0.32, 0.8) : new THREE.Vector3(-0.62, 0.36, 0.7)).normalize();
    // longer output row -> camera backs off a little
    const k = key === 'out' || key === 'result' ? Math.max(1, (L.out.n * L.out.spacing) / 60) : 1;
    return { target: at[0].clone(), pos: at[0].clone().addScaledVector(dir, at[1] * k) };
  }

  overview() {
    const target = new THREE.Vector3(100, -6, 0);
    return { target, pos: target.clone().add(new THREE.Vector3(-118, 66, 142)) };
  }

  setGoal(g, jump = false) {
    this.goal = g;
    if (jump) {
      this.camera.position.copy(g.pos);
      this.controls.target.copy(g.target);
    }
  }

  // ------------------------------------------------------------------ state
  idle() {
    // show the network "skeleton" (all neurons dim) when there is no drawing yet
    this.res = null;
    this.flights = [];
    this.val.fill(0.12);
    this.rev.fill(1);
    this.icons?.forEach((s) => s.material.color.set('#5d6e7e'));
    this.setGoal(this.overview());
  }

  start(res) {
    this.res = res;
    this.flights = [];
    const { layers } = res;
    for (const L of Object.values(this.layers)) this.val.set(layers[L.name], L.off);
    this.rev.fill(0);
    this.cur.fill(0);
    this.icons.forEach((s) => { s.material.color.set('#5d6e7e'); s.scale.setScalar(1); this.resetIcon(s); });
    this.stageIdx = -1;
    this.nextStage();
  }

  // true while a drawing's animation is still running (including the answer display)
  busy() {
    return !!this.res && !(this.stage?.key === 'result' && this.stageT >= this.stage.dur);
  }

  resetIcon(s) {
    const img = s.material.map.image;
    s.scale.set((3.6 * img.width) / img.height, 3.6, 1);
  }

  nextStage() {
    this.stageIdx++;
    const st = STAGES[this.stageIdx];
    if (!st) return;
    this.stage = st;
    this.stageT = 0;
    this.spawnAcc = 0;
    this.announced = false;
    this.jobs = this.makeJobs(st.key);
    this.jobPtr = 0;
    const fl = FLIGHT[st.key] || 0;
    this.spawnRate = this.jobs.length / Math.max(0.4, st.dur - fl - 0.5);
    this.setGoal(this.goalFor(st.key));
    this.onStage?.(this.stageIdx, st);
  }

  // job list per stage: target neuron indices, ordered by channel then row-column (like a sweeping filter)
  makeJobs(key) {
    if (key === 'result') return [];
    const L = this.layers[key];
    return Array.from({ length: L.n }, (_, k) => k);
  }

  spawn(key, k) {
    const L = this.layers[key];
    const tgt = L.off + k;
    this.onCompute?.(key, k);
    if (key === 'input') { this.rev[tgt] = 1; return 0; }
    const S = this.layers[SRC[key]];
    const W = this.meta.weights;
    const sp = [], col = [];
    const push = (si, w, lift = 0) => {
      const a = this.val[si];
      const q = Math.min(1, Math.abs(w) / this.wmax[key === 'flat' ? 'conv4' : key]);
      const inten = key === 'flat' ? 0.35 + 0.65 * a : q * (0.15 + 0.85 * a);
      sp.push(this.pos[si * 3], this.pos[si * 3 + 1] + lift, this.pos[si * 3 + 2]);
      if (w >= 0) col.push(0.55 * inten, 0.85 * inten, 1.0 * inten);
      else col.push(0.75 * inten, 0.3 * inten, 1.0 * inten);
    };
    if (L.kind === 'grid') {
      const [, H, Wd] = L.shape, [Cs, Hs, Ws] = S.shape;
      const c = Math.floor(k / (H * Wd)), i = Math.floor((k % (H * Wd)) / Wd), j = k % Wd;
      const ker = W[key][c];
      for (let cin = 0; cin < Cs; cin++) for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
        const si = 2 * i + ky - 1, sj = 2 * j + kx - 1;   // stride 2, padding 1 (exactly like PyTorch)
        if (si < 0 || sj < 0 || si >= Hs || sj >= Ws) continue;
        push(S.off + (cin * Hs + si) * Ws + sj, ker[cin][ky][kx]);
      }
    } else if (key === 'flat') {
      push(S.off + k, 1);
    } else {
      const row = W[key][k];  // fc: [64][128], out: [10][64]
      for (let m = 0; m < S.n; m++) push(S.off + m, row[m], 2.2);
    }
    const n = sp.length / 3;
    // the more cubes in one filter, the dimmer each cube (so they don't merge into a white blob)
    const dim = Math.min(1, 2.2 / Math.sqrt(n));
    for (let q = 0; q < col.length; q++) col[q] *= dim;
    const s0 = key === 'flat' || L.kind !== 'grid' ? [0.45, 0.45, 0.45] : [BOX * 0.85, BOX * 0.85, BOX * 0.85];
    this.flights.push({
      t0: this.time, dur: FLIGHT[key], n, sp: Float32Array.from(sp), col: Float32Array.from(col), s0,
      end: [this.pos[tgt * 3], this.pos[tgt * 3 + 1], this.pos[tgt * 3 + 2]], tgt, lift: LIFT[key],
    });
    return n;
  }

  // ------------------------------------------------------------------ loop
  tick() {
    const dtReal = Math.min(this.clock.getDelta(), 0.1);
    const now = this.clock.getElapsedTime();
    const dt = dtReal * this.speed;
    this.time = (this.time || 0) + dt;

    if (this.res && this.stage) this.advance(dt);
    this.drawNeurons(dtReal);
    this.drawFlights();

    // camera moves to the running stage by itself (unless the user just touched it)
    if (this.autoCamera && now - this.lastInteract > 8) {
      const k = 1 - Math.exp(-dtReal * 1.6);
      const sway = this.res ? 0 : Math.sin(now * 0.15) * 25;
      const want = this.goal.pos.clone().add(new THREE.Vector3(0, 0, sway));
      this.camera.position.lerp(want, k);
      this.controls.target.lerp(this.goal.target, k);
    }
    this.controls.update();
    this.composer.render();
  }

  advance(dt) {
    const st = this.stage;
    this.stageT += dt;
    // spawn new filters at the stage's pace (wait when the cube pool is full)
    this.spawnAcc += dt * this.spawnRate;
    let active = this.flights.reduce((a, f) => a + f.n, 0);
    while (this.spawnAcc >= 1 && this.jobPtr < this.jobs.length) {
      const room = POOL - active;
      if (room < 300) break;
      active += this.spawn(st.key, this.jobs[this.jobPtr++]);
      this.spawnAcc -= 1;
    }
    if (st.key === 'result' && !this.announced && this.stageT > 0.4) {
      this.announced = true;
      const best = this.res.top[0].index;
      this.icons.forEach((s, k) => {
        s.material.color.set(k === best ? '#ffffff' : '#3d4a56');
        const img = s.material.map.image, sc = k === best ? 7 : 3.6;
        s.scale.set((sc * img.width) / img.height, sc, 1);
      });
      this.onAnnounce?.(this.res);
    }
    const done = this.jobPtr >= this.jobs.length && this.flights.length === 0;
    if (done && this.stageT >= st.dur && this.stageIdx < STAGES.length - 1) this.nextStage();
  }

  drawNeurons(dt) {
    const M = this.mesh.instanceMatrix.array, O = this.outline.instanceMatrix.array;
    const C = this.mesh.instanceColor.array;
    const col = new THREE.Color();
    const k = 1 - Math.exp(-dt * 10);
    const outOff = this.layers.out.off, outN = this.layers.out.n;
    for (let i = 0; i < this.N; i++) {
      const r = (this.cur[i] += (this.rev[i] - this.cur[i]) * k);
      let sx = this.size[i * 3] * r, sy = this.size[i * 3 + 1] * r, sz = this.size[i * 3 + 2] * r;
      let y = this.pos[i * 3 + 1];
      const v = this.val[i];
      if (i >= outOff && i < outOff + outN) {   // output: bars that grow with the probability
        sy = (0.6 + v * 13) * r;
        y = sy / 2;
      }
      const o = i * 16;
      M[o] = sx; M[o + 5] = sy; M[o + 10] = sz; M[o + 15] = 1;
      M[o + 12] = this.pos[i * 3]; M[o + 13] = y; M[o + 14] = this.pos[i * 3 + 2];
      O[o] = sx * 1.16; O[o + 5] = sy * 1.08 + 0.12 * r; O[o + 10] = sz * 1.16; O[o + 15] = 1;
      O[o + 12] = M[o + 12]; O[o + 13] = y; O[o + 14] = M[o + 14];
      actColor(v, col);
      C[i * 3] = col.r; C[i * 3 + 1] = col.g; C[i * 3 + 2] = col.b;
    }
    this.mesh.instanceMatrix.needsUpdate = true;
    this.outline.instanceMatrix.needsUpdate = true;
    this.mesh.instanceColor.needsUpdate = true;
  }

  drawFlights() {
    const M = this.pool.instanceMatrix.array, C = this.pool.instanceColor.array;
    let p = 0;
    const keep = [];
    for (const f of this.flights) {
      const u = (this.time - f.t0) / f.dur;
      if (u >= 1) { this.rev[f.tgt] = 1; continue; }     // filter arrives -> target neuron appears
      keep.push(f);
      const e = easeInOutCirc(Math.max(0, u));
      const lift = Math.sin(Math.PI * u) * f.lift;
      const shrink = 1 - 0.55 * e;
      const fade = (u < 0.1 ? u / 0.1 : 1) * (1 - 0.75 * e);   // fades as it merges into the target neuron
      for (let b = 0; b < f.n && p < POOL; b++, p++) {
        const o = p * 16, s = b * 3;
        M[o] = f.s0[0] * shrink; M[o + 5] = f.s0[1] * shrink; M[o + 10] = f.s0[2] * shrink; M[o + 15] = 1;
        M[o + 12] = f.sp[s] + (f.end[0] - f.sp[s]) * e;
        M[o + 13] = f.sp[s + 1] + (f.end[1] - f.sp[s + 1]) * e + lift;
        M[o + 14] = f.sp[s + 2] + (f.end[2] - f.sp[s + 2]) * e;
        C[p * 3] = f.col[s] * fade; C[p * 3 + 1] = f.col[s + 1] * fade; C[p * 3 + 2] = f.col[s + 2] * fade;
      }
    }
    this.flights = keep;
    this.pool.count = p;
    this.pool.instanceMatrix.needsUpdate = true;
    this.pool.instanceColor.needsUpdate = true;
  }
}
