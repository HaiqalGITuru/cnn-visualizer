// CNN Visualizer — Shapes (one object per drawing).
//   ?mode=draw   drawing pad (tablet)
//   ?mode=view   process animation (TV / big screen)
//   (no mode)    both (laptop)
import { createStrokePad } from './pad.js';
import { STAGES, ANNOUNCE_AT, TOTAL } from './timeline.js';
import { drawIcon, iconCanvas } from './icons.js';
import { SoundFX } from './audio.js';
import { MathPanel } from './mathpanel.js';

const MODE = new URLSearchParams(location.search).get('mode') || 'both';
document.body.classList.add('mode-' + MODE);
const CLIENT_ID = Math.random().toString(36).slice(2);
const $ = (id) => document.getElementById(id);

let CFG = {}, META = null, viz = null, sfx = null, math = null;
const state = { lastActivity: performance.now(), busyUntil: 0, demoIdx: 0 };
const speed = () => CFG.speed || 1;

// ======================================================================
//  Big screen (TV)
// ======================================================================
async function setupView() {
  const { ProcessViz } = await import('./viz.js');   // three.js is only loaded when there is a 3D view
  $('title').textContent = CFG.title || 'CNN Visualizer';
  $('subtitle').textContent = CFG.subtitle || '';
  $('cta').textContent = CFG.call_to_action || '';
  $('stage-steps').innerHTML = STAGES.slice(0, -1).map(() => '<i></i>').join('');
  math = new MathPanel($('math'), META);
  viz = new ProcessViz($('three'), META, {
    speed: speed(), onStage, onAnnounce, onCompute: (key, k) => math.compute(key, k, speed()),
  });
  setupSound();
  setInterval(attract, 1000);
}

// sound: browsers only allow audio after a click/tap, so show a button once
function setupSound() {
  if (CFG.sound === false) return;
  sfx = new SoundFX({ volume: CFG.volume ?? 0.8 });
  const btn = $('sound-btn');
  const refresh = () => { btn.hidden = !sfx.locked; };
  btn.onclick = () => sfx.unlock().then(refresh);
  window.addEventListener('pointerdown', () => sfx.locked && sfx.unlock().then(refresh));
  window.addEventListener('keydown', (e) => {
    if (sfx.locked) sfx.unlock().then(refresh);
    if (e.key.toLowerCase() === 'm') {   // M = mute / unmute
      sfx.enabled = !sfx.enabled;
      if (!sfx.enabled) sfx.stopAll(0.2);
    }
  });
  refresh();
  setTimeout(refresh, 500);
}

function onStage(i, st) {
  sfx?.stage(st.key, speed());
  document.querySelectorAll('#stage-steps i').forEach((el, k) => {
    el.className = k < i ? 'done' : k === i ? 'now' : '';
  });
  if (st.key === 'result') return;
  $('stage-title').textContent = `${i + 1} · ${st.title}`;
  $('stage-caption').textContent = st.caption;
}

function onAnnounce(res) {
  sfx?.announce();
  math?.result();
  const best = res.top[0];
  const g = $('r-icon').getContext('2d');
  g.clearRect(0, 0, 220, 220);
  drawIcon(g, best.name, 110, 110, 92, { color: '#e8f8ff', width: 0.07 });
  $('r-label').textContent = best.label;
  $('r-prob').textContent = `confidence ${(best.prob * 100).toFixed(1)}%`;
  $('r-top').innerHTML = res.top.slice(0, 3)
    .map((t) => `<li><span>${t.label}</span><span>${(t.prob * 100).toFixed(1)}%</span><span class="bar" style="width:${Math.max(1, t.prob * 100)}%"></span></li>`)
    .join('');
  document.body.classList.add('announced');
  $('stage-title').textContent = `Answer: ${best.label}`;
  $('stage-caption').textContent = res.demo ? 'An example from the dataset. Now it is your turn to draw!' : 'Thank you! Try drawing another shape.';
}

function showOnTV(res) {
  if (!viz || res.empty) return;
  document.body.classList.remove('announced');
  document.body.classList.toggle('demo', !!res.demo);
  sfx?.setLevel(res.demo ? (CFG.volume_demo ?? 0.35) : 1);   // demo is quieter
  if (CFG.math_panel !== false) math.start(res);
  viz.start(res);
  state.busyUntil = performance.now() + 4000;   // short pause after the animation before the next demo
}

async function attract() {
  const now = performance.now();
  // a demo only starts once the previous animation has REALLY finished (not a timing guess),
  // so it is never cut off when the screen renders slowly
  if (!META.demo || viz.busy() || now - state.lastActivity < (CFG.demo_after_seconds || 20) * 1000 || now < state.busyUntil) return;
  state.busyUntil = now + 60000;
  try {
    showOnTV(await (await fetch(`/api/demo?i=${state.demoIdx++}`)).json());
  } catch {
    state.busyUntil = now + 10000;
  }
}

// ======================================================================
//  Drawing pad (tablet)
// ======================================================================
function setupDraw() {
  let lastInput = performance.now(), revealTimer = null;
  const pad = createStrokePad($('pad'), {
    width: 1000, height: 1000, thickness: 0.03,
    onActivity() { lastInput = performance.now(); state.lastActivity = performance.now(); },
  });

  $('classes').innerHTML = '';
  for (const c of META.classes) {
    const span = document.createElement('span');
    span.appendChild(iconCanvas(c.name, 68, { color: '#9fb3c4' }));
    span.append(c.label);
    $('classes').appendChild(span);
  }

  const msg = (html) => { $('tab-result').innerHTML = html; };

  async function go() {
    if (pad.isEmpty()) return;
    clearTimeout(revealTimer);
    let res;
    try {
      res = await (await fetch('/api/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ strokes: pad.strokes, origin: CLIENT_ID }),
      })).json();
    } catch {
      return msg('Cannot reach the server.');
    }
    state.lastActivity = performance.now();
    showOnTV(res);   // laptop mode: show it in this page's 3D view
    // wait until the big screen announces the answer, then show it on the tablet
    const wait = (ANNOUNCE_AT / speed()) * 1000;
    const t0 = performance.now();
    msg(`<div style="flex:1">Watch the big screen — the computer is thinking…<div class="bar" id="tbar" style="width:0%"></div></div>`);
    const tick = setInterval(() => {
      const el = $('tbar');
      if (el) el.style.width = `${Math.min(100, ((performance.now() - t0) / wait) * 100)}%`;
    }, 200);
    revealTimer = setTimeout(() => {
      clearInterval(tick);
      const b = res.top[0];
      $('tab-result').innerHTML = '';
      $('tab-result').appendChild(iconCanvas(b.name, 128, { color: '#e8f8ff' }));
      $('tab-result').insertAdjacentHTML('beforeend',
        `<div><b class="big">${b.label}</b>confidence ${(b.prob * 100).toFixed(0)}% · runner-up: ${res.top[1].label} ${(res.top[1].prob * 100).toFixed(0)}%</div>`);
    }, wait);
  }

  const clear = () => { pad.clear(); clearTimeout(revealTimer); msg('Draw as big as you can, then press <b>Recognize</b>.'); };
  $('btn-go').onclick = go;
  $('btn-clear').onclick = clear;
  $('btn-undo').onclick = () => pad.undo();
  $('btn-full').onclick = () => (document.fullscreenElement ? document.exitFullscreen()
    : document.documentElement.requestFullscreen?.().catch(() => {}));
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') go();
    else if (e.key === 'Escape') clear();
    else if (e.ctrlKey && e.key.toLowerCase() === 'z') pad.undo();
  });
  setInterval(() => {
    const lim = (CFG.tablet_clear_after_seconds || 0) * 1000;
    if (lim && !pad.isEmpty() && performance.now() - lastInput > lim) clear();
  }, 1000);
}

// ======================================================================
function connectWS() {
  const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.onopen = () => { $('status').textContent = 'connected'; $('status').classList.add('on'); };
  ws.onmessage = (ev) => {
    const d = JSON.parse(ev.data);
    if (d.origin === CLIENT_ID || d.empty) return;
    state.lastActivity = performance.now();
    showOnTV(d);
  };
  ws.onclose = () => {
    $('status').textContent = 'disconnected, retrying…';
    $('status').classList.remove('on');
    setTimeout(connectWS, 1500);
  };
}

async function main() {
  try {
    META = await (await fetch('/api/meta')).json();
  } catch {
    $('status').textContent = 'failed to load the model from the server';
    return;
  }
  CFG = META.config || {};
  if (META.acc) $('acc').textContent = `test accuracy ${(META.acc * 100).toFixed(1)}%`;
  if (MODE !== 'view') setupDraw();
  if (MODE !== 'draw') await setupView();
  connectWS();
}

main();
