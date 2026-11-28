// Sound effects for the big screen (Web Audio API).
// Sounds follow the animation stages; long ones loop seamlessly and their pitch can be raised.
// Note: browsers only allow audio after a click/tap on the page -> see the "Enable sound" button.

// name -> file, looped section (seconds; skips silent start/end), and volume adjustment
// (gain computed from each file's loudness so they are balanced: background ~-24 dB, accents louder)
const SOUNDS = {
  start:     { file: 'sounds/scan_start.mp3', gain: 0.55 },                         // deepscan
  conv:      { file: 'sounds/scan_convolution.mp3', loop: [0.35, 5.5], gain: 0.54 },  // sci-fi medical scanner
  dense:     { file: 'sounds/dense_processing.mp3', loop: [0.2, 9.3], gain: 3.7 },      // computer processing
  answer:    { file: 'sounds/answer.mp3', gain: 1.0 },                            // high-tech spectral creature
};

export class SoundFX {
  constructor({ volume = 0.8, enabled = true } = {}) {
    this.enabled = enabled;
    this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    this.master = this.ctx.createGain();
    this.master.gain.value = volume;
    // light compressor: prevents clipping when several effects play at once
    const comp = this.ctx.createDynamicsCompressor();
    comp.threshold.value = -10;
    comp.ratio.value = 4;
    this.master.connect(comp).connect(this.ctx.destination);
    this.level = 1;          // lowered during demos
    this.buffers = {};
    this.loops = {};
    this.ready = Promise.all(Object.entries(SOUNDS).map(async ([name, s]) => {
      try {
        const data = await (await fetch(s.file)).arrayBuffer();
        this.buffers[name] = await this.ctx.decodeAudioData(data);
      } catch (e) {
        console.warn('could not load sound:', s.file, e);
      }
    }));
  }

  get locked() { return this.ctx.state !== 'running'; }
  unlock() { return this.ctx.resume(); }

  setLevel(level) { this.level = level; }

  play(name, { rate = 1, gain = 1 } = {}) {
    const buf = this.buffers[name];
    if (!this.enabled || !buf) return;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = rate;
    const g = this.ctx.createGain();
    g.gain.value = SOUNDS[name].gain * gain * this.level;
    src.connect(g).connect(this.master);
    src.start();
  }

  // start/update a looping sound; if it is already running, only its pitch glides
  loop(name, { rate = 1, gain = 1 } = {}) {
    const buf = this.buffers[name];
    if (!this.enabled || !buf) return;
    const t = this.ctx.currentTime;
    const vol = SOUNDS[name].gain * gain * this.level;
    const cur = this.loops[name];
    if (cur) {
      cur.src.playbackRate.linearRampToValueAtTime(rate, t + 0.4);
      cur.g.gain.linearRampToValueAtTime(vol, t + 0.4);
      return;
    }
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const [a, b] = SOUNDS[name].loop || [0, buf.duration];
    src.loopStart = a;
    src.loopEnd = Math.min(b, buf.duration);
    src.playbackRate.value = rate;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(vol, t + 0.3);   // fade in
    src.connect(g).connect(this.master);
    src.start(t, a);
    this.loops[name] = { src, g };
  }

  stop(name, fade = 0.4) {
    const cur = this.loops[name];
    if (!cur) return;
    const t = this.ctx.currentTime;
    cur.g.gain.cancelScheduledValues(t);
    cur.g.gain.setValueAtTime(cur.g.gain.value, t);
    cur.g.gain.linearRampToValueAtTime(0, t + fade);  // fade out
    cur.src.stop(t + fade + 0.05);
    delete this.loops[name];
  }

  stopAll(fade) { Object.keys(this.loops).forEach((n) => this.stop(n, fade)); }

  // called at every animation stage change (see timeline.js)
  stage(key, speed = 1) {
    const r = (x) => x * Math.min(1.25, Math.max(0.8, speed ** 0.3));
    switch (key) {
      case 'input': this.stopAll(0.2); this.play('start', { rate: r(1) }); break;
      case 'conv1': this.loop('conv', { rate: r(1.0) }); break;
      case 'conv2': this.loop('conv', { rate: r(1.06) }); break;
      case 'conv3': this.loop('conv', { rate: r(1.12) }); break;
      case 'conv4': this.loop('conv', { rate: r(1.19) }); break;
      case 'flat':
        this.stop('conv', 0.5);
        this.play('start', { rate: r(1.35), gain: 0.5 });
        this.loop('dense', { rate: r(1.0) });
        break;
      case 'fc': this.loop('dense', { rate: r(1.08) }); break;
      case 'out': this.loop('dense', { rate: r(1.16) }); break;
      case 'result': this.stopAll(0.3); break;
    }
  }

  announce() { this.play('answer'); }
}
