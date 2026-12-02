// The sync tone: a short melody the camera's microphone records, so the
// desktop app can find the moment it played in the video's sound and line
// the game log up with the video. Keep in step with
// crates/reco-calibrate/src/sync_tone.rs (same notes, same timing).

/** The melody's notes, Hz (G5 C6 E6 D6 G6 E6 A6 C7). */
export const NOTES = [784, 1047, 1319, 1175, 1568, 1319, 1760, 2093];
/** When each note starts, seconds. */
export const STARTS = [0, 0.16, 0.32, 0.56, 0.72, 0.96, 1.12, 1.36];
/** How long each note lasts, seconds. */
export const DURS = [0.15, 0.15, 0.22, 0.15, 0.22, 0.15, 0.22, 0.5];
/** Soft start and end of each note, seconds. */
export const ATTACK_SECS = 0.02;
export const RELEASE_SECS = 0.06;

/** The melody's samples at `rate` (Hz), peak 1. */
export function toneSamples(rate) {
  const end = STARTS[STARTS.length - 1] + DURS[DURS.length - 1];
  const out = new Float32Array(Math.round(end * rate) + 10);
  NOTES.forEach((f, k) => {
    const len = DURS[k];
    const n = Math.round(len * rate);
    const at = Math.round(STARTS[k] * rate);
    for (let i = 0; i < n; i++) {
      const t = i / rate;
      const env = Math.min(1, t / ATTACK_SECS) * Math.min(1, (len - t) / RELEASE_SECS)
        * (0.65 + 0.35 * Math.exp(-t / 0.25));
      out[at + i] += env * Math.sin(2 * Math.PI * f * t);
    }
  });
  let peak = 1e-9;
  for (const v of out) peak = Math.max(peak, Math.abs(v));
  for (let i = 0; i < out.length; i++) out[i] /= peak;
  return out;
}

let ctx = null;

/**
 * Play the melody now. Resolves to the phone-clock time (Unix ms) at
 * which its first note leaves the speaker, as close as the browser can
 * tell.
 */
export async function playTone() {
  // iPhone: play even with the ring/silent switch on.
  if (navigator.audioSession) navigator.audioSession.type = 'playback';
  ctx ??= new (window.AudioContext || window.webkitAudioContext)();
  if (ctx.state !== 'running') await ctx.resume();
  const samples = toneSamples(ctx.sampleRate);
  const buf = ctx.createBuffer(1, samples.length, ctx.sampleRate);
  buf.copyToChannel(samples, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  const gain = ctx.createGain();
  gain.gain.value = 0.9;
  src.connect(gain).connect(ctx.destination);
  const startAt = ctx.currentTime + 0.25;
  src.start(startAt);
  // Map the audio clock to the wall clock. The output timestamp says when
  // the samples being played now reach the speaker, so it includes the
  // output latency; without it, add the latency the browser reports.
  let perfAtStart;
  const ts = ctx.getOutputTimestamp?.();
  if (ts && ts.performanceTime > 0) {
    perfAtStart = ts.performanceTime + (startAt - ts.contextTime) * 1000;
  } else {
    const latency = (ctx.outputLatency || 0) + (ctx.baseLatency || 0);
    perfAtStart = performance.now() + (startAt - ctx.currentTime + latency) * 1000;
  }
  const ms = Date.now() + (perfAtStart - performance.now());
  await new Promise((r) => { src.onended = r; });
  return Math.round(ms);
}
