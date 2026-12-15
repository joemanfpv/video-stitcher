//! Finding the companion app's sync tone in a camera's sound.
//!
//! The phone app (`companion/` in the repository) plays a short melody
//! next to the cameras within a minute of starting them, and logs the
//! phone-clock time it played. Finding the melody in the video's sound
//! ties the phone's clock to the video, so the game log (pauses, scores)
//! can be placed on the timeline.
//!
//! The melody is eight steady notes. [`ToneFinder`] listens for each note
//! in a narrow band around its pitch, normalized by the sound in that
//! band (so loud crowd noise or wind doesn't count), and needs all the
//! notes in the melody's rhythm: one note can match a whistle or a voice,
//! eight in the right order and timing don't. Keep the melody in step
//! with `companion/tone.js`.

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

/// The melody's notes, Hz (G5 C6 E6 D6 G6 E6 A6 C7).
pub const NOTES: [f64; 8] = [
    784.0, 1047.0, 1319.0, 1175.0, 1568.0, 1319.0, 1760.0, 2093.0,
];
/// When each note starts, seconds.
pub const STARTS: [f64; 8] = [0.0, 0.16, 0.32, 0.56, 0.72, 0.96, 1.12, 1.36];
/// How long each note lasts, seconds.
pub const DURS: [f64; 8] = [0.15, 0.15, 0.22, 0.15, 0.22, 0.15, 0.22, 0.5];
/// Soft start and end of each note, seconds.
pub const ATTACK_SECS: f64 = 0.02;
/// See [`ATTACK_SECS`].
pub const RELEASE_SECS: f64 = 0.06;
/// Sample rate the finder works at, Hz.
pub const RATE: u32 = 16_000;

/// Average note match a melody needs (0..1). Match sound without the
/// melody stays near 0.25; the melody played next to the camera scores
/// about 0.6 even 15 dB below the crowd's loudness.
pub const MIN_SCORE: f64 = 0.40;
/// Every note must match at least this well.
pub const MIN_NOTE: f64 = 0.20;
/// Stricter average for a melody found outside the expected place (after
/// the first minutes of a recording), where more sound is searched.
pub const STRICT_SCORE: f64 = 0.50;
/// Matches closer than this are one melody, seconds.
const MIN_GAP_SECS: f64 = 1.5;
/// Longest stretch of a note listened to, seconds.
const NOTE_WINDOW_SECS: f64 = 0.2;
/// Band around each note, Hz, and its taper.
const BAND_HALF: f64 = 60.0;
const BAND_TAPER: f64 = 30.0;
/// The finder reports the melody this much early (each note's window
/// fits best a little before the note starts, where the soft attack
/// begins), seconds; added back. Measured 14-27 ms depending on the
/// background sound.
const EARLY_BY_SECS: f64 = 0.02;

/// The melody's samples at `rate` (Hz), peak 1.
pub fn tone_samples(rate: u32) -> Vec<f32> {
    let rate = f64::from(rate);
    let end = STARTS[7] + DURS[7];
    let mut out = vec![0.0f64; (end * rate).round() as usize + 10];
    for k in 0..NOTES.len() {
        let len = DURS[k];
        let n = (len * rate).round() as usize;
        let at = (STARTS[k] * rate).round() as usize;
        for i in 0..n {
            let t = i as f64 / rate;
            let env = (t / ATTACK_SECS).min(1.0)
                * ((len - t) / RELEASE_SECS).min(1.0)
                * (0.65 + 0.35 * (-t / 0.25).exp());
            out[at + i] += env * (2.0 * std::f64::consts::PI * NOTES[k] * t).sin();
        }
    }
    let peak = out.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-9);
    out.iter().map(|v| (v / peak) as f32).collect()
}

/// One place the melody was heard.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneHit {
    /// When the melody's first note starts, seconds from the sound's start.
    pub secs: f64,
    /// Average note match (0..1).
    pub score: f64,
}

/// One note's narrowband matched filter.
struct Note {
    /// Offset of the note in the melody, samples.
    at: usize,
    /// Window listened to, samples.
    len: usize,
    /// Conjugated spectra of the window times cos / sin at the note.
    cos: Vec<Complex<f32>>,
    sin: Vec<Complex<f32>>,
    /// Band kept for the loudness.
    band: Vec<f32>,
    /// Norm of the window.
    norm: f64,
}

/// Finds the sync melody in mono sound at [`RATE`].
pub struct ToneFinder {
    notes: Vec<Note>,
    /// Samples from the melody's start to the end of its last window.
    span: usize,
    n: usize,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
}

impl Default for ToneFinder {
    fn default() -> Self {
        Self::new()
    }
}

impl ToneFinder {
    /// Prepare the filters.
    pub fn new() -> Self {
        let rate = f64::from(RATE);
        let n = 1usize << 16;
        let mut planner = RealFftPlanner::<f32>::new();
        let fwd = planner.plan_fft_forward(n);
        let inv = planner.plan_fft_inverse(n);
        let hz = rate / n as f64;
        let mut span = 0;
        let notes = (0..NOTES.len())
            .map(|k| {
                let f = NOTES[k];
                let len = (DURS[k].min(NOTE_WINDOW_SECS) * rate) as usize;
                let at = (STARTS[k] * rate).round() as usize;
                span = span.max(at + len);
                let win: Vec<f64> = (0..len)
                    .map(|i| {
                        0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (len - 1) as f64).cos()
                    })
                    .collect();
                let spectrum = |part: &dyn Fn(f64) -> f64| {
                    let mut buf = vec![0.0f32; n];
                    for (i, w) in win.iter().enumerate() {
                        let ph = 2.0 * std::f64::consts::PI * f * i as f64 / rate;
                        buf[i] = (w * part(ph)) as f32;
                    }
                    let mut spec = fwd.make_output_vec();
                    fwd.process(&mut buf, &mut spec)
                        .expect("note FFT sizes match");
                    for c in &mut spec {
                        *c = c.conj();
                    }
                    spec
                };
                let band = (0..n / 2 + 1)
                    .map(|j| {
                        let out = (j as f64 * hz - f).abs() - BAND_HALF;
                        if out <= 0.0 {
                            1.0
                        } else if out >= BAND_TAPER {
                            0.0
                        } else {
                            (0.5 + 0.5 * (std::f64::consts::PI * out / BAND_TAPER).cos()) as f32
                        }
                    })
                    .collect();
                Note {
                    at,
                    len,
                    cos: spectrum(&f64::cos),
                    sin: spectrum(&f64::sin),
                    band,
                    norm: win.iter().map(|w| w * w).sum::<f64>().sqrt(),
                }
            })
            .collect();
        Self {
            notes,
            span,
            n,
            fwd,
            inv,
        }
    }

    /// Length of the sound the finder looks at per melody, seconds.
    pub fn tone_secs(&self) -> f64 {
        self.span as f64 / f64::from(RATE)
    }

    /// Every melody in `pcm` (mono, [`RATE`]) with an average note match
    /// of at least `min_score` (see [`MIN_SCORE`], [`STRICT_SCORE`]), in
    /// time order.
    pub fn find(&self, pcm: &[i16], min_score: f64) -> Vec<ToneHit> {
        let mut peaks: Vec<(usize, f64)> = Vec::new();
        let mut run: Option<(usize, f64)> = None;
        let mut last = 0usize;
        self.scan(pcm, &mut |lag, mean, min| {
            let ok = mean >= min_score && min >= MIN_NOTE;
            if let Some(r) = run
                && (!ok || lag != last + 1)
            {
                peaks.push(r);
                run = None;
            }
            if ok && run.is_none_or(|r| mean > r.1) {
                run = Some((lag, mean));
            }
            last = lag;
        });
        peaks.extend(run);
        keep_distinct(peaks)
    }

    /// The best average note match anywhere in `pcm` (diagnostics, tests).
    pub fn best(&self, pcm: &[i16]) -> Option<ToneHit> {
        let mut best: Option<(usize, f64)> = None;
        self.scan(pcm, &mut |lag, mean, _| {
            if best.is_none_or(|b| mean > b.1) {
                best = Some((lag, mean));
            }
        });
        best.map(|(lag, score)| hit(lag, score))
    }

    /// Calls `each(lag, mean note match, weakest note match)` for every
    /// lag, in order.
    fn scan(&self, pcm: &[i16], each: &mut dyn FnMut(usize, f64, f64)) {
        if pcm.len() < self.span {
            return;
        }
        let n = self.n;
        let lags = pcm.len() - self.span + 1;
        let hop = n - self.span + 1;
        let scale = 1.0 / n as f32;
        let mut buf = vec![0.0f32; n];
        let mut spec = self.fwd.make_output_vec();
        let mut work = self.fwd.make_output_vec();
        let (mut c, mut s, mut bp) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        let mut energy = vec![0.0f64; n + 1];
        let mut ncc: Vec<Vec<f32>> = vec![vec![0.0; n]; self.notes.len()];
        let mut b = 0;
        while b < lags {
            let end = (b + n).min(pcm.len());
            for (o, &v) in buf.iter_mut().zip(&pcm[b..end]) {
                *o = f32::from(v) / 32768.0;
            }
            buf[end - b..].fill(0.0);
            if self.fwd.process(&mut buf, &mut spec).is_err() {
                return;
            }
            let count = hop.min(lags - b);
            for (note, out) in self.notes.iter().zip(&mut ncc) {
                let mut filtered = |filter: &[Complex<f32>], dst: &mut [f32]| {
                    for ((w, x), g) in work.iter_mut().zip(&spec).zip(filter) {
                        *w = x * g;
                    }
                    fix_ends(&mut work);
                    self.inv.process(&mut work, dst).is_ok()
                };
                if !filtered(&note.cos, &mut c) || !filtered(&note.sin, &mut s) {
                    return;
                }
                for ((w, x), g) in work.iter_mut().zip(&spec).zip(&note.band) {
                    *w = x * g;
                }
                fix_ends(&mut work);
                if self.inv.process(&mut work, &mut bp).is_err() {
                    return;
                }
                for (i, &v) in bp.iter().enumerate() {
                    let v = f64::from(v * scale);
                    energy[i + 1] = energy[i] + v * v;
                }
                for p in note.at..note.at + count {
                    let e = (energy[p + note.len] - energy[p]).max(1e-15);
                    let (cc, ss) = (f64::from(c[p] * scale), f64::from(s[p] * scale));
                    out[p] = ((cc * cc + ss * ss).sqrt() / (note.norm * e.sqrt())) as f32;
                }
            }
            for lag in 0..count {
                let (mut sum, mut min) = (0.0f64, f64::MAX);
                for (note, v) in self.notes.iter().zip(&ncc) {
                    let x = f64::from(v[lag + note.at]);
                    sum += x;
                    min = min.min(x);
                }
                each(b + lag, sum / self.notes.len() as f64, min);
            }
            b += hop;
        }
    }
}

fn hit(lag: usize, score: f64) -> ToneHit {
    ToneHit {
        secs: lag as f64 / f64::from(RATE) + EARLY_BY_SECS,
        score,
    }
}

/// Strongest matches at least [`MIN_GAP_SECS`] apart, in time order.
fn keep_distinct(mut peaks: Vec<(usize, f64)>) -> Vec<ToneHit> {
    let gap = (MIN_GAP_SECS * f64::from(RATE)) as usize;
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut kept: Vec<(usize, f64)> = Vec::new();
    for p in peaks {
        if kept.iter().all(|k| k.0.abs_diff(p.0) >= gap) {
            kept.push(p);
        }
    }
    kept.sort_by_key(|k| k.0);
    kept.into_iter()
        .map(|(lag, score)| hit(lag, score))
        .collect()
}

/// The inverse real FFT wants real DC and Nyquist bins.
fn fix_ends(spec: &mut [Complex<f32>]) {
    if let Some(c) = spec.first_mut() {
        c.im = 0.0;
    }
    if let Some(c) = spec.last_mut() {
        c.im = 0.0;
    }
}

#[cfg(feature = "io")]
pub use io::*;

#[cfg(feature = "io")]
mod io {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};

    use reco_io::ffmpeg::frame_clock::FrameClock;
    use reco_io::stitch_job::InputPath;

    use super::{MIN_SCORE, RATE, STRICT_SCORE, ToneFinder, ToneHit};
    use crate::recording_sync::{Recording, file_facts, group_recordings};

    /// The melody is played within a minute of starting the cameras;
    /// listen this long from each recording's start first, seconds.
    pub const EARLY_SECS: f64 = 120.0;
    /// Sound decoded per step, seconds (bounds memory on long files).
    const WINDOW_SECS: f64 = 300.0;

    /// A recording (cameras started once) and the melodies in its sound.
    #[derive(Debug, Clone)]
    pub struct TonedRecording {
        /// The recording's files and first frames.
        pub recording: Recording,
        /// Where it starts on the joined left input, timeline seconds
        /// (frame number over the declared rate).
        pub start_secs: f64,
        /// Its length, timeline seconds.
        pub secs: f64,
        /// Its length in real time, seconds. Cameras that run off their
        /// declared rate make this differ from `secs` by seconds.
        pub real_secs: f64,
        /// When it started by the left camera's clock (Unix ms), from the
        /// first file's modification time minus its length.
        pub clock_start_ms: Option<f64>,
        /// Melodies heard, `secs` in timeline seconds.
        pub tones: Vec<ToneHit>,
    }

    /// Find the recordings of a match and the sync melodies in the left
    /// camera's sound: in the first [`EARLY_SECS`] of each recording, and
    /// only if none is there, in the rest of it with a stricter match.
    /// `progress(fraction, message)` reports along the way; `cancel`
    /// stops early (an error).
    pub fn find_tones(
        left: &[PathBuf],
        right: &[PathBuf],
        progress: &mut dyn FnMut(f32, &str),
        cancel: &AtomicBool,
    ) -> Result<Vec<TonedRecording>, String> {
        let recordings = group_recordings(left, right)?;
        let facts = left
            .iter()
            .map(|p| file_facts(p))
            .collect::<Result<Vec<_>, _>>()?;
        // Sound is found in real seconds and reported on the timeline.
        let clock =
            FrameClock::open(&InputPath::Chained(left.to_vec())).map_err(|e| e.to_string())?;
        let file_start: Vec<f64> = (0..=left.len()).map(|i| clock.file_start_secs(i)).collect();
        let finder = ToneFinder::new();
        let total = recordings.len().max(1) as f32;
        let mut out = Vec::new();
        for (k, rec) in recordings.into_iter().enumerate() {
            let files = rec.files.clone();
            let (start, end) = (file_start[files.start], file_start[files.end]);
            let mut listen = |from: f64, to: f64, min_score: f64, what: &str| {
                listen_range(
                    left,
                    &file_start,
                    files.clone(),
                    (start + from, (start + to).min(end)),
                    &finder,
                    min_score,
                    cancel,
                    &mut |f, name| {
                        progress(
                            (k as f32 + f) / total,
                            &format!("Recording {} of {total}: {what} ({name})", k + 1),
                        )
                    },
                )
            };
            let mut tones = listen(0.0, EARLY_SECS, MIN_SCORE, "listening for the sync tone")?;
            if tones.is_empty() && end - start > EARLY_SECS {
                tones = listen(
                    EARLY_SECS - 5.0,
                    end - start,
                    STRICT_SCORE,
                    "no tone at the start; listening to the rest",
                )?;
            }
            let first = files.start;
            for t in &mut tones {
                t.secs = clock.to_timeline(t.secs);
            }
            let (tl_start, tl_end) = (clock.to_timeline(start), clock.to_timeline(end));
            out.push(TonedRecording {
                start_secs: tl_start,
                secs: tl_end - tl_start,
                real_secs: end - start,
                clock_start_ms: facts[first].2.map(|m| (m - facts[first].1) * 1000.0),
                recording: rec,
                tones,
            });
        }
        progress(1.0, "Done");
        Ok(out)
    }

    /// Melodies in `range` (seconds on the joined left input) of the
    /// recording made of `files`.
    #[allow(clippy::too_many_arguments)]
    fn listen_range(
        left: &[PathBuf],
        file_start: &[f64],
        files: std::ops::Range<usize>,
        range: (f64, f64),
        finder: &ToneFinder,
        min_score: f64,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(f32, &str),
    ) -> Result<Vec<ToneHit>, String> {
        let mut tones = Vec::new();
        let whole = (range.1 - range.0).max(1.0);
        for i in files {
            let (a, b) = (file_start[i].max(range.0), file_start[i + 1].min(range.1));
            if b <= a {
                continue;
            }
            let path = &left[i];
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            // Seconds into this file.
            let mut t = a - file_start[i];
            let stop = b - file_start[i];
            while t < stop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("cancelled".into());
                }
                progress(((file_start[i] + t - range.0) / whole) as f32, &name);
                let step = WINDOW_SECS.min(stop - t);
                let len = step + finder.tone_secs() + 1.0;
                let pcm = reco_io::ffmpeg::calibration_io::extract_audio_window(path, t, len, RATE)
                    .map_err(|e| format!("{name}: no sound ({e})"))?;
                for h in finder.find(&pcm, min_score) {
                    // Each window owns the melodies starting inside it.
                    if h.secs < step {
                        tones.push(ToneHit {
                            secs: file_start[i] + t + h.secs,
                            score: h.score,
                        });
                    }
                }
                if (pcm.len() as f64) < len * f64::from(RATE) - f64::from(RATE) {
                    break;
                }
                t += step;
            }
        }
        Ok(tones)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic noise, roughly uniform in -1..1.
    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect()
    }

    fn pcm(v: &[f32]) -> Vec<i16> {
        v.iter()
            .map(|&x| (x * 32767.0).clamp(-32768.0, 32767.0) as i16)
            .collect()
    }

    fn add_tone(sound: &mut [f32], at_secs: f64, gain: f32) {
        let i0 = (at_secs * f64::from(RATE)) as usize;
        for (i, v) in tone_samples(RATE).iter().enumerate() {
            sound[i0 + i] += v * gain;
        }
    }

    #[test]
    fn the_melody_has_the_apps_shape() {
        let t = tone_samples(RATE);
        assert_eq!(t.len(), (1.86 * f64::from(RATE)).round() as usize + 10);
        assert!(t.iter().all(|v| v.abs() <= 1.0));
        // Silent at the very start, between the first two notes' fades.
        assert!(t[0].abs() < 1e-6);
    }

    #[test]
    fn finds_a_quiet_melody_in_loud_noise_and_nothing_in_noise_alone() {
        let rate = RATE as usize;
        let mut sound: Vec<f32> = noise(40 * rate, 7).iter().map(|v| v * 0.3).collect();
        let finder = ToneFinder::new();
        assert!(finder.find(&pcm(&sound), MIN_SCORE).is_empty());
        let best = finder.best(&pcm(&sound)).unwrap();
        assert!(best.score < 0.3, "noise scored {}", best.score);
        // The melody at a tenth of the noise's level (RMS), twice:
        // across a block boundary of the finder and later on.
        for at in [3.7, 23.0] {
            add_tone(&mut sound, at, 0.04);
        }
        let hits = finder.find(&pcm(&sound), MIN_SCORE);
        assert_eq!(hits.len(), 2, "{hits:?}");
        for (h, at) in hits.iter().zip([3.7, 23.0]) {
            assert!((h.secs - at).abs() < 0.02, "{hits:?}");
        }
    }

    #[test]
    fn a_whistle_or_a_few_of_the_notes_are_not_the_melody() {
        let rate = RATE as usize;
        let mut sound: Vec<f32> = noise(12 * rate, 3).iter().map(|v| v * 0.02).collect();
        // Only the first three notes, loud.
        let tone = tone_samples(RATE);
        let three = (0.5 * f64::from(RATE)) as usize;
        for i in 0..three {
            sound[2 * rate + i] += tone[i] * 0.8;
        }
        // A referee's whistle: a warbling 1.3 kHz, near a note.
        for i in 0..2 * rate {
            let t = i as f64 / f64::from(RATE);
            let f = 1319.0 * t + 15.0 * (2.0 * std::f64::consts::PI * 30.0 * t).sin();
            sound[6 * rate + i] += (0.8 * (2.0 * std::f64::consts::PI * f).sin()) as f32;
        }
        let finder = ToneFinder::new();
        let hits = finder.find(&pcm(&sound), MIN_SCORE);
        assert!(hits.is_empty(), "{hits:?}");
    }
}
