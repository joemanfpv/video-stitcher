//! Measuring the time offset between the two cameras of one recording
//! from what both of them saw and heard at the same moment.
//!
//! Two independent signals:
//! - **Sound** ([`audio_lag`]): whistles, shouts and kicks reach both
//!   cameras together (they sit on one rig). The onset envelopes of the
//!   two audio tracks are cross-correlated, which is robust to the two
//!   microphones sounding different.
//! - **Rig sway** ([`BandMotion`], [`motion_lag`]): wind moves the whole
//!   rig, so the distant background shakes in both cameras at the same
//!   instant. The frame-to-frame background motion of the two cameras is
//!   cross-correlated. A calm, steady rig gives little signal - but then
//!   there is little sway to stabilize either.
//!
//! Both return the lag in frames as `right frame = left frame + lag` for
//! the same instant (the calibration's sync convention: positive means
//! the right camera started first), with a match score. This module does
//! no I/O; the caller decodes audio and video.

use realfft::RealFftPlanner;

/// A measured lag between the cameras.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LagEstimate {
    /// Right frame minus left frame for the same instant (sub-frame).
    pub frames: f64,
    /// Peak correlation (0..1): how clearly the two signals match.
    pub score: f64,
    /// Peak over the best correlation more than a few frames away (>= 1).
    /// Near 1 means another lag fits about as well.
    pub distinct: f64,
}

/// Onset envelope bins per second for [`audio_lag`] (5 ms bins).
const AUDIO_BINS_PER_SEC: usize = 200;

/// The lag between two audio tracks of the same moment: `left` and
/// `right` are mono PCM at `sample_rate`, cut from each camera's file
/// starting `right_start_secs` apart (right window start minus left
/// window start, in file seconds). Searches lags within `max_lag_secs` of
/// zero and returns the lag in frames at `fps`.
pub fn audio_lag(
    left: &[i16],
    right: &[i16],
    sample_rate: u32,
    right_start_secs: f64,
    max_lag_secs: f64,
    fps: f64,
) -> Option<LagEstimate> {
    let a = onset_envelope(left, sample_rate);
    let b = onset_envelope(right, sample_rate);
    if a.len() < AUDIO_BINS_PER_SEC || b.len() < AUDIO_BINS_PER_SEC {
        return None;
    }
    // Series shift s (bins): a[j] matches b[j + s].
    let max = (max_lag_secs * AUDIO_BINS_PER_SEC as f64).ceil() as i64;
    let start = (right_start_secs * AUDIO_BINS_PER_SEC as f64).round() as i64;
    let (shift, score, distinct) = best_shift(&[(&a, &b, 1.0)], -start - max, -start + max, 3)?;
    let secs = (shift + start as f64) / AUDIO_BINS_PER_SEC as f64;
    Some(LagEstimate {
        frames: secs * fps,
        score,
        distinct,
    })
}

/// Positive changes of log loudness in 5 ms bins.
fn onset_envelope(pcm: &[i16], sample_rate: u32) -> Vec<f32> {
    let n = (sample_rate as usize / AUDIO_BINS_PER_SEC).max(1);
    let loud: Vec<f32> = pcm
        .chunks_exact(n)
        .map(|c| (c.iter().map(|&s| f32::from(s).abs()).sum::<f32>() / n as f32 + 1.0).ln())
        .collect();
    loud.windows(2).map(|w| (w[1] - w[0]).max(0.0)).collect()
}

/// One camera's background motion over consecutive frames: the shift of
/// a band of the picture (distant background above the far touchline)
/// against its first frame, by sub-pixel image alignment (Lucas-Kanade
/// translation) at half resolution. Small moving players barely move it.
#[derive(Debug, Clone, Default)]
pub struct BandMotion {
    reference: Option<Reference>,
    /// Vertical position against the first frame, half-res px.
    pub dy: Vec<f32>,
    /// Horizontal position against the first frame, half-res px.
    pub dx: Vec<f32>,
}

/// The first frame's band at half resolution, with its gradients.
#[derive(Debug, Clone)]
struct Reference {
    w: usize,
    h: usize,
    img: Vec<f32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
    /// Inverse of the gradient structure tensor.
    h_inv: [f32; 3],
    last: (f32, f32),
}

/// `rect` of luma plane `y` (`width` wide) averaged 2x2.
fn half_res(y: &[u8], width: usize, rect: [usize; 4]) -> (Vec<f32>, usize, usize) {
    let [x0, y0, x1, y1] = rect;
    let (w, h) = ((x1 - x0) / 2, (y1 - y0) / 2);
    let mut out = Vec::with_capacity(w * h);
    for j in 0..h {
        let r0 = &y[(y0 + 2 * j) * width + x0..];
        let r1 = &y[(y0 + 2 * j + 1) * width + x0..];
        for i in 0..w {
            let s = u16::from(r0[2 * i])
                + u16::from(r0[2 * i + 1])
                + u16::from(r1[2 * i])
                + u16::from(r1[2 * i + 1]);
            out.push(f32::from(s) * 0.25);
        }
    }
    (out, w, h)
}

impl BandMotion {
    /// No frames yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add the next frame: `y` is a luma plane `width` wide; `rect` the
    /// band `[x0, y0, x1, y1]` in full-resolution pixels.
    pub fn push(&mut self, y: &[u8], width: usize, rect: [usize; 4]) {
        let [x0, y0, x1, y1] = rect;
        if x1 < x0 + 64 || y1 < y0 + 32 || y.len() < y1 * width || x1 > width {
            self.dy.push(f32::NAN);
            self.dx.push(f32::NAN);
            return;
        }
        let (img, w, h) = half_res(y, width, rect);
        let Some(r) = &mut self.reference else {
            self.reference = Reference::new(img, w, h);
            let ok = self.reference.is_some();
            self.dy.push(if ok { 0.0 } else { f32::NAN });
            self.dx.push(if ok { 0.0 } else { f32::NAN });
            return;
        };
        match r.align(&img) {
            Some((dx, dy)) => {
                self.dx.push(dx);
                self.dy.push(dy);
            }
            None => {
                self.dx.push(f32::NAN);
                self.dy.push(f32::NAN);
            }
        }
    }

    /// Frames added.
    pub fn len(&self) -> usize {
        self.dy.len()
    }

    /// True before the first frame.
    pub fn is_empty(&self) -> bool {
        self.dy.is_empty()
    }
}

/// Border (half-res px) left out of the alignment, so shifted samples
/// stay inside the band.
const ALIGN_MARGIN: usize = 6;

impl Reference {
    fn new(img: Vec<f32>, w: usize, h: usize) -> Option<Self> {
        let mut gx = vec![0.0f32; w * h];
        let mut gy = vec![0.0f32; w * h];
        let (mut a, mut b, mut c) = (0.0f64, 0.0f64, 0.0f64);
        for j in ALIGN_MARGIN..h - ALIGN_MARGIN {
            for i in ALIGN_MARGIN..w - ALIGN_MARGIN {
                let k = j * w + i;
                let x = (img[k + 1] - img[k - 1]) * 0.5;
                let y = (img[k + w] - img[k - w]) * 0.5;
                gx[k] = x;
                gy[k] = y;
                a += f64::from(x * x);
                b += f64::from(x * y);
                c += f64::from(y * y);
            }
        }
        let det = a * c - b * b;
        (det > 1e-6).then(|| Self {
            w,
            h,
            img,
            gx,
            gy,
            h_inv: [(c / det) as f32, (-b / det) as f32, (a / det) as f32],
            last: (0.0, 0.0),
        })
    }

    /// Shift of `cur` against the reference (content moved by `(dx, dy)`),
    /// starting from the last frame's.
    fn align(&mut self, cur: &[f32]) -> Option<(f32, f32)> {
        let (w, h) = (self.w, self.h);
        if cur.len() != w * h {
            return None;
        }
        let lim = ALIGN_MARGIN as f32 - 1.5;
        let (mut dx, mut dy) = self.last;
        for _ in 0..4 {
            // Sample cur at p + d (bilinear): the reference point p moved there.
            let (ix, iy) = (dx.floor(), dy.floor());
            let (fx, fy) = (dx - ix, dy - iy);
            let (ix, iy) = (ix as isize, iy as isize);
            let (mut bx, mut by) = (0.0f64, 0.0f64);
            for j in ALIGN_MARGIN..h - ALIGN_MARGIN {
                let sj = (j as isize + iy) as usize;
                for i in ALIGN_MARGIN..w - ALIGN_MARGIN {
                    let si = (i as isize + ix) as usize;
                    let k = sj * w + si;
                    let v = (1.0 - fx) * (1.0 - fy) * cur[k]
                        + fx * (1.0 - fy) * cur[k + 1]
                        + (1.0 - fx) * fy * cur[k + w]
                        + fx * fy * cur[k + w + 1];
                    let e = v - self.img[j * w + i];
                    let r = j * w + i;
                    bx += f64::from(self.gx[r] * e);
                    by += f64::from(self.gy[r] * e);
                }
            }
            let (bx, by) = (bx as f32, by as f32);
            let ux = self.h_inv[0] * bx + self.h_inv[1] * by;
            let uy = self.h_inv[1] * bx + self.h_inv[2] * by;
            dx -= ux;
            dy -= uy;
            if dx.abs() > lim || dy.abs() > lim || !dx.is_finite() || !dy.is_finite() {
                self.last = (0.0, 0.0);
                return None;
            }
            if ux * ux + uy * uy < 1e-4 {
                break;
            }
        }
        self.last = (dx, dy);
        Some((dx, dy))
    }
}

/// The lag between two cameras' background motion: `left` covers left
/// frames from `left_first`, `right` right frames from `right_first`
/// (each camera's own frame numbers). Searches lags within `max_lag`
/// frames of `expected`.
pub fn motion_lag(
    left: &BandMotion,
    right: &BandMotion,
    left_first: i64,
    right_first: i64,
    expected: f64,
    max_lag: i64,
) -> Option<LagEstimate> {
    // Positions (gaps filled with the last good one), quick sway only.
    let prep = |v: &[f32]| {
        let mut last = 0.0f32;
        let pos: Vec<f32> = v
            .iter()
            .map(|&x| {
                if x.is_finite() {
                    last = x;
                }
                last
            })
            .collect();
        high_pass(&pos, SWAY_HIGH_PASS)
    };
    let (ly, lx, ry, rx) = (
        prep(&left.dy),
        prep(&left.dx),
        prep(&right.dy),
        prep(&right.dx),
    );
    // Series shift s: left index j (frame left_first + j) matches right
    // index j + s (frame right_first + j + s), so lag = s - base.
    let base = left_first - right_first;
    let centre = expected.round() as i64 + base;
    let (shift, score, distinct) = best_shift(
        &[(&ly, &ry, 1.0), (&lx, &rx, 1.0)],
        centre - max_lag,
        centre + max_lag,
        3,
    )?;
    Some(LagEstimate {
        frames: shift - base as f64,
        score,
        distinct,
    })
}

/// Moving-mean window for the sway positions (2 s at 30 fps).
const SWAY_HIGH_PASS: usize = 61;

/// Subtract an `window`-sample moving mean (keeps the quick motion).
fn high_pass(v: &[f32], window: usize) -> Vec<f32> {
    let n = v.len();
    let mut out = Vec::with_capacity(n);
    let mut sum = 0.0f32;
    let mut lo = 0;
    let mut hi = 0;
    for i in 0..n {
        let (a, b) = (i.saturating_sub(window / 2), (i + window / 2 + 1).min(n));
        while hi < b {
            sum += v[hi];
            hi += 1;
        }
        while lo < a {
            sum -= v[lo];
            lo += 1;
        }
        out.push(v[i] - sum / (hi - lo) as f32);
    }
    out
}

/// The shift `s` in `lo..=hi` that best matches `a[j]` with `b[j + s]`
/// over all `(a, b, weight)` pairs (absolute normalized correlation,
/// weighted by each pair's signal strength), refined to sub-sample by a
/// parabola. Returns `(shift, score, distinct)`; `distinct` compares the
/// peak with the best score more than `exclude` samples away.
fn best_shift(
    pairs: &[(&[f32], &[f32], f64)],
    lo: i64,
    hi: i64,
    exclude: i64,
) -> Option<(f64, f64, f64)> {
    if hi < lo {
        return None;
    }
    let mut total = vec![0.0f64; (hi - lo + 1) as usize];
    let mut weight_sum = 0.0f64;
    for &(a, b, w) in pairs {
        let corr = normalized_xcorr(a, b, lo, hi)?;
        let energy = std(a) * std(b);
        if energy <= 0.0 {
            continue;
        }
        let w = w * energy;
        weight_sum += w;
        for (t, c) in total.iter_mut().zip(&corr) {
            *t += w * c.abs();
        }
    }
    if weight_sum <= 0.0 {
        return None;
    }
    total.iter_mut().for_each(|t| *t /= weight_sum);
    let (k, &peak) = total.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    let second = total
        .iter()
        .enumerate()
        .filter(|(i, _)| (*i as i64 - k as i64).abs() > exclude)
        .map(|(_, &v)| v)
        .fold(0.0f64, f64::max);
    let sub = if k > 0 && k + 1 < total.len() {
        let (l, m, r) = (total[k - 1], peak, total[k + 1]);
        let den = l - 2.0 * m + r;
        if den.abs() > 1e-12 {
            (0.5 * (l - r) / den).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    Some((lo as f64 + k as f64 + sub, peak, peak / second.max(1e-6)))
}

fn std(v: &[f32]) -> f64 {
    let n = v.len().max(1) as f64;
    let mean = v.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    (v.iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt()
}

/// Pearson correlation of `a[j]` with `b[j + s]` for each `s` in
/// `lo..=hi`, over the overlap (FFT for the products, exact sums for the
/// normalization). `None` when no shift leaves a usable overlap.
fn normalized_xcorr(a: &[f32], b: &[f32], lo: i64, hi: i64) -> Option<Vec<f64>> {
    let (na, nb) = (a.len(), b.len());
    if na < 16 || nb < 16 {
        return None;
    }
    let len = (na + nb).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(len);
    let inv = planner.plan_fft_inverse(len);
    let spectrum = |v: &[f32]| {
        let mut buf = vec![0.0f64; len];
        for (o, &x) in buf.iter_mut().zip(v) {
            *o = f64::from(x);
        }
        let mut out = fwd.make_output_vec();
        fwd.process(&mut buf, &mut out).ok()?;
        Some(out)
    };
    let (fa, mut fb) = (spectrum(a)?, spectrum(b)?);
    // sum_j a[j] b[j + s] = IFFT(conj(A) B)[s]
    for (x, y) in fb.iter_mut().zip(&fa) {
        *x *= y.conj();
    }
    let mut prod = inv.make_output_vec();
    inv.process(&mut fb, &mut prod).ok()?;
    let scale = 1.0 / len as f64;
    // Prefix sums for overlap means/variances.
    let prefix = |v: &[f32]| {
        let mut s = vec![(0.0f64, 0.0f64); v.len() + 1];
        for (i, &x) in v.iter().enumerate() {
            let x = f64::from(x);
            s[i + 1] = (s[i].0 + x, s[i].1 + x * x);
        }
        s
    };
    let (pa, pb) = (prefix(a), prefix(b));
    let mut out = Vec::with_capacity((hi - lo + 1) as usize);
    for s in lo..=hi {
        // Overlap: j in [max(0, -s), min(na, nb - s)).
        let j0 = (-s).max(0) as usize;
        let j1 = (na as i64).min(nb as i64 - s);
        if j1 - (j0 as i64) < (na.min(nb) / 2).max(16) as i64 {
            out.push(0.0);
            continue;
        }
        let j1 = j1 as usize;
        let n = (j1 - j0) as f64;
        let (k0, k1) = ((j0 as i64 + s) as usize, (j1 as i64 + s) as usize);
        let (sa, saa) = (pa[j1].0 - pa[j0].0, pa[j1].1 - pa[j0].1);
        let (sb, sbb) = (pb[k1].0 - pb[k0].0, pb[k1].1 - pb[k0].1);
        let idx = if s >= 0 {
            s as usize
        } else {
            len - (-s) as usize
        };
        let sab = prod[idx] * scale;
        let cov = sab - sa * sb / n;
        let va = saa - sa * sa / n;
        let vb = sbb - sb * sb / n;
        out.push(if va > 0.0 && vb > 0.0 {
            cov / (va * vb).sqrt()
        } else {
            0.0
        });
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth random-ish signal.
    fn wiggle(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = i as f32 + seed;
                (t * 0.37).sin() + 0.6 * (t * 0.11 + 1.0).sin() + 0.4 * (t * 0.83).cos()
            })
            .collect()
    }

    #[test]
    fn best_shift_finds_an_integer_and_a_fractional_shift() {
        let a = wiggle(400, 0.0);
        // b[j + 7] = a[j]
        let b: Vec<f32> = (0..400)
            .map(|i: usize| a.get(i.wrapping_sub(7)).copied().unwrap_or(0.0))
            .collect();
        let (s, score, _) = best_shift(&[(&a, &b, 1.0)], -20, 20, 3).unwrap();
        assert!((s - 7.0).abs() < 0.2, "{s}");
        assert!(score > 0.95);
        // A half-sample shift via interpolation of a smooth signal.
        let c: Vec<f32> = (0..400)
            .map(|i| {
                let t = i as f32 - 3.5;
                (t * 0.37).sin() + 0.6 * (t * 0.11 + 1.0).sin() + 0.4 * (t * 0.83).cos()
            })
            .collect();
        let (s, _, _) = best_shift(&[(&a, &c, 1.0)], -10, 10, 3).unwrap();
        assert!((s - 3.5).abs() < 0.3, "{s}");
    }

    #[test]
    fn motion_lag_reports_right_minus_left_frames() {
        // The rig's sway; the right camera's file is 4 frames ahead (it
        // started first), and its window starts 10 frames later in its
        // own numbering.
        let sway = wiggle(700, 2.0);
        let mut left = BandMotion::new();
        let mut right = BandMotion::new();
        for i in 0..600 {
            left.dy.push(sway[i + 20]);
            left.dx.push(0.0);
            // Right frame f shows instant f - 4; window starts at frame 10.
            right.dy.push(sway[i + 20 + 10 - 4]);
            right.dx.push(0.0);
        }
        let lag = motion_lag(&left, &right, 0, 10, 0.0, 15).unwrap();
        assert!((lag.frames - 4.0).abs() < 0.2, "{lag:?}");
        assert!(lag.score > 0.9 && lag.distinct > 1.0);
    }

    #[test]
    fn audio_lag_from_onsets() {
        // Clicks at irregular times; the right track's window starts 0.5 s
        // later in its file, and the right camera started 0.1 s earlier.
        let sr = 8000;
        let clicks = [0.7, 1.9, 2.3, 4.1, 5.6, 6.2, 8.8, 9.5];
        let track = |delay: f64, secs: f64| -> Vec<i16> {
            let mut v = vec![0i16; (secs * sr as f64) as usize];
            for (k, &c) in clicks.iter().enumerate() {
                let start = ((c + delay) * sr as f64) as usize;
                for i in 0..400 {
                    if let Some(s) = v.get_mut(start + i) {
                        *s = ((i as f32 * (0.3 + k as f32 * 0.05)).sin() * 8000.0) as i16;
                    }
                }
            }
            v
        };
        let left = track(0.0, 10.0);
        // Right file time = instant + 0.1; window from file time 0.5.
        let right = track(0.1 - 0.5, 10.0);
        let lag = audio_lag(&left, &right, sr, 0.5, 1.0, 30.0).unwrap();
        assert!((lag.frames - 3.0).abs() < 0.3, "{lag:?}");
    }

    #[test]
    fn band_motion_measures_a_shift_at_half_resolution() {
        let (w, h) = (192usize, 112usize);
        let frame = |dx: f32, dy: f32| -> Vec<u8> {
            (0..h)
                .flat_map(|j| {
                    (0..w).map(move |i| {
                        let (x, y) = (i as f32 - dx, j as f32 - dy);
                        (128.0
                            + 50.0 * (y * 0.15).sin() * (x * 0.09).cos()
                            + 30.0 * (x * 0.13 + y * 0.05).sin()) as u8
                    })
                })
                .collect()
        };
        let mut m = BandMotion::new();
        let rect = [16, 16, 176, 96];
        m.push(&frame(0.0, 0.0), w, rect);
        m.push(&frame(0.8, 1.2), w, rect);
        // Full-res (0.8, 1.2) px is (0.4, 0.6) at half resolution.
        assert!((m.dy[1] - 0.6).abs() < 0.1, "{}", m.dy[1]);
        assert!((m.dx[1] - 0.4).abs() < 0.1, "{}", m.dx[1]);
    }
}
