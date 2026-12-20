//! Tripod sway stabilization.
//!
//! Wind makes a camera tripod sway: the whole rig rotates by a fraction of
//! a degree (mostly tilt, some roll and pan) at around 1-2 Hz. In a tight
//! view that is a visible wobble. [`SwayStabilizer`] measures that rotation
//! from static background patches (trees, fences, buildings above the far
//! touchline) and returns a per-frame correction the renderer cancels (see
//! [`StitchPipeline::set_frame_rotation`](crate::render::pipeline::StitchPipeline::set_frame_rotation)).
//!
//! How it works, per frame:
//!
//! 1. **Patches.** On the first frame, up to
//!    [`patches_per_camera`](StabilizerConfig::patches_per_camera) textured
//!    patches are chosen per camera, one per search slot
//!    ([`StabilizerConfig::search`]), on a half-resolution grey copy.
//! 2. **Tracking.** Each patch's sub-pixel shift against its reference is
//!    tracked (Lucas-Kanade, translation only, brightness-normalized),
//!    starting from the previous frame's shift.
//! 3. **One rig rotation.** Everything static moves together when the rig
//!    sways, so one small rotation is fitted to all patches of both cameras
//!    (each patch's response to a rotation comes from the calibration).
//!    Patches that disagree are left out of that frame's fit; patches that
//!    keep disagreeing (a car, a flag, a burned-in overlay) are dropped for
//!    good. Too few agreeing patches: no correction for that frame.
//! 4. **Fast sway only.** The slow part (an exponential average over
//!    [`highpass_secs`](StabilizerConfig::highpass_secs)) is subtracted, so
//!    a tripod settling over minutes is not fought, and the correction
//!    stays small.
//!
//! References are refreshed every
//! [`reference_refresh_secs`](StabilizerConfig::reference_refresh_secs)
//! (following lighting changes), carrying the shift over. A jump in source
//! time (a cut) starts over. Only CPU-resident frames can be measured.
//!
//! **Saving for reuse.** The measured rig rotation of every frame can be
//! saved to a sway file ([`SwayFile`], JSONL, keyed by source frame) and
//! replayed in later exports ([`SwayCorrections::Saved`]) instead of being
//! measured again; the fast-sway filter ([`HighPass`]) runs the same way
//! on replay, so the corrections match. The file records which videos,
//! calibration and search settings it was made with and is only used when
//! they match. Two-pass exports also use it to correct saved detections
//! (see [`Unsway`]).

use nalgebra::{Matrix3, UnitQuaternion, Vector3};

use crate::calibration::{FieldRoi, MatchCalibration};
use crate::detect::detector::CameraId;
use crate::projection::{VirtualCamera, camera_to_panorama, panorama_to_camera};
use crate::render::scene::SceneGeometry;
use crate::source::StereoFrame;

/// Patch width on the half-resolution image, pixels.
const PATCH_W: usize = 128;
/// Patch height on the half-resolution image, pixels.
const PATCH_H: usize = 64;
/// Tracking margin around a patch (largest shift followed), half-res px.
const MARGIN: usize = 12;
/// Candidate search stride, half-res px.
const SEARCH_STRIDE: usize = 8;
/// Lowest correlation for a patch's shift to count this frame.
const MIN_CORRELATION: f32 = 0.7;

/// Stabilizer settings.
#[derive(Debug, Clone, PartialEq)]
pub struct StabilizerConfig {
    /// Search slots: per camera, normalized rectangles `[x0, y0, x1, y1]`
    /// where static background is expected. One patch is chosen per slot.
    pub search: Vec<(CameraId, [f32; 4])>,
    /// Areas never used (burned-in overlays), normalized rectangles.
    pub exclude: Vec<(CameraId, [f32; 4])>,
    /// Most patches tracked per camera.
    pub patches_per_camera: usize,
    /// Fewest agreeing patches per camera for a correction when both
    /// cameras have patches.
    pub min_patches_per_camera: usize,
    /// Fewest agreeing patches when only one camera has any.
    pub min_patches_single_camera: usize,
    /// Lowest texture (structure-tensor smaller eigenvalue, grey levels^2
    /// per pixel) for a patch.
    pub min_texture: f32,
    /// Time constant of the slow part that is not corrected, seconds.
    pub highpass_secs: f64,
    /// Largest correction, degrees.
    pub max_correction_deg: f32,
    /// How often references are refreshed, seconds.
    pub reference_refresh_secs: f64,
}

impl Default for StabilizerConfig {
    fn default() -> Self {
        Self {
            search: Vec::new(),
            exclude: Vec::new(),
            patches_per_camera: 10,
            min_patches_per_camera: 3,
            min_patches_single_camera: 4,
            min_texture: 4.0,
            highpass_secs: 4.0,
            max_correction_deg: 1.5,
            reference_refresh_secs: 30.0,
        }
    }
}

impl StabilizerConfig {
    /// Search slots in a band just above the far edge of each camera's
    /// field mask (where trees, fences and buildings are), ten slots
    /// across the field's width. A camera without a usable mask gets a
    /// band across the upper middle of the picture.
    pub fn from_field_roi(roi: Option<&FieldRoi>) -> Self {
        let mut search = Vec::new();
        for (cam, poly) in [
            (CameraId::Left, roi.map(|r| r.left.as_slice())),
            (CameraId::Right, roi.map(|r| r.right.as_slice())),
        ] {
            let poly = poly.filter(|p| p.len() >= 3);
            let (x_lo, x_hi) = match poly {
                Some(p) => p
                    .iter()
                    .fold((1.0_f64, 0.0_f64), |(a, b), q| (a.min(q[0]), b.max(q[0]))),
                None => (0.0, 1.0),
            };
            let slots = 10;
            for s in 0..slots {
                let x0 = x_lo + (x_hi - x_lo) * s as f64 / slots as f64;
                let x1 = x_lo + (x_hi - x_lo) * (s + 1) as f64 / slots as f64;
                let top = match poly {
                    Some(p) => polygon_top(p, 0.5 * (x0 + x1)).unwrap_or(0.35),
                    None => 0.45,
                };
                search.push((
                    cam,
                    [
                        x0 as f32,
                        (top - 0.16).max(0.0) as f32,
                        x1 as f32,
                        (top + 0.01).min(1.0) as f32,
                    ],
                ));
            }
        }
        Self {
            search,
            ..Self::default()
        }
    }
}

/// The smallest y where a vertical line at `x` crosses the polygon (its
/// top edge there), or `None` when it misses.
fn polygon_top(poly: &[[f64; 2]], x: f64) -> Option<f64> {
    let mut top: Option<f64> = None;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
        if x < lo || x > hi || (hi - lo) < 1e-9 {
            continue;
        }
        let y = a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]);
        top = Some(top.map_or(y, |t: f64| t.min(y)));
    }
    top
}

/// A band of rows of one camera's full-resolution luma plane: what the
/// stabilizer reads from a frame (see [`LumaBand::from_plane`]).
#[derive(Debug, Clone, Default)]
pub struct LumaBand {
    /// Full image width, pixels.
    pub width: usize,
    /// Full image height, pixels.
    pub height: usize,
    /// First full-res row held.
    pub row0: usize,
    /// Rows `row0..row0 + data.len() / width`, tightly packed.
    pub data: Vec<u8>,
}

impl LumaBand {
    /// Copy rows `rows` of a `width x height` luma plane.
    pub fn from_plane(
        plane: &[u8],
        width: usize,
        height: usize,
        rows: std::ops::Range<usize>,
    ) -> Option<Self> {
        let (r0, r1) = (rows.start.min(height), rows.end.min(height));
        if width < 4 || r1 < r0 + 4 || plane.len() < r1 * width {
            return None;
        }
        Some(Self {
            width,
            height,
            row0: r0,
            data: plane[r0 * width..r1 * width].to_vec(),
        })
    }

    /// Refill this band with rows `rows` of a `width x height` luma plane,
    /// reusing its buffer (no allocation once it has grown). `false` when
    /// the plane is too small.
    pub fn refill(
        &mut self,
        plane: &[u8],
        width: usize,
        height: usize,
        rows: std::ops::Range<usize>,
    ) -> bool {
        let (r0, r1) = (rows.start.min(height), rows.end.min(height));
        if width < 4 || r1 < r0 + 4 || plane.len() < r1 * width {
            return false;
        }
        self.width = width;
        self.height = height;
        self.row0 = r0;
        self.data.clear();
        self.data.extend_from_slice(&plane[r0 * width..r1 * width]);
        true
    }

    fn view(&self) -> Luma<'_> {
        Luma {
            y: &self.data,
            w: self.width,
            h: self.height,
            row0: self.row0,
            rows: self.data.len() / self.width.max(1),
        }
    }
}

/// A half-resolution grey view of (a band of) a luma plane.
#[derive(Clone, Copy)]
struct Luma<'a> {
    y: &'a [u8],
    w: usize,
    h: usize,
    /// First full-res row in `y`, and how many rows it holds.
    row0: usize,
    rows: usize,
}

impl Luma<'_> {
    fn half_w(&self) -> usize {
        self.w / 2
    }

    fn half_h(&self) -> usize {
        self.h / 2
    }

    /// The half-res region `[x0, x0+w) x [y0, y0+h)`: each pixel the mean
    /// of a 2x2 full-res block, clamped to the held rows and the width.
    fn region(&self, x0: isize, y0: isize, w: usize, h: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h);
        let max_x = self.w as isize - 2;
        let (lo_y, hi_y) = (self.row0 as isize, (self.row0 + self.rows) as isize - 2);
        let inside_x = x0 >= 0 && 2 * (x0 + w as isize) <= max_x;
        for j in 0..h as isize {
            let fy = (2 * (y0 + j)).clamp(lo_y, hi_y.max(lo_y)) as usize - self.row0;
            let r0 = &self.y[fy * self.w..(fy + 1) * self.w];
            let r1 = &self.y[(fy + 1) * self.w..(fy + 2) * self.w];
            if inside_x {
                let base = 2 * x0 as usize;
                for i in 0..w {
                    let x = base + 2 * i;
                    out.push(
                        (u16::from(r0[x])
                            + u16::from(r0[x + 1])
                            + u16::from(r1[x])
                            + u16::from(r1[x + 1])) as f32
                            * 0.25,
                    );
                }
            } else {
                for i in 0..w as isize {
                    let x = (2 * (x0 + i)).clamp(0, max_x) as usize;
                    out.push(
                        (u16::from(r0[x])
                            + u16::from(r0[x + 1])
                            + u16::from(r1[x])
                            + u16::from(r1[x + 1])) as f32
                            * 0.25,
                    );
                }
            }
        }
        out
    }
}

/// Sample `buf` (width `w`) at the patch grid shifted by `(px, py)` from
/// `(MARGIN, MARGIN)` into `out` (bilinear; the weights are the same for
/// every pixel since the whole patch moves by one shift). Returns the
/// samples' mean and variance.
fn warp(buf: &[f32], w: usize, px: f32, py: f32, out: &mut [f32]) -> (f32, f32) {
    let (ix, iy) = (px.floor(), py.floor());
    let (fx, fy) = (px - ix, py - iy);
    let (w00, w10, w01, w11) = (
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        (1.0 - fx) * fy,
        fx * fy,
    );
    let (ox, oy) = (
        (MARGIN as isize + ix as isize) as usize,
        (MARGIN as isize + iy as isize) as usize,
    );
    let (mut sum, mut sq) = (0.0f32, 0.0f32);
    for j in 0..PATCH_H {
        let a = &buf[(oy + j) * w + ox..(oy + j) * w + ox + PATCH_W + 1];
        let b = &buf[(oy + j + 1) * w + ox..(oy + j + 1) * w + ox + PATCH_W + 1];
        let row = &mut out[j * PATCH_W..(j + 1) * PATCH_W];
        for i in 0..PATCH_W {
            let v = w00 * a[i] + w10 * a[i + 1] + w01 * b[i] + w11 * b[i + 1];
            row[i] = v;
            sum += v;
            sq += v * v;
        }
    }
    let n = (PATCH_W * PATCH_H) as f32;
    let mean = sum / n;
    (mean, (sq / n - mean * mean).max(0.0))
}

/// Zero-mean, unit-variance copy (brightness-normalized); `None` when flat.
fn normalized(v: &[f32]) -> Option<Vec<f32>> {
    let n = v.len() as f32;
    let mean = v.iter().sum::<f32>() / n;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
    (var > 1e-3).then(|| {
        let s = var.sqrt();
        v.iter().map(|x| (x - mean) / s).collect()
    })
}

/// Structure tensor `[gxx, gxy, gyy]` (sums) and gradients of a w x h image.
fn gradients(v: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>, [f32; 3]) {
    let mut gx = vec![0.0; w * h];
    let mut gy = vec![0.0; w * h];
    let mut t = [0.0f32; 3];
    for j in 0..h {
        for i in 0..w {
            let at = |i: usize, j: usize| v[j * w + i];
            let dx = if i == 0 {
                at(1, j) - at(0, j)
            } else if i == w - 1 {
                at(i, j) - at(i - 1, j)
            } else {
                0.5 * (at(i + 1, j) - at(i - 1, j))
            };
            let dy = if j == 0 {
                at(i, 1) - at(i, 0)
            } else if j == h - 1 {
                at(i, j) - at(i, j - 1)
            } else {
                0.5 * (at(i, j + 1) - at(i, j - 1))
            };
            gx[j * w + i] = dx;
            gy[j * w + i] = dy;
            t[0] += dx * dx;
            t[1] += dx * dy;
            t[2] += dy * dy;
        }
    }
    (gx, gy, t)
}

/// Smaller eigenvalue of the 2x2 symmetric matrix `[a b; b c]`.
fn min_eig(a: f32, b: f32, c: f32) -> f32 {
    let tr = a + c;
    let det = a * c - b * b;
    let disc = (tr * tr * 0.25 - det).max(0.0).sqrt();
    tr * 0.5 - disc
}

/// A patch's reference template and its tracking state.
struct Template {
    reference: Vec<f32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
    /// Inverse of the (normalized) structure tensor.
    h_inv: [f32; 3],
}

impl Template {
    fn new(patch: &[f32]) -> Option<Self> {
        let reference = normalized(patch)?;
        let (gx, gy, t) = gradients(&reference, PATCH_W, PATCH_H);
        let det = t[0] * t[2] - t[1] * t[1];
        (det.abs() > 1e-6).then(|| Self {
            h_inv: [t[2] / det, -t[1] / det, t[0] / det],
            reference,
            gx,
            gy,
        })
    }

    /// Track the template in `region` (the patch window plus [`MARGIN`]
    /// on each side) from shift `p`; returns the refined shift and the
    /// correlation, or `None` when it leaves the margin. `rounds` counts
    /// the refinement rounds used.
    fn track(&self, region: &[f32], p: (f32, f32), rounds: &mut u64) -> Option<((f32, f32), f32)> {
        let rw = PATCH_W + 2 * MARGIN;
        let lim = MARGIN as f32 - 1.0;
        let (mut px, mut py) = p;
        let mut warped = vec![0.0f32; PATCH_W * PATCH_H];
        let mut corr = 0.0;
        // Starting from the last frame's shift this converges in 2-3
        // rounds; 0.02 half-res px is ~0.001 deg.
        for _ in 0..6 {
            if px.abs() > lim || py.abs() > lim {
                return None;
            }
            *rounds += 1;
            let (mean, var) = warp(region, rw, px, py, &mut warped);
            if var <= 1e-3 {
                return None;
            }
            let inv = 1.0 / var.sqrt();
            let (mut bx, mut by, mut sse) = (0.0f32, 0.0f32, 0.0f32);
            for (((wk, rk), gx), gy) in warped
                .iter()
                .zip(&self.reference)
                .zip(&self.gx)
                .zip(&self.gy)
            {
                let e = (wk - mean) * inv - rk;
                bx += gx * e;
                by += gy * e;
                sse += e * e;
            }
            corr = 1.0 - sse / (2.0 * warped.len() as f32);
            let dx = self.h_inv[0] * bx + self.h_inv[1] * by;
            let dy = self.h_inv[1] * bx + self.h_inv[2] * by;
            px -= dx;
            py -= dy;
            if dx * dx + dy * dy < 4e-4 {
                break;
            }
        }
        (px.abs() <= lim && py.abs() <= lim).then_some(((px, py), corr))
    }
}

/// One tracked background patch.
struct Patch {
    cam: CameraId,
    /// Top-left of the reference window, half-res px.
    x0: usize,
    y0: usize,
    template: Template,
    /// Shift against the current reference, half-res px.
    shift: (f32, f32),
    /// Shift of the current reference against the first one.
    offset: (f32, f32),
    /// Normalized image motion per radian of content rotation about the
    /// panorama x, y, z axes: rows (du, dv), columns axes.
    jac: [[f32; 3]; 2],
    /// Running share of frames this patch disagreed with the fit.
    outlier_rate: f32,
    seen: u32,
    disabled: bool,
}

/// The fast-sway filter: subtracts the slow part (an exponential average
/// over `highpass_secs`) from each measured rotation and caps the result.
/// Frames that couldn't be measured let the correction fade out.
#[derive(Debug, Clone)]
pub struct HighPass {
    secs: f64,
    max_rad: f32,
    slow: Vector3<f32>,
    correction: Vector3<f32>,
}

impl HighPass {
    /// A filter with `config`'s time constant and cap.
    pub fn new(config: &StabilizerConfig) -> Self {
        Self {
            secs: config.highpass_secs,
            max_rad: config.max_correction_deg.to_radians(),
            slow: Vector3::zeros(),
            correction: Vector3::zeros(),
        }
    }

    /// Start over (a new measuring run).
    pub fn reset(&mut self) {
        self.slow = Vector3::zeros();
        self.correction = Vector3::zeros();
    }

    /// The correction for a frame `dt` seconds after the last, measured as
    /// `omega` (`None`: not measured).
    pub fn step(&mut self, omega: Option<Vector3<f32>>, dt: f64) -> Vector3<f32> {
        match omega {
            Some(omega) => {
                let alpha = (dt / self.secs.max(dt)) as f32;
                self.slow += (omega - self.slow) * alpha;
                let mut c = omega - self.slow;
                if c.norm() > self.max_rad {
                    c *= self.max_rad / c.norm();
                }
                self.correction = c;
            }
            None => self.correction *= 0.9,
        }
        self.correction
    }
}

/// One frame of a measuring run, as saved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwayEntry {
    /// Source frame (source time x fps, rounded).
    pub frame: u64,
    /// The measuring run it belongs to (references differ between runs).
    pub run: u64,
    /// The measured content rotation (scaled axis, radians), or `None`
    /// when the frame couldn't be measured (or a run started on it).
    pub omega: Option<[f32; 3]>,
}

/// What a sway file was made with; a file is only used when this matches.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SwaySettings {
    /// The videos (left, right): file name, size and modification time.
    pub videos: Vec<String>,
    /// The calibration, as JSON with numbers rounded to 6 significant
    /// digits and without the field mask (patch geometry depends on it,
    /// but not on rounding noise: a GUI round-trips rig angles through
    /// `f32`). The search area is recorded in [`search`](Self::search).
    pub calibration: serde_json::Value,
    /// The search slots and exclusions, as text.
    pub search: String,
    /// Frames per second of the source.
    pub fps: f64,
    /// Camera sync changes per recording (`frame:offset,...`, see
    /// [`crate::sync`]); empty when one offset holds for the whole match.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sync: String,
}

impl SwaySettings {
    /// These settings with camera sync `changes` (`(left input frame,
    /// offset)`): the right camera's frames, and so the measured sway,
    /// move with them.
    pub fn with_sync(mut self, changes: &[(u64, i64)]) -> Self {
        self.sync = changes
            .iter()
            .map(|(f, o)| format!("{f}:{o}"))
            .collect::<Vec<_>>()
            .join(",");
        self
    }

    /// Settings for `videos` (left, right) with `calibration` and `config`.
    pub fn new(
        videos: &[std::path::PathBuf],
        calibration: &MatchCalibration,
        config: &StabilizerConfig,
        fps: f64,
    ) -> Self {
        let stamp = |p: &std::path::PathBuf| {
            let name = p.file_name().map_or_else(
                || p.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            );
            match std::fs::metadata(p) {
                Ok(m) => {
                    let mtime = m
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map_or(0, |d| d.as_secs());
                    format!("{name}:{}:{mtime}", m.len())
                }
                Err(_) => name,
            }
        };
        Self {
            videos: videos.iter().map(stamp).collect(),
            calibration: calibration_fingerprint(calibration),
            search: format!("{:?} / {:?}", config.search, config.exclude),
            fps: (fps * 1000.0).round() / 1000.0,
            sync: String::new(),
        }
    }
}

/// A calibration as compared by [`SwaySettings`]: JSON, numbers rounded
/// to 6 significant digits, field mask left out.
fn calibration_fingerprint(calibration: &MatchCalibration) -> serde_json::Value {
    fn round(v: serde_json::Value) -> serde_json::Value {
        match v {
            serde_json::Value::Number(n) => match n.as_f64() {
                Some(f) if n.is_f64() => format!("{f:.5e}")
                    .parse::<f64>()
                    .ok()
                    .and_then(serde_json::Number::from_f64)
                    .map_or(serde_json::Value::Number(n), serde_json::Value::Number),
                _ => serde_json::Value::Number(n),
            },
            serde_json::Value::Array(a) => {
                serde_json::Value::Array(a.into_iter().map(round).collect())
            }
            serde_json::Value::Object(o) => {
                serde_json::Value::Object(o.into_iter().map(|(k, v)| (k, round(v))).collect())
            }
            other => other,
        }
    }
    let mut v = serde_json::to_value(calibration).unwrap_or_default();
    if let Some(o) = v.as_object_mut() {
        o.remove("field_roi");
    }
    round(v)
}

const SWAY_FORMAT: &str = "reco-sway";
const SWAY_VERSION: u32 = 1;

#[derive(serde::Serialize, serde::Deserialize)]
struct SwayHeader {
    format: String,
    version: u32,
    settings: SwaySettings,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SwayLine {
    f: u64,
    r: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    w: Option<[f32; 3]>,
}

/// Measured sway saved for reuse: one entry per frame.
#[derive(Debug, Clone, Default)]
pub struct SwayFile {
    /// What it was made with.
    pub settings: Option<SwaySettings>,
    /// Entries by source frame.
    pub entries: std::collections::BTreeMap<u64, SwayEntry>,
}

impl SwayFile {
    /// Read `path`. Fails on I/O errors, another format, or settings that
    /// differ from `want` (another video, calibration or search area).
    pub fn read(path: &std::path::Path, want: &SwaySettings) -> std::io::Result<Self> {
        use std::io::BufRead;
        let bad = |what: String| std::io::Error::new(std::io::ErrorKind::InvalidData, what);
        let mut lines = std::io::BufReader::new(std::fs::File::open(path)?).lines();
        let first = lines.next().ok_or_else(|| bad("empty file".into()))??;
        let header: SwayHeader =
            serde_json::from_str(&first).map_err(|e| bad(format!("bad header: {e}")))?;
        if header.format != SWAY_FORMAT || header.version != SWAY_VERSION {
            return Err(bad(format!("not a {SWAY_FORMAT} v{SWAY_VERSION} file")));
        }
        if header.settings != *want {
            let why = if header.settings.videos != want.videos {
                "other videos"
            } else if header.settings.calibration != want.calibration {
                "another calibration"
            } else if header.settings.search != want.search {
                "another field mask"
            } else {
                "another frame rate"
            };
            return Err(bad(format!("made for {why}")));
        }
        let mut entries = std::collections::BTreeMap::new();
        for (n, line) in lines.enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let l: SwayLine =
                serde_json::from_str(&line).map_err(|e| bad(format!("line {}: {e}", n + 2)))?;
            entries.insert(
                l.f,
                SwayEntry {
                    frame: l.f,
                    run: l.r,
                    omega: l.w,
                },
            );
        }
        Ok(Self {
            settings: Some(header.settings),
            entries,
        })
    }

    /// Whether frames `from..to` are all present.
    pub fn covers(&self, from: u64, to: u64) -> bool {
        to <= from || self.entries.range(from..to).count() as u64 >= to - from
    }

    /// Add `entries` (they replace saved frames with the same number) and
    /// write the file to `path` (through a temporary file).
    pub fn merge_and_write(
        &mut self,
        path: &std::path::Path,
        settings: &SwaySettings,
        entries: &[SwayEntry],
    ) -> std::io::Result<()> {
        use std::io::Write;
        if self.settings.as_ref() != Some(settings) {
            self.entries.clear();
            self.settings = Some(settings.clone());
        }
        for e in entries {
            self.entries.insert(e.frame, *e);
        }
        let tmp = path.with_extension("partial");
        {
            let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
            let header = SwayHeader {
                format: SWAY_FORMAT.into(),
                version: SWAY_VERSION,
                settings: settings.clone(),
            };
            writeln!(w, "{}", serde_json::to_string(&header)?)?;
            for e in self.entries.values() {
                let line = SwayLine {
                    f: e.frame,
                    r: e.run,
                    w: e.omega,
                };
                writeln!(w, "{}", serde_json::to_string(&line)?)?;
            }
            w.flush()?;
        }
        std::fs::rename(&tmp, path)
    }

    /// Per-frame corrections, filtered as during measuring: the filter
    /// starts over with each run and after a gap in frames.
    pub fn corrections(
        &self,
        config: &StabilizerConfig,
    ) -> std::collections::BTreeMap<u64, [f32; 3]> {
        let fps = self.settings.as_ref().map_or(30.0, |s| s.fps).max(1.0);
        let mut hp = HighPass::new(config);
        let mut out = std::collections::BTreeMap::new();
        let mut prev: Option<&SwayEntry> = None;
        for e in self.entries.values() {
            let dt = match prev {
                Some(p) if p.run == e.run && (e.frame - p.frame) as f64 / fps <= 0.5 => {
                    (e.frame - p.frame) as f64 / fps
                }
                _ => {
                    hp.reset();
                    prev = Some(e);
                    out.insert(e.frame, [0.0; 3]);
                    continue;
                }
            };
            let c = hp.step(e.omega.map(|w| Vector3::new(w[0], w[1], w[2])), dt);
            out.insert(e.frame, [c.x, c.y, c.z]);
            prev = Some(e);
        }
        out
    }
}

/// Where a measuring run saves its sway.
#[derive(Debug, Clone)]
pub struct SwaySave {
    /// The sway file (merged into when it matches).
    pub path: std::path::PathBuf,
    /// What the run measures with.
    pub settings: SwaySettings,
}

/// Removes a frame's sway from panorama directions measured in that
/// frame: where they'd be without the sway, matching the stabilized view.
#[derive(Debug, Clone, Copy)]
pub struct Unsway {
    vc: VirtualCamera,
}

impl Unsway {
    /// For the scene a calibration describes (as the pipeline builds it).
    pub fn from_calibration(calibration: &MatchCalibration) -> Self {
        let aspect = calibration.left.width as f32 / calibration.left.height.max(1) as f32;
        let scene = SceneGeometry::from_calibration(calibration, aspect);
        Self::new(&scene.camera_position)
    }

    /// For a virtual camera at `camera_position`.
    pub fn new(camera_position: &[f32; 3]) -> Self {
        Self {
            vc: VirtualCamera::new(camera_position),
        }
    }

    /// (yaw, pitch) in radians with the frame's `correction` (see
    /// [`SwayStabilizer::observe`]) removed.
    pub fn apply(&self, yaw: f32, pitch: f32, correction: [f32; 3]) -> (f32, f32) {
        let axis = Vector3::new(correction[0], correction[1], correction[2]);
        if axis.norm() < 1e-9 {
            return (yaw, pitch);
        }
        let q = UnitQuaternion::from_scaled_axis(axis).inverse();
        let p = self
            .vc
            .direction_to_yaw_pitch(&(q * self.vc.yaw_pitch_to_direction(yaw, pitch)));
        (p.yaw, p.pitch)
    }
}

/// Measures rig sway and returns per-frame corrections.
pub struct SwayStabilizer {
    config: StabilizerConfig,
    calibration: MatchCalibration,
    scene: SceneGeometry,
    fps: f64,
    patches: Vec<Patch>,
    started: bool,
    last_secs: Option<f64>,
    last_refresh: f64,
    filter: HighPass,
    correction: Vector3<f32>,
    /// This run's number (time-based, so runs saved to one file differ).
    run: u64,
    /// Entries recorded for saving.
    record: Vec<SwayEntry>,
    save: Option<SwaySave>,
    frames: u64,
    corrected: u64,
    sum_sq: Vector3<f64>,
    busy: std::time::Duration,
    rounds: u64,
    tracked: u64,
    no_luma_warned: bool,
}

/// How many frames before a chronic outlier patch is dropped.
const OUTLIER_WARMUP: u32 = 150;
/// Outlier share that drops a patch.
const OUTLIER_DROP: f32 = 0.3;

impl SwayStabilizer {
    /// A stabilizer for a rig with `calibration`, at `fps`.
    pub fn new(config: StabilizerConfig, calibration: MatchCalibration, fps: f64) -> Self {
        let aspect = calibration.left.width as f32 / calibration.left.height.max(1) as f32;
        let scene = SceneGeometry::from_calibration(&calibration, aspect);
        let filter = HighPass::new(&config);
        Self {
            config,
            calibration,
            scene,
            fps: fps.max(1.0),
            patches: Vec::new(),
            started: false,
            last_secs: None,
            last_refresh: 0.0,
            filter,
            correction: Vector3::zeros(),
            run: 0,
            record: Vec::new(),
            save: None,
            frames: 0,
            corrected: 0,
            sum_sq: Vector3::zeros(),
            busy: std::time::Duration::ZERO,
            rounds: 0,
            tracked: 0,
            no_luma_warned: false,
        }
    }

    /// Record every frame's measurement and save it to `save` when this
    /// stabilizer is dropped (merged into a matching file).
    pub fn with_save(mut self, save: SwaySave) -> Self {
        self.save = Some(save);
        self
    }

    /// Number of patches in use (not dropped).
    pub fn active_patches(&self) -> usize {
        self.patches.iter().filter(|p| !p.disabled).count()
    }

    /// The full-res rows the stabilizer reads from camera `cam`: its
    /// search slots plus the tracking margin.
    pub fn band_rows(&self, cam: CameraId) -> std::ops::Range<usize> {
        let h = match cam {
            CameraId::Left => self.calibration.left.height,
            CameraId::Right => self.calibration.right.height,
        } as usize;
        let (lo, hi) = self
            .config
            .search
            .iter()
            .filter(|(c, _)| *c == cam)
            .fold((1.0f32, 0.0f32), |(a, b), (_, r)| {
                (a.min(r[1]), b.max(r[3]))
            });
        if lo >= hi {
            return 0..0;
        }
        let pad = 2 * MARGIN + 4;
        let r0 = ((lo * h as f32) as usize).saturating_sub(pad) & !1;
        let r1 = (((hi * h as f32) as usize) + pad).min(h);
        r0..r1
    }

    /// Copy the rows this stabilizer reads out of `frame`; `None` for
    /// frames that aren't CPU-resident (or don't match the calibration).
    pub fn bands(&self, frame: &StereoFrame) -> Option<[LumaBand; 2]> {
        let (ly, ry) = match frame {
            StereoFrame::Yuv420p(p) => (&p.left.y, &p.right.y),
            StereoFrame::Nv12(p) => (&p.left.y, &p.right.y),
            _ => return None,
        };
        let cal = &self.calibration;
        Some([
            LumaBand::from_plane(
                ly,
                cal.left.width as usize,
                cal.left.height as usize,
                self.band_rows(CameraId::Left),
            )?,
            LumaBand::from_plane(
                ry,
                cal.right.width as usize,
                cal.right.height as usize,
                self.band_rows(CameraId::Right),
            )?,
        ])
    }

    /// Measure `frame` at source time `secs` and return the correction:
    /// the content rotation to cancel, as a scaled axis (radians) in the
    /// panorama frame. Zero when it can't tell (and for GPU-resident
    /// frames, with a warning).
    pub fn observe(&mut self, frame: &StereoFrame, secs: Option<f64>) -> [f32; 3] {
        match self.bands(frame) {
            Some(bands) => self.observe_bands(&bands, secs),
            None => {
                if !self.no_luma_warned {
                    log::warn!(
                        "Stabilization: frames are decoded on the GPU, so the sway can't be \
                         measured; stabilization is off"
                    );
                    self.no_luma_warned = true;
                }
                [0.0; 3]
            }
        }
    }

    /// [`observe`](Self::observe) from bands already copied out of a frame
    /// (see [`bands`](Self::bands)).
    pub fn observe_bands(&mut self, bands: &[LumaBand; 2], secs: Option<f64>) -> [f32; 3] {
        let t0 = std::time::Instant::now();
        let out = self.observe_inner(bands, secs);
        self.busy += t0.elapsed();
        out
    }

    fn observe_inner(&mut self, bands: &[LumaBand; 2], secs: Option<f64>) -> [f32; 3] {
        let (lw, lh) = (bands[0].width, bands[0].height);
        let (rw, rh) = (bands[1].width, bands[1].height);
        let views = [bands[0].view(), bands[1].view()];
        let luma = |cam: CameraId| match cam {
            CameraId::Left => Luma { ..views[0] },
            CameraId::Right => Luma { ..views[1] },
        };
        let now = secs.unwrap_or(self.frames as f64 / self.fps);
        self.frames += 1;
        // A jump in time (a cut, a seek) starts over.
        let dt = match self.last_secs {
            Some(last) if (now - last).abs() <= 0.5 => (now - last).max(1e-3),
            Some(_) => {
                self.started = false;
                1.0 / self.fps
            }
            None => 1.0 / self.fps,
        };
        self.last_secs = Some(now);
        let frame = (now * self.fps).round().max(0.0) as u64;
        if !self.started {
            self.start(&luma);
            self.last_refresh = now;
            self.run = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as u64)
                .wrapping_add(frame);
            if self.save.is_some() {
                self.record.push(SwayEntry {
                    frame,
                    run: self.run,
                    omega: None,
                });
            }
            return [0.0; 3];
        }

        // Track every patch.
        let mut obs: Vec<(usize, (f32, f32))> = Vec::new();
        for (k, p) in self.patches.iter_mut().enumerate() {
            if p.disabled {
                continue;
            }
            let img = luma(p.cam);
            let region = img.region(
                p.x0 as isize - MARGIN as isize,
                p.y0 as isize - MARGIN as isize,
                PATCH_W + 2 * MARGIN,
                PATCH_H + 2 * MARGIN,
            );
            self.tracked += 1;
            if let Some((s, corr)) = p.template.track(&region, p.shift, &mut self.rounds)
                && corr >= MIN_CORRELATION
            {
                p.shift = s;
                obs.push((k, (s.0 + p.offset.0, s.1 + p.offset.1)));
            }
        }

        // One rig rotation for all; drop disagreeing patches.
        let fit = self.fit(&obs);
        let measured = fit.as_ref().map(|(w, _)| [w.x, w.y, w.z]);
        match fit {
            Some((omega, inliers)) => {
                for (k, _) in &obs {
                    let p = &mut self.patches[*k];
                    let out = if inliers.contains(k) { 0.0 } else { 1.0 };
                    p.seen += 1;
                    let a = 1.0 / (p.seen.min(OUTLIER_WARMUP) as f32);
                    p.outlier_rate += (out - p.outlier_rate) * a;
                    if p.seen >= OUTLIER_WARMUP && p.outlier_rate > OUTLIER_DROP && !p.disabled {
                        p.disabled = true;
                        log::info!(
                            "Stabilization: dropped a {:?} camera patch at ({}, {}) that moves \
                             on its own ({:.0}% of frames disagree)",
                            p.cam,
                            p.x0 * 2,
                            p.y0 * 2,
                            p.outlier_rate * 100.0
                        );
                    }
                }
                // Tracking from the fit's prediction keeps lost patches near.
                for (k, p) in self.patches.iter_mut().enumerate() {
                    if p.disabled || obs.iter().any(|(j, _)| *j == k) {
                        continue;
                    }
                    let du = p.jac[0][0] * omega.x + p.jac[0][1] * omega.y + p.jac[0][2] * omega.z;
                    let dv = p.jac[1][0] * omega.x + p.jac[1][1] * omega.y + p.jac[1][2] * omega.z;
                    let (hw, hh) = half_dims(p.cam, lw, lh, rw, rh);
                    p.shift = (du * hw as f32 - p.offset.0, dv * hh as f32 - p.offset.1);
                }
                let c = self.filter.step(Some(omega), dt);
                self.correction = c;
                self.corrected += 1;
                self.sum_sq += Vector3::new(
                    f64::from(c.x * c.x),
                    f64::from(c.y * c.y),
                    f64::from(c.z * c.z),
                );
                if now - self.last_refresh >= self.config.reference_refresh_secs {
                    self.refresh(&luma);
                    self.last_refresh = now;
                }
            }
            None => self.correction = self.filter.step(None, dt),
        }
        if self.save.is_some() {
            self.record.push(SwayEntry {
                frame,
                run: self.run,
                omega: measured,
            });
        }
        [self.correction.x, self.correction.y, self.correction.z]
    }

    /// Choose patches and set their references from this frame.
    fn start<'a>(&mut self, luma: &impl Fn(CameraId) -> Luma<'a>) {
        self.patches.clear();
        self.filter.reset();
        self.correction = Vector3::zeros();
        let cams = [CameraId::Left, CameraId::Right];
        for cam in cams {
            let img = luma(cam);
            let (hw, hh) = (img.half_w(), img.half_h());
            let mut chosen: Vec<(f32, usize, usize)> = Vec::new();
            for (_, r) in self.config.search.iter().filter(|(c, _)| *c == cam) {
                // Patch centres range across the slot; the patch (and its
                // tracking margin) must stay inside the picture and the
                // band's height.
                let cx_lo = (r[0] * hw as f32) as usize;
                let cx_hi = (r[2] * hw as f32) as usize;
                let y_lo = ((r[1] * hh as f32) as usize).max(MARGIN);
                let y_hi = ((r[3] * hh as f32) as usize).min(hh.saturating_sub(MARGIN));
                let mut best: Option<(f32, usize, usize)> = None;
                let mut y = y_lo;
                while y + PATCH_H <= y_hi {
                    let mut x = cx_lo.saturating_sub(PATCH_W / 2).max(MARGIN);
                    while x + PATCH_W / 2 <= cx_hi && x + PATCH_W + MARGIN <= hw {
                        if !self.excluded(cam, x, y, hw, hh) {
                            let win = img.region(x as isize, y as isize, PATCH_W, PATCH_H);
                            let (_, _, t) = gradients(&win, PATCH_W, PATCH_H);
                            let n = (PATCH_W * PATCH_H) as f32;
                            let score = min_eig(t[0] / n, t[1] / n, t[2] / n);
                            if score >= self.config.min_texture && best.is_none_or(|b| score > b.0)
                            {
                                best = Some((score, x, y));
                            }
                        }
                        x += SEARCH_STRIDE;
                    }
                    y += SEARCH_STRIDE;
                }
                if let Some(b) = best
                    && !chosen
                        .iter()
                        .any(|c| c.1.abs_diff(b.1) < PATCH_W / 2 && c.2.abs_diff(b.2) < PATCH_H / 2)
                {
                    chosen.push(b);
                }
            }
            chosen.sort_by(|a, b| b.0.total_cmp(&a.0));
            chosen.truncate(self.config.patches_per_camera);
            for (_, x, y) in chosen {
                let win = img.region(x as isize, y as isize, PATCH_W, PATCH_H);
                let Some(template) = Template::new(&win) else {
                    continue;
                };
                let Some(jac) = self.jacobian(cam, x, y, hw, hh) else {
                    continue;
                };
                self.patches.push(Patch {
                    cam,
                    x0: x,
                    y0: y,
                    template,
                    shift: (0.0, 0.0),
                    offset: (0.0, 0.0),
                    jac,
                    outlier_rate: 0.0,
                    seen: 0,
                    disabled: false,
                });
            }
        }
        let n = |c: CameraId| self.patches.iter().filter(|p| p.cam == c).count();
        log::info!(
            "Stabilization: tracking {} background patches (left {}, right {})",
            self.patches.len(),
            n(CameraId::Left),
            n(CameraId::Right)
        );
        self.started = true;
    }

    /// Take new references at the current shifts (lighting changes).
    /// Patches not found this frame carry a predicted shift that can lie
    /// outside the search margin; they keep their old reference.
    fn refresh<'a>(&mut self, luma: &impl Fn(CameraId) -> Luma<'a>) {
        let lim = MARGIN as f32 - 1.0;
        for p in self
            .patches
            .iter_mut()
            .filter(|p| !p.disabled && p.shift.0.abs() <= lim && p.shift.1.abs() <= lim)
        {
            let img = luma(p.cam);
            let rw = PATCH_W + 2 * MARGIN;
            let region = img.region(
                p.x0 as isize - MARGIN as isize,
                p.y0 as isize - MARGIN as isize,
                rw,
                PATCH_H + 2 * MARGIN,
            );
            let mut win = vec![0.0f32; PATCH_W * PATCH_H];
            warp(&region, rw, p.shift.0, p.shift.1, &mut win);
            if let Some(t) = Template::new(&win) {
                p.template = t;
                p.offset = (p.offset.0 + p.shift.0, p.offset.1 + p.shift.1);
                p.shift = (0.0, 0.0);
            }
        }
    }

    fn excluded(&self, cam: CameraId, x: usize, y: usize, hw: usize, hh: usize) -> bool {
        let (x0, y0) = (x as f32 / hw as f32, y as f32 / hh as f32);
        let (x1, y1) = (
            (x + PATCH_W) as f32 / hw as f32,
            (y + PATCH_H) as f32 / hh as f32,
        );
        self.config
            .exclude
            .iter()
            .any(|(c, r)| *c == cam && x0 < r[2] && x1 > r[0] && y0 < r[3] && y1 > r[1])
    }

    /// How the patch centre moves (normalized image units) per radian of
    /// content rotation about each panorama axis.
    fn jacobian(
        &self,
        cam: CameraId,
        x: usize,
        y: usize,
        hw: usize,
        hh: usize,
    ) -> Option<[[f32; 3]; 2]> {
        let u = (x + PATCH_W / 2) as f32 / hw as f32;
        let v = (y + PATCH_H / 2) as f32 / hh as f32;
        let pos = camera_to_panorama(cam, u, v, &self.calibration, &self.scene)?;
        let vc = VirtualCamera::new(&self.scene.camera_position);
        let d = vc.yaw_pitch_to_direction(pos.yaw, pos.pitch);
        let eps = 1e-3f32;
        let mut jac = [[0.0f32; 3]; 2];
        for (k, axis) in [Vector3::x(), Vector3::y(), Vector3::z()]
            .iter()
            .enumerate()
        {
            let q = UnitQuaternion::from_scaled_axis(axis * eps);
            let p2 = vc.direction_to_yaw_pitch(&(q * d));
            let (u2, v2) =
                panorama_to_camera(p2.yaw, p2.pitch, cam, &self.calibration, &self.scene)?;
            jac[0][k] = (u2 - u) / eps;
            jac[1][k] = (v2 - v) / eps;
        }
        Some(jac)
    }

    /// Fit one content rotation to the observed shifts (half-res px),
    /// leaving out disagreeing patches. `None` without enough agreement.
    fn fit(&self, obs: &[(usize, (f32, f32))]) -> Option<(Vector3<f32>, Vec<usize>)> {
        let lw = self.calibration.left.width as usize;
        let lh = self.calibration.left.height as usize;
        let rw = self.calibration.right.width as usize;
        let rh = self.calibration.right.height as usize;
        // Rows in normalized units, scaled to half-res px for residuals.
        let rows: Vec<FitRow> = obs
            .iter()
            .map(|(k, (dx, dy))| {
                let p = &self.patches[*k];
                let (hw, hh) = half_dims(p.cam, lw, lh, rw, rh);
                let (sx, sy) = (hw as f32, hh as f32);
                (
                    *k,
                    [p.jac[0][0] * sx, p.jac[0][1] * sx, p.jac[0][2] * sx],
                    *dx,
                    [p.jac[1][0] * sy, p.jac[1][1] * sy, p.jac[1][2] * sy],
                    *dy,
                )
            })
            .collect();
        let mut use_row: Vec<bool> = vec![true; rows.len()];
        let mut omega = Vector3::zeros();
        for _ in 0..4 {
            let mut n = Matrix3::<f32>::identity() * 1e-3;
            let mut r = Vector3::<f32>::zeros();
            for (i, (_, ax, dx, ay, dy)) in rows.iter().enumerate() {
                if !use_row[i] {
                    continue;
                }
                for (a, d) in [(ax, dx), (ay, dy)] {
                    let a = Vector3::new(a[0], a[1], a[2]);
                    n += a * a.transpose();
                    r += a * *d;
                }
            }
            omega = n.try_inverse()? * r;
            let res: Vec<f32> = rows
                .iter()
                .map(|(_, ax, dx, ay, dy)| {
                    let ex = ax[0] * omega.x + ax[1] * omega.y + ax[2] * omega.z - dx;
                    let ey = ay[0] * omega.x + ay[1] * omega.y + ay[2] * omega.z - dy;
                    (ex * ex + ey * ey).sqrt()
                })
                .collect();
            let mut kept: Vec<f32> = res
                .iter()
                .zip(&use_row)
                .filter(|(_, u)| **u)
                .map(|(r, _)| *r)
                .collect();
            if kept.is_empty() {
                return None;
            }
            kept.sort_by(f32::total_cmp);
            let thresh = (3.0 * kept[kept.len() / 2]).max(0.5);
            let next: Vec<bool> = res.iter().map(|r| *r <= thresh).collect();
            if next == use_row {
                break;
            }
            use_row = next;
        }
        let inliers: Vec<usize> = rows
            .iter()
            .zip(&use_row)
            .filter(|(_, u)| **u)
            .map(|(r, _)| r.0)
            .collect();
        let count = |c: CameraId| {
            inliers
                .iter()
                .filter(|k| self.patches[**k].cam == c)
                .count()
        };
        let (l, r) = (count(CameraId::Left), count(CameraId::Right));
        let has = |c: CameraId| self.patches.iter().any(|p| p.cam == c && !p.disabled);
        let enough = if has(CameraId::Left) && has(CameraId::Right) {
            (l >= self.config.min_patches_per_camera && r >= self.config.min_patches_per_camera)
                || (l.max(r) >= self.config.min_patches_single_camera && l.min(r) == 0)
        } else {
            l + r >= self.config.min_patches_single_camera
        };
        enough.then_some((omega, inliers))
    }
}

/// One patch's rows in the rotation fit: (patch index, horizontal
/// response per radian, horizontal shift, vertical response, vertical
/// shift), in half-res px.
type FitRow = (usize, [f32; 3], f32, [f32; 3], f32);

/// A frame handed to the stabilizer's worker: its number, the copied
/// background rows of both cameras, and its source time.
type StabJob = (u64, [LumaBand; 2], Option<f64>);

/// Runs a [`SwayStabilizer`] on its own thread so the export loop only
/// copies the background rows out of each frame (well under a
/// millisecond) instead of measuring them.
///
/// Frames are numbered in submission order. [`wait`](Self::wait) returns
/// a given frame's correction (blocking until the worker has it), used
/// where the frame renders later (the lookahead loop);
/// [`latest`](Self::latest) returns the newest available without waiting
/// (at most a frame or two behind), used when rendering right away and
/// for mapping detections.
pub struct BackgroundStabilizer {
    jobs: Option<std::sync::mpsc::SyncSender<StabJob>>,
    results: std::sync::mpsc::Receiver<(u64, [f32; 3])>,
    /// Row buffers the worker is done with, for reuse.
    spare: std::sync::mpsc::Receiver<[LumaBand; 2]>,
    done: std::collections::BTreeMap<u64, [f32; 3]>,
    latest: (u64, [f32; 3]),
    next: u64,
    rows: [std::ops::Range<usize>; 2],
    dims: [(usize, usize); 2],
    worker: Option<std::thread::JoinHandle<()>>,
    no_luma_warned: bool,
    /// The worker ended early (it panicked); later frames get no correction.
    stopped: bool,
    /// Export-loop time spent copying rows and waiting for results.
    copy_time: std::time::Duration,
    wait_time: std::time::Duration,
}

impl BackgroundStabilizer {
    /// Start a worker measuring sway for a rig with `calibration`.
    pub fn new(config: StabilizerConfig, calibration: MatchCalibration, fps: f64) -> Self {
        Self::with(SwayStabilizer::new(config, calibration, fps))
    }

    /// Start a worker running `stab` (e.g. one that saves its sway).
    pub fn with(mut stab: SwayStabilizer) -> Self {
        let calibration = stab.calibration.clone();
        let rows = [
            stab.band_rows(CameraId::Left),
            stab.band_rows(CameraId::Right),
        ];
        // A few frames of slack; beyond that the loop waits for the worker.
        let (jobs, job_rx) = std::sync::mpsc::sync_channel::<StabJob>(8);
        let (res_tx, results) = std::sync::mpsc::channel();
        let (spare_tx, spare) = std::sync::mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("reco-stabilize".into())
            .spawn(move || {
                while let Ok((seq, bands, secs)) = job_rx.recv() {
                    let c = stab.observe_bands(&bands, secs);
                    if res_tx.send((seq, c)).is_err() {
                        break;
                    }
                    let _ = spare_tx.send(bands);
                }
            })
            .ok();
        Self {
            jobs: Some(jobs),
            results,
            spare,
            done: std::collections::BTreeMap::new(),
            latest: (0, [0.0; 3]),
            next: 0,
            rows,
            dims: [
                (
                    calibration.left.width as usize,
                    calibration.left.height as usize,
                ),
                (
                    calibration.right.width as usize,
                    calibration.right.height as usize,
                ),
            ],
            worker,
            no_luma_warned: false,
            stopped: false,
            copy_time: std::time::Duration::ZERO,
            wait_time: std::time::Duration::ZERO,
        }
    }

    /// Hand `frame` (at source time `secs`) to the worker; returns its
    /// number, or `None` when it can't be measured (GPU-resident frames).
    pub fn submit(&mut self, frame: &StereoFrame, secs: Option<f64>) -> Option<u64> {
        let (ly, ry) = match frame {
            StereoFrame::Yuv420p(p) => (&p.left.y, &p.right.y),
            StereoFrame::Nv12(p) => (&p.left.y, &p.right.y),
            _ => {
                if !self.no_luma_warned {
                    log::warn!(
                        "Stabilization: frames are decoded on the GPU, so the sway can't be \
                         measured; stabilization is off"
                    );
                    self.no_luma_warned = true;
                }
                return None;
            }
        };
        let t0 = std::time::Instant::now();
        let mut bands = self.spare.try_recv().unwrap_or_default();
        for (k, plane) in [ly, ry].into_iter().enumerate() {
            let (w, h) = self.dims[k];
            if !bands[k].refill(plane, w, h, self.rows[k].clone()) {
                return None;
            }
        }
        self.copy_time += t0.elapsed();
        let seq = self.next;
        self.next += 1;
        self.jobs.as_ref()?.send((seq, bands, secs)).ok()?;
        Some(seq)
    }

    fn drain(&mut self) {
        loop {
            match self.results.try_recv() {
                Ok((seq, c)) => self.store(seq, c),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.mark_stopped();
                    break;
                }
            }
        }
    }

    fn mark_stopped(&mut self) {
        if !self.stopped {
            log::warn!(
                "Stabilization stopped (the worker ended early); the rest is not stabilized"
            );
        }
        self.stopped = true;
    }

    fn store(&mut self, seq: u64, c: [f32; 3]) {
        self.done.insert(seq, c);
        if seq >= self.latest.0 {
            self.latest = (seq, c);
        }
        // Keep a few seconds of results for the lookahead loop.
        while self.done.len() > 1024 {
            self.done.pop_first();
        }
    }

    /// The newest correction available, without waiting.
    pub fn latest(&mut self) -> [f32; 3] {
        self.drain();
        if self.stopped {
            [0.0; 3]
        } else {
            self.latest.1
        }
    }

    /// Frame `seq`'s correction, waiting for the worker if needed (zero if
    /// the worker has stopped: a stale correction would tilt the view).
    pub fn wait(&mut self, seq: u64) -> [f32; 3] {
        self.drain();
        let t0 = std::time::Instant::now();
        while !self.done.contains_key(&seq) && seq < self.next {
            match self.results.recv() {
                Ok((s, c)) => self.store(s, c),
                Err(_) => {
                    self.mark_stopped();
                    break;
                }
            }
        }
        self.wait_time += t0.elapsed();
        self.done.get(&seq).copied().unwrap_or([0.0; 3])
    }
}

impl Drop for BackgroundStabilizer {
    fn drop(&mut self) {
        // Closing the job channel ends the worker (which logs its summary).
        self.jobs = None;
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        if self.next > 0 {
            let per = |d: std::time::Duration| d.as_secs_f64() * 1000.0 / self.next as f64;
            log::info!(
                "Stabilization: the export loop spent {:.2} ms per frame on it \
                 (copying rows {:.2} ms, waiting for results {:.2} ms)",
                per(self.copy_time + self.wait_time),
                per(self.copy_time),
                per(self.wait_time)
            );
        }
    }
}

/// Saved sway replayed by source time (see [`SwayFile::corrections`]).
pub struct SavedSway {
    corrections: std::collections::BTreeMap<u64, [f32; 3]>,
    fps: f64,
    last: [f32; 3],
    missing: u64,
    used: u64,
}

impl SavedSway {
    /// Replay `corrections` (by source frame) for a `fps` source.
    pub fn new(corrections: std::collections::BTreeMap<u64, [f32; 3]>, fps: f64) -> Self {
        Self {
            corrections,
            fps: fps.max(1.0),
            last: [0.0; 3],
            missing: 0,
            used: 0,
        }
    }

    fn at(&mut self, secs: Option<f64>) -> [f32; 3] {
        let c = secs
            .map(|s| (s * self.fps).round().max(0.0) as u64)
            .and_then(|f| self.corrections.get(&f).copied());
        match c {
            Some(_) => self.used += 1,
            None => self.missing += 1,
        }
        self.last = c.unwrap_or([0.0; 3]);
        self.last
    }
}

impl Drop for SavedSway {
    fn drop(&mut self) {
        if self.missing > 0 {
            log::warn!(
                "Stabilization: {} of {} frames had no saved sway (not stabilized)",
                self.missing,
                self.missing + self.used
            );
        } else if self.used > 0 {
            log::info!(
                "Stabilization: replayed saved sway for {} frames",
                self.used
            );
        }
    }
}

/// Where per-frame sway corrections come from: measured on a worker, or
/// replayed from a sway file.
pub enum SwayCorrections {
    /// Measured during the export.
    Live(BackgroundStabilizer),
    /// Replayed from a saved file.
    Saved(SavedSway),
}

impl SwayCorrections {
    /// Hand over the frame just pulled (at source time `secs`); returns
    /// its number for [`wait`](Self::wait).
    pub fn submit(&mut self, frame: &StereoFrame, secs: Option<f64>) -> Option<u64> {
        match self {
            Self::Live(b) => b.submit(frame, secs),
            Self::Saved(s) => {
                s.at(secs);
                secs.map(|t| (t * s.fps).round().max(0.0) as u64)
            }
        }
    }

    /// The newest correction available.
    pub fn latest(&mut self) -> [f32; 3] {
        match self {
            Self::Live(b) => b.latest(),
            Self::Saved(s) => s.last,
        }
    }

    /// The correction for the frame numbered `seq`.
    pub fn wait(&mut self, seq: u64) -> [f32; 3] {
        match self {
            Self::Live(b) => b.wait(seq),
            Self::Saved(s) => s.corrections.get(&seq).copied().unwrap_or([0.0; 3]),
        }
    }
}

fn half_dims(cam: CameraId, lw: usize, lh: usize, rw: usize, rh: usize) -> (usize, usize) {
    match cam {
        CameraId::Left => (lw / 2, lh / 2),
        CameraId::Right => (rw / 2, rh / 2),
    }
}

impl Drop for SwayStabilizer {
    fn drop(&mut self) {
        if let Some(save) = self.save.take()
            && !self.record.is_empty()
        {
            let mut file = SwayFile::read(&save.path, &save.settings).unwrap_or_default();
            match file.merge_and_write(&save.path, &save.settings, &self.record) {
                Ok(()) => log::info!(
                    "Stabilization: saved the sway of {} frames to {} ({} in the file)",
                    self.record.len(),
                    save.path.display(),
                    file.entries.len()
                ),
                Err(e) => log::warn!(
                    "Stabilization: couldn't save the sway to {}: {e}",
                    save.path.display()
                ),
            }
        }
        if self.frames == 0 || !self.started {
            return;
        }
        let n = self.corrected.max(1) as f64;
        let rms = |v: f64| (v / n).sqrt().to_degrees();
        log::info!(
            "Stabilization: corrected {} of {} frames with {} patches ({} dropped); \
             correction rms x {:.3} / y {:.3} / z {:.3} deg; {:.2} ms per frame \
             ({:.1} refinement rounds per patch)",
            self.corrected,
            self.frames,
            self.active_patches(),
            self.patches.len() - self.active_patches(),
            rms(self.sum_sq.x),
            rms(self.sum_sq.y),
            rms(self.sum_sq.z),
            self.busy.as_secs_f64() * 1000.0 / self.frames as f64,
            self.rounds as f64 / self.tracked.max(1) as f64,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured test image: sum of sines plus blobs.
    fn texture(w: usize, h: usize, dx: f32, dy: f32) -> Vec<f32> {
        (0..h)
            .flat_map(|j| {
                (0..w).map(move |i| {
                    let (x, y) = (i as f32 - dx, j as f32 - dy);
                    128.0
                        + 40.0 * (x * 0.31).sin() * (y * 0.23).cos()
                        + 30.0 * ((x * 0.07 + y * 0.11).sin())
                        + 20.0 * ((x * 0.53 - y * 0.41).cos())
                })
            })
            .collect()
    }

    #[test]
    fn tracks_a_subpixel_shift() {
        let rw = PATCH_W + 2 * MARGIN;
        let rh = PATCH_H + 2 * MARGIN;
        let reference = texture(rw, rh, 0.0, 0.0);
        let window: Vec<f32> = (0..PATCH_H)
            .flat_map(|j| (0..PATCH_W).map(move |i| (i, j)))
            .map(|(i, j)| reference[(j + MARGIN) * rw + i + MARGIN])
            .collect();
        let t = Template::new(&window).unwrap();
        // Content moved by (+1.7, -0.6) px, and is 20% brighter.
        let moved: Vec<f32> = texture(rw, rh, 1.7, -0.6)
            .iter()
            .map(|v| v * 1.2 + 5.0)
            .collect();
        let ((sx, sy), corr) = t.track(&moved, (0.0, 0.0), &mut 0).unwrap();
        assert!(
            (sx - 1.7).abs() < 0.05 && (sy + 0.6).abs() < 0.05,
            "{sx}, {sy}"
        );
        assert!(corr > 0.95);
    }

    #[test]
    fn refresh_keeps_patches_predicted_outside_the_margin() {
        use crate::calibration::{CameraParams, PlaneLayout};
        let cam = CameraParams {
            width: 512,
            height: 256,
            fx: 300.0,
            fy: 300.0,
            cx: 256.0,
            cy: 128.0,
            d: [0.0; 4],
        };
        let cal = MatchCalibration {
            left: cam.clone(),
            right: cam,
            layout: PlaneLayout {
                camera_axis_offset: 0.24,
                intersect: 0.54,
                x_ty: 0.0,
                x_rz: 0.0,
                z_rx: 0.0,
                x_rx: 0.0,
                z_rz: 0.0,
            },
            rig_tilt: 0.0,
            rig_roll: 0.0,
            sync_offset: 0,
            field_roi: None,
            lens_correction_amount: 1.0,
            blend_width: 0.05,
            rig: None,
        };
        let mut stab = SwayStabilizer::new(StabilizerConfig::default(), cal, 30.0);
        // Full-res luma whose half-res is the test texture.
        let half = texture(256, 128, 0.0, 0.0);
        let y: Vec<u8> = (0..256)
            .flat_map(|j| (0..512).map(move |i| (j, i)))
            .map(|(j, i)| half[(j / 2) * 256 + i / 2] as u8)
            .collect();
        let luma = |_: CameraId| Luma {
            y: &y,
            w: 512,
            h: 256,
            row0: 0,
            rows: 256,
        };
        let (x0, y0) = (40usize, 30usize);
        let window: Vec<f32> = (0..PATCH_H)
            .flat_map(|j| (0..PATCH_W).map(move |i| (i, j)))
            .map(|(i, j)| half[(y0 + j) * 256 + x0 + i])
            .collect();
        for shift in [(0.5, -0.5), (-25.0, -20.0)] {
            stab.patches.push(Patch {
                cam: CameraId::Left,
                x0,
                y0,
                template: Template::new(&window).unwrap(),
                shift,
                offset: (0.0, 0.0),
                jac: [[0.0; 3]; 2],
                outlier_rate: 0.0,
                seen: 0,
                disabled: false,
            });
        }
        // Used to index out of the region for the second (lost) patch.
        stab.refresh(&luma);
        assert_eq!(stab.patches[0].shift, (0.0, 0.0));
        assert_eq!(stab.patches[0].offset, (0.5, -0.5));
        assert_eq!(stab.patches[1].shift, (-25.0, -20.0));
        assert_eq!(stab.patches[1].offset, (0.0, 0.0));
    }

    #[test]
    fn search_bands_sit_above_the_field_mask() {
        let roi = FieldRoi {
            goals: Vec::new(),
            left: vec![[0.0, 0.5], [1.0, 0.3], [1.0, 0.9], [0.0, 0.9]],
            right: vec![],
        };
        let cfg = StabilizerConfig::from_field_roi(Some(&roi));
        let left: Vec<&[f32; 4]> = cfg
            .search
            .iter()
            .filter(|(c, _)| *c == CameraId::Left)
            .map(|(_, r)| r)
            .collect();
        assert_eq!(left.len(), 10);
        // The far edge rises from 0.5 (left) to 0.3 (right).
        assert!(left[0][3] > left[9][3]);
        for r in &left {
            let mid = 0.5 * (r[0] + r[2]);
            let top = 0.5 - 0.2 * mid;
            assert!(r[3] <= top + 0.011 && r[1] >= top - 0.161, "{r:?} vs {top}");
        }
        // No mask for the right camera: a default band.
        assert_eq!(
            cfg.search
                .iter()
                .filter(|(c, _)| *c == CameraId::Right)
                .count(),
            10
        );
    }

    #[test]
    fn luma_band_region_matches_the_full_plane() {
        let (w, h) = (64usize, 48usize);
        let plane: Vec<u8> = (0..w * h)
            .map(|k| ((k * 7 + k / w * 13) % 251) as u8)
            .collect();
        let full = LumaBand::from_plane(&plane, w, h, 0..h).unwrap();
        let band = LumaBand::from_plane(&plane, w, h, 10..40).unwrap();
        let a = full.view().region(3, 6, 20, 10);
        let b = band.view().region(3, 6, 20, 10);
        assert_eq!(a, b);
        // Half-res pixel (3, 6) = mean of full-res (6..8, 12..14).
        let m = (u16::from(plane[12 * w + 6])
            + u16::from(plane[12 * w + 7])
            + u16::from(plane[13 * w + 6])
            + u16::from(plane[13 * w + 7])) as f32
            * 0.25;
        assert_eq!(a[0], m);
    }

    #[test]
    fn sway_file_round_trips_and_replays_the_same_filter() {
        let cfg = StabilizerConfig::default();
        let settings = SwaySettings {
            videos: vec!["l.mp4:1:2".into(), "r.mp4:1:2".into()],
            calibration: serde_json::json!({"a": 1}),
            search: "x".into(),
            fps: 30.0,
            sync: String::new(),
        };
        // A run: a 1.6 Hz sway on a slow drift, one unmeasured frame.
        let entries: Vec<SwayEntry> = (0..300u64)
            .map(|f| {
                let t = f as f32 / 30.0;
                SwayEntry {
                    frame: 100 + f,
                    run: 7,
                    omega: (f != 0 && f != 150).then_some([
                        0.003 * (t * 10.0).sin() + 0.0005 * t,
                        0.0,
                        0.001,
                    ]),
                }
            })
            .collect();
        // Live filtering of the same run.
        let mut hp = HighPass::new(&cfg);
        let live: Vec<[f32; 3]> = entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                if i == 0 {
                    hp.reset();
                    return [0.0; 3];
                }
                let c = hp.step(e.omega.map(|w| Vector3::new(w[0], w[1], w[2])), 1.0 / 30.0);
                [c.x, c.y, c.z]
            })
            .collect();
        let dir = std::env::temp_dir().join(format!("reco_sway_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t_sway.jsonl");
        let mut file = SwayFile::default();
        file.merge_and_write(&path, &settings, &entries).unwrap();
        let read = SwayFile::read(&path, &settings).unwrap();
        assert!(read.covers(100, 400) && !read.covers(100, 401));
        let replayed = read.corrections(&cfg);
        for (e, l) in entries.iter().zip(&live) {
            let r = replayed[&e.frame];
            assert!((0..3).all(|k| (r[k] - l[k]).abs() < 1e-7), "{}", e.frame);
        }
        // Other settings: refused.
        let other = SwaySettings {
            search: "y".into(),
            ..settings.clone()
        };
        assert!(SwayFile::read(&path, &other).is_err());
        // A camera sync change makes it another measurement too.
        let resynced = settings.with_sync(&[(0, 0), (5000, 3)]);
        assert_eq!(resynced.sync, "0:0,5000:3");
        assert!(SwayFile::read(&path, &resynced).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn sway_settings_ignore_f32_round_trips_of_the_calibration() {
        let cam = |fx: f64| crate::calibration::CameraParams {
            width: 2688,
            height: 1520,
            fx,
            fy: 1620.45,
            cx: 1420.72,
            cy: 709.03,
            d: [-0.1, 0.01, 0.0, 0.0],
        };
        let mut cal = MatchCalibration {
            left: cam(1619.3879),
            right: cam(1594.7),
            layout: crate::calibration::PlaneLayout {
                camera_axis_offset: 0.24,
                intersect: 0.54,
                x_ty: 0.0,
                x_rz: 0.0,
                z_rx: 0.0,
                x_rx: 0.0,
                z_rz: 0.0,
            },
            rig_tilt: 0.19515957389528743,
            rig_roll: -0.2594194039567297,
            sync_offset: 0,
            field_roi: None,
            lens_correction_amount: 1.0,
            blend_width: 0.05,
            rig: None,
        };
        let cfg = StabilizerConfig::default();
        let a = SwaySettings::new(&[], &cal, &cfg, 30.0);
        cal.rig_tilt = f64::from(cal.rig_tilt as f32);
        cal.rig_roll = f64::from((cal.rig_roll.to_degrees() as f32).to_radians());
        let b = SwaySettings::new(&[], &cal, &cfg, 30.0);
        assert_eq!(a, b);
        cal.rig_tilt += 0.01;
        assert_ne!(a, SwaySettings::new(&[], &cal, &cfg, 30.0));
    }

    #[test]
    fn polygon_top_finds_the_upper_edge() {
        let p = [[0.0, 0.5], [1.0, 0.3], [1.0, 0.9], [0.0, 0.9]];
        assert!((polygon_top(&p, 0.5).unwrap() - 0.4).abs() < 1e-9);
        assert!(polygon_top(&p, 1.5).is_none());
    }
}
