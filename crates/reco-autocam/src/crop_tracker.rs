//! Crop ball tracking: run the ball model on a native-resolution crop
//! around the tracked ball instead of on the whole, downscaled frame.
//!
//! A far ball is 8-11 px wide in a 2688 px camera frame. Shrunk into a
//! 1280 model input it is 4-5 px and often missed; in a 640x640 crop at
//! native resolution it keeps every pixel, and the 640 model costs about
//! a fifth of the 1280 one. [`CropBallDetector`] wraps the two ball
//! models and decides, per camera and detection step, what to run:
//!
//! - **No confident track** (no hit >= [`CropTrackerConfig::strong_conf`]
//!   within [`CropTrackerConfig::max_age_secs`]): the 1280 model on the
//!   whole frame. Only a confident hit starts a track.
//! - **Tracking a small ball**: the 640 model on a crop centred on the
//!   predicted position (last position plus velocity). The detection
//!   nearest the prediction within [`gate_px`](CropTrackerConfig::gate_px)
//!   is accepted if it is confident, or if it is weak but within
//!   [`weak_gate_px`](CropTrackerConfig::weak_gate_px). Only confident
//!   hits keep the track alive.
//! - **Tracking a big ball** (near the camera, wider than
//!   [`big_ball_px`](CropTrackerConfig::big_ball_px)): the 640 model on
//!   the whole frame - a big ball is easy to see shrunk, and a crop
//!   could clip it.
//! - **Every [`check_every`](CropTrackerConfig::check_every)-th step**
//!   while tracking, the 1280 model also looks at the whole frame. A
//!   confident ball there that the crop missed, or one far from the
//!   crop's pick with a higher score, restarts the track there. This is
//!   how a track that locked onto the wrong thing recovers.
//! - **The other camera holds the ball**: a camera without a track
//!   searches its whole frame only every
//!   [`idle_check_every`](CropTrackerConfig::idle_check_every)-th step
//!   while the other camera tracks a confident ball that is not near
//!   anything this camera sees (needs the camera mapper). The ball is
//!   usually in one camera only, and without this rule the other camera
//!   ran the 1280 model on every step: about half of all model runs.
//!   A ball within [`handoff_px`](CropTrackerConfig::handoff_px) of this
//!   camera's view keeps it searching every step, for the hand-over.
//! - **Static objects** (cones, spare balls) are learned online, see
//!   [`CropStaticConfig`]: a spot keeps being detected while the tracker
//!   holds a confident ball somewhere else. Detections there are ignored.
//!
//! Each step returns at most one ball per camera: the accepted pick, or
//! failing that the top detection (so the downstream ball tracker still
//! sees a candidate). Pixel distances are tuned on 2688 px wide frames
//! and scale with the frame width.
//!
//! Benchmarked against hand-labelled frames (5 clips, 164 balls) this
//! found 55% of balls with 77% of picks right at score >= 0.25, against
//! 45% / 63% for the whole frame at 1280, at about 57% of the detection
//! time.
//!
//! Cropping needs CPU-resident frames ([`DetectorFrame::Cpu`]). Any other
//! frame kind goes to the 1280 model unchanged.

use std::time::Instant;

use reco_core::detect::detector::{
    CameraId, ChromaFormat, Detection, DetectorError, DetectorFrame, RawFrame, UnifiedDetector,
};

/// Maps a normalized point in one camera to the same scene point in the
/// other camera (normalized), or `None` when it is outside that camera.
pub type CameraMapper = Box<dyn Fn(CameraId, f32, f32) -> Option<(f32, f32)> + Send>;

/// Frame width the pixel distances in [`CropTrackerConfig`] and
/// [`CropStaticConfig`] are tuned for; they scale with the actual width.
pub const REFERENCE_WIDTH: f32 = 2688.0;

/// Tuning for [`CropBallDetector`]. Pixel values refer to a
/// [`REFERENCE_WIDTH`]-wide frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CropTrackerConfig {
    /// Score a hit needs to start or keep a track.
    pub strong_conf: f32,
    /// Lowest score considered at all (the ball confidence setting).
    pub track_conf: f32,
    /// A track without a confident hit for this long (seconds) is lost.
    pub max_age_secs: f64,
    /// Detections farther than this from the prediction are ignored.
    pub gate_px: f32,
    /// A weak hit (below `strong_conf`) counts only this close to the
    /// prediction.
    pub weak_gate_px: f32,
    /// A tracked ball wider than this uses the whole frame (640 model).
    pub big_ball_px: f32,
    /// A whole-frame ball this far from the crop's pick (and scoring
    /// higher) restarts the track.
    pub reseed_px: f32,
    /// Whole-frame check every Nth step while tracking.
    pub check_every: u32,
    /// Whole-frame search every Nth step in a camera without a track
    /// while the other camera tracks a ball away from this camera's view.
    /// 0 searches every step. Aligned with `check_every` steps when equal.
    pub idle_check_every: u32,
    /// A ball in the other camera this close (in that camera's pixels)
    /// to a point this camera sees keeps this camera searching every
    /// step, so a ball crossing over is picked up at once.
    pub handoff_px: f32,
    /// Velocity is reset after a gap between hits longer than this.
    pub max_velocity_gap_secs: f64,
    /// Online static-object rejection; `None` disables it.
    pub static_spots: Option<CropStaticConfig>,
}

impl Default for CropTrackerConfig {
    fn default() -> Self {
        Self {
            strong_conf: 0.25,
            track_conf: 0.10,
            max_age_secs: 1.0,
            gate_px: 250.0,
            weak_gate_px: 80.0,
            big_ball_px: 24.0,
            reseed_px: 100.0,
            check_every: 5,
            idle_check_every: 5,
            handoff_px: 300.0,
            max_velocity_gap_secs: 0.5,
            static_spots: Some(CropStaticConfig::default()),
        }
    }
}

/// Online static-object rejection for [`CropBallDetector`].
///
/// A detection is evidence that its spot is static when, at the same
/// step, the tracker holds a confident ball somewhere else: farther than
/// [`away_px`](Self::away_px) in the same camera, or in the other camera
/// and not mapping to within [`away_other_px`](Self::away_other_px) of
/// the spot. A spot (grid cell, neighbours merged) with evidence at
/// [`min_steps`](Self::min_steps) steps spread over at least
/// [`min_span_secs`](Self::min_span_secs) becomes static. A ball waiting
/// for a set piece collects no evidence while nothing else is tracked.
///
/// A second rule needs no ball elsewhere: anything detected within
/// [`still_radius_px`](Self::still_radius_px) of one point for
/// [`still_secs`](Self::still_secs), with no gap longer than
/// [`still_gap_secs`](Self::still_gap_secs), is static too. It catches
/// a cone the tracker itself is following. A real ball resting that
/// long (a long stoppage) is caught as well, so these spots are
/// forgotten after only [`still_expire_secs`](Self::still_expire_secs)
/// without a detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CropStaticConfig {
    /// Grid cell size, px.
    pub cell_px: f32,
    /// Same-camera ball distance that counts as "elsewhere", px.
    pub away_px: f32,
    /// Other-camera ball distance (mapped) that counts as "elsewhere", px.
    pub away_other_px: f32,
    /// Steps with evidence needed.
    pub min_steps: usize,
    /// The evidence must span at least this long, seconds.
    pub min_span_secs: f64,
    /// Evidence older than this is dropped, seconds.
    pub window_secs: f64,
    /// A static spot with no detection for this long is forgotten
    /// (a spare ball picked up), seconds.
    pub expire_secs: f64,
    /// How long something must stay in one place to be static without
    /// a ball elsewhere, seconds. `0` turns this rule off.
    pub still_secs: f64,
    /// How far detections may scatter and still be "one place", px.
    pub still_radius_px: f32,
    /// A gap without a detection longer than this restarts the
    /// still-time count, seconds.
    pub still_gap_secs: f64,
    /// A spot found by the still rule with no detection for this long
    /// is forgotten, seconds.
    pub still_expire_secs: f64,
}

impl Default for CropStaticConfig {
    fn default() -> Self {
        Self {
            cell_px: 40.0,
            away_px: 100.0,
            away_other_px: 150.0,
            min_steps: 8,
            min_span_secs: 3.0,
            window_secs: 10.0,
            expire_secs: 60.0,
            still_secs: 20.0,
            still_radius_px: 6.0,
            still_gap_secs: 10.0,
            still_expire_secs: 10.0,
        }
    }
}

/// A ball candidate in frame pixels.
#[derive(Debug, Clone, Copy)]
struct Cand {
    x: f32,
    y: f32,
    w: f32,
    conf: f32,
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// Something seen in one place, for the still rule.
#[derive(Debug, Clone, Copy)]
struct Still {
    /// Where it was first seen, px.
    x: f32,
    y: f32,
    /// First and latest time it was seen there.
    first: f64,
    last: f64,
    /// Steps it was seen on.
    hits: usize,
}

/// Static spots of one camera.
#[derive(Debug, Default)]
struct StaticMap {
    /// Cell -> times of the steps with evidence.
    evidence: Vec<((i32, i32), Vec<f64>)>,
    /// Things seen in one place (still rule).
    still: Vec<Still>,
    /// Cell -> last time something was detected on it, and how long it
    /// is kept without a detection.
    statics: Vec<((i32, i32), f64, f64)>,
}

impl StaticMap {
    fn cell(c: &Cand, cell_px: f32) -> (i32, i32) {
        (
            (c.x / cell_px).floor() as i32,
            (c.y / cell_px).floor() as i32,
        )
    }

    fn near(a: (i32, i32), b: (i32, i32)) -> bool {
        (a.0 - b.0).abs() <= 1 && (a.1 - b.1).abs() <= 1
    }

    fn is_static(&self, c: &Cand, t: f64, cfg: &CropStaticConfig) -> bool {
        let cell = Self::cell(c, cfg.cell_px);
        self.statics
            .iter()
            .any(|&(k, last, keep)| Self::near(k, cell) && t - last <= keep)
    }

    /// The still rule: count `c` towards the thing seen at its place.
    /// Returns whether that thing has now been there long enough.
    fn observe_still(&mut self, t: f64, c: &Cand, cfg: &CropStaticConfig, px: f32) -> bool {
        let radius = cfg.still_radius_px * px;
        match self
            .still
            .iter_mut()
            .find(|s| dist((s.x, s.y), (c.x, c.y)) <= radius)
        {
            Some(s) => {
                if t - s.last > cfg.still_gap_secs {
                    *s = Still {
                        x: c.x,
                        y: c.y,
                        first: t,
                        last: t,
                        hits: 1,
                    };
                } else if s.last != t {
                    s.last = t;
                    s.hits += 1;
                }
                s.last - s.first >= cfg.still_secs && s.hits >= cfg.min_steps
            }
            None => {
                self.still.push(Still {
                    x: c.x,
                    y: c.y,
                    first: t,
                    last: t,
                    hits: 1,
                });
                false
            }
        }
    }

    /// Record the step's detections (see [`CropStaticConfig`]).
    fn observe(
        &mut self,
        t: f64,
        seen: &[Cand],
        here: Option<(f32, f32)>,
        other: Option<(f32, f32)>,
        cfg: &CropStaticConfig,
        px: f32,
    ) -> usize {
        self.statics.retain(|&(_, last, keep)| t - last <= keep);
        let mut new_spots = 0;
        for c in seen {
            let cell = Self::cell(c, cfg.cell_px);
            if let Some(s) = self
                .statics
                .iter_mut()
                .find(|(k, _, _)| Self::near(*k, cell))
            {
                s.1 = t;
                continue;
            }
            if cfg.still_secs > 0.0 && self.observe_still(t, c, cfg, px) {
                self.still
                    .retain(|s| dist((s.x, s.y), (c.x, c.y)) > cfg.still_radius_px * px);
                self.statics.push((cell, t, cfg.still_expire_secs));
                new_spots += 1;
                continue;
            }
            if here.is_none() && other.is_none() {
                continue;
            }
            if here.is_some_and(|b| dist((c.x, c.y), b) <= cfg.away_px * px) {
                continue;
            }
            if other.is_some_and(|b| dist((c.x, c.y), b) <= cfg.away_other_px * px) {
                continue;
            }
            let idx = match self.evidence.iter().position(|(k, _)| Self::near(*k, cell)) {
                Some(i) => i,
                None => {
                    self.evidence.push((cell, Vec::new()));
                    self.evidence.len() - 1
                }
            };
            let ev = &mut self.evidence[idx].1;
            if ev.last() != Some(&t) {
                ev.push(t);
            }
            ev.retain(|&x| t - x <= cfg.window_secs);
            if ev.len() >= cfg.min_steps
                && ev
                    .last()
                    .zip(ev.first())
                    .is_some_and(|(l, f)| l - f >= cfg.min_span_secs)
            {
                let (k, _) = self.evidence.swap_remove(idx);
                self.statics.push((k, t, cfg.expire_secs));
                new_spots += 1;
            }
        }
        // Evidence that went stale.
        self.evidence
            .retain(|(_, ev)| ev.last().is_some_and(|&l| t - l <= cfg.window_secs));
        self.still.retain(|s| t - s.last <= cfg.still_gap_secs);
        new_spots
    }
}

/// Track state of one camera.
#[derive(Debug, Default)]
struct CamState {
    /// Last accepted position and width, px.
    pos: Option<(f32, f32, f32)>,
    /// Velocity, px/s.
    vel: (f32, f32),
    /// Time of the last accepted hit.
    t_pos: f64,
    /// Time of the last confident hit.
    t_strong: Option<f64>,
    /// Steps so far.
    steps: u64,
    /// Confident ball accepted on the latest step, px, and its time.
    last_strong: Option<(f32, f32, f64)>,
    statics: StaticMap,
}

impl CamState {
    fn confident(&self, t: f64, max_age: f64) -> bool {
        self.t_strong.is_some_and(|s| t - s <= max_age)
    }

    fn reset(&mut self) {
        self.pos = None;
        self.vel = (0.0, 0.0);
        self.t_strong = None;
    }

    fn predict(&self, t: f64) -> Option<(f32, f32)> {
        let (x, y, _) = self.pos?;
        let dt = (t - self.t_pos) as f32;
        Some((x + self.vel.0 * dt, y + self.vel.1 * dt))
    }

    fn accept(&mut self, c: &Cand, t: f64, cfg: &CropTrackerConfig) {
        match self.pos {
            Some((x, y, _)) if t > self.t_pos => {
                let dt = t - self.t_pos;
                self.vel = if dt <= cfg.max_velocity_gap_secs {
                    let (vx, vy) = ((c.x - x) / dt as f32, (c.y - y) / dt as f32);
                    (0.6 * vx + 0.4 * self.vel.0, 0.6 * vy + 0.4 * self.vel.1)
                } else {
                    (0.0, 0.0)
                };
            }
            _ => self.vel = (0.0, 0.0),
        }
        self.pos = Some((c.x, c.y, c.w));
        self.t_pos = t;
        if c.conf >= cfg.strong_conf {
            self.t_strong = Some(t);
        }
    }
}

/// Reused buffers for a cropped YUV frame.
#[derive(Default)]
struct CropBuf {
    y: Vec<u8>,
    c0: Vec<u8>,
    c1: Vec<u8>,
}

/// What ran on a step, for the end-of-session summary.
#[derive(Debug, Default)]
struct Counts {
    crop: u64,
    whole_small: u64,
    whole_large: u64,
    /// Steps a camera skipped its search because the other camera held
    /// the ball.
    idle: u64,
    static_spots: usize,
}

/// Ball detector that tracks the ball with native-resolution crops.
/// See the [module docs](self).
pub struct CropBallDetector {
    full: Box<dyn UnifiedDetector>,
    crop: Box<dyn UnifiedDetector>,
    crop_size: u32,
    full_ball: u16,
    crop_ball: u16,
    cfg: CropTrackerConfig,
    mapper: Option<CameraMapper>,
    cams: [CamState; 2],
    buf: CropBuf,
    frame_secs: Option<f64>,
    started: Instant,
    warned_frame_kind: bool,
    counts: Counts,
}

fn cam_index(camera: CameraId) -> usize {
    match camera {
        CameraId::Left => 0,
        CameraId::Right => 1,
    }
}

fn other_camera(camera: CameraId) -> CameraId {
    match camera {
        CameraId::Left => CameraId::Right,
        CameraId::Right => CameraId::Left,
    }
}

impl CropBallDetector {
    /// Wrap the whole-frame ball model `full` (class `full_ball`) and the
    /// crop model `crop` (square input `crop_size`, class `crop_ball`).
    ///
    /// Both should run at `cfg.track_conf` or lower. `mapper` maps a
    /// point between cameras for the static-object rule; without it only
    /// the same camera's ball counts as "elsewhere".
    pub fn new(
        full: Box<dyn UnifiedDetector>,
        full_ball: u16,
        crop: Box<dyn UnifiedDetector>,
        crop_ball: u16,
        crop_size: u32,
        cfg: CropTrackerConfig,
        mapper: Option<CameraMapper>,
    ) -> Self {
        Self {
            full,
            crop,
            crop_size: crop_size.max(32),
            full_ball,
            crop_ball,
            cfg,
            mapper,
            cams: [CamState::default(), CamState::default()],
            buf: CropBuf::default(),
            frame_secs: None,
            started: Instant::now(),
            warned_frame_kind: false,
            counts: Counts::default(),
        }
    }

    fn now(&self) -> f64 {
        self.frame_secs
            .unwrap_or_else(|| self.started.elapsed().as_secs_f64())
    }

    /// Ball candidates (px) from a detector run, best first.
    fn ball_cands(dets: &[Detection], class: u16, min_conf: f32, w: f32, h: f32) -> Vec<Cand> {
        let mut out: Vec<Cand> = dets
            .iter()
            .filter(|d| d.class_id == class && d.confidence >= min_conf)
            .map(|d| Cand {
                x: d.center_x * w,
                y: d.center_y * h,
                w: d.width * w,
                conf: d.confidence,
            })
            .collect();
        out.sort_by(|a, b| b.conf.total_cmp(&a.conf));
        out
    }

    fn run_full(
        &mut self,
        camera: CameraId,
        frame: &DetectorFrame<'_>,
        w: f32,
        h: f32,
    ) -> Result<Vec<Cand>, DetectorError> {
        self.counts.whole_large += 1;
        let dets = self.full.detect(camera, frame)?;
        Ok(Self::ball_cands(
            &dets,
            self.full_ball,
            self.cfg.track_conf,
            w,
            h,
        ))
    }

    fn run_crop_whole(
        &mut self,
        camera: CameraId,
        frame: &DetectorFrame<'_>,
        w: f32,
        h: f32,
    ) -> Result<Vec<Cand>, DetectorError> {
        self.counts.whole_small += 1;
        let dets = self.crop.detect(camera, frame)?;
        Ok(Self::ball_cands(
            &dets,
            self.crop_ball,
            self.cfg.track_conf,
            w,
            h,
        ))
    }

    /// Run the crop model on a `crop_size` square of `raw` centred on
    /// `(cx, cy)` (clamped inside the frame).
    fn run_crop(
        &mut self,
        camera: CameraId,
        raw: &RawFrame<'_>,
        cx: f32,
        cy: f32,
    ) -> Result<Vec<Cand>, DetectorError> {
        let s = self.crop_size;
        let (fw, fh) = (raw.width, raw.height);
        if fw < s || fh < s {
            return self.run_crop_whole(
                camera,
                &DetectorFrame::Cpu(copy_raw(raw)),
                fw as f32,
                fh as f32,
            );
        }
        // Even origin so the 2x2 chroma blocks stay aligned.
        let x0 = ((cx - s as f32 / 2.0).clamp(0.0, (fw - s) as f32) as u32) & !1;
        let y0 = ((cy - s as f32 / 2.0).clamp(0.0, (fh - s) as f32) as u32) & !1;
        self.counts.crop += 1;
        let cropped = crop_raw(raw, x0, y0, s, &mut self.buf);
        let dets = self.crop.detect(camera, &DetectorFrame::Cpu(cropped))?;
        let sf = s as f32;
        let mut out = Self::ball_cands(&dets, self.crop_ball, self.cfg.track_conf, sf, sf);
        for c in &mut out {
            c.x += x0 as f32;
            c.y += y0 as f32;
        }
        Ok(out)
    }

    /// One tracking step for `camera` on a CPU frame. Returns the pick
    /// (or the top candidate) in frame pixels.
    fn step(
        &mut self,
        camera: CameraId,
        frame: &DetectorFrame<'_>,
        raw: &RawFrame<'_>,
    ) -> Result<Option<Cand>, DetectorError> {
        let t = self.now();
        let (w, h) = (raw.width as f32, raw.height as f32);
        let px = w / REFERENCE_WIDTH;
        let cfg = self.cfg;
        let ci = cam_index(camera);
        self.cams[ci].steps += 1;
        let mut seen: Vec<Cand> = Vec::new();

        let tracking = self.cams[ci].confident(t, cfg.max_age_secs);
        let idle_skip = !tracking
            && cfg.idle_check_every > 0
            && !self.cams[ci]
                .steps
                .is_multiple_of(cfg.idle_check_every as u64)
            && self.other_holds_ball_away(camera, t, w, h);
        let (pick, top) = if idle_skip {
            self.cams[ci].reset();
            self.counts.idle += 1;
            (None, None)
        } else if !tracking {
            self.cams[ci].reset();
            let cands = self.run_full(camera, frame, w, h)?;
            seen.extend_from_slice(&cands);
            let cands = self.clean(ci, cands, t);
            let best = cands.iter().find(|c| c.conf >= cfg.strong_conf).copied();
            (best, cands.first().copied())
        } else {
            let st = &self.cams[ci];
            let pred = st.predict(t).unwrap_or((w / 2.0, h / 2.0));
            let big = st.pos.is_some_and(|p| p.2 > cfg.big_ball_px * px);
            let steps = st.steps;
            let cands = if big {
                self.run_crop_whole(camera, frame, w, h)?
            } else {
                self.run_crop(camera, raw, pred.0, pred.1)?
            };
            seen.extend_from_slice(&cands);
            let cands = self.clean(ci, cands, t);
            let mut pick = cands
                .iter()
                .filter(|c| dist((c.x, c.y), pred) < cfg.gate_px * px)
                .min_by(|a, b| dist((a.x, a.y), pred).total_cmp(&dist((b.x, b.y), pred)))
                .copied()
                .filter(|c| {
                    c.conf >= cfg.strong_conf || dist((c.x, c.y), pred) < cfg.weak_gate_px * px
                });
            if cfg.check_every > 0 && steps.is_multiple_of(cfg.check_every as u64) {
                let whole = self.run_full(camera, frame, w, h)?;
                seen.extend_from_slice(&whole);
                let whole = self.clean(ci, whole, t);
                if let Some(f) = whole.iter().find(|c| c.conf >= cfg.strong_conf) {
                    let reseed = match pick {
                        None => true,
                        Some(p) => {
                            dist((f.x, f.y), (p.x, p.y)) > cfg.reseed_px * px && f.conf > p.conf
                        }
                    };
                    if reseed {
                        self.cams[ci].reset();
                        pick = Some(*f);
                    }
                }
            }
            (pick, cands.first().copied())
        };

        if let Some(p) = pick {
            self.cams[ci].accept(&p, t, &cfg);
        }
        let strong_now = pick.filter(|p| p.conf >= cfg.strong_conf);
        self.cams[ci].last_strong = strong_now.map(|p| (p.x, p.y, t));

        if let Some(scfg) = cfg.static_spots {
            let here = strong_now.map(|p| (p.x, p.y));
            let other = self.other_ball_here(camera, t, w, h);
            let added = self.cams[ci]
                .statics
                .observe(t, &seen, here, other, &scfg, px);
            if added > 0 {
                self.counts.static_spots += added;
                log::info!(
                    "Autocam crop tracker: {camera:?} camera has {} static spot(s) (cones, spare balls) - ignored",
                    self.cams[ci].statics.statics.len()
                );
            }
        }
        Ok(pick.or(top))
    }

    /// Drop candidates on known static spots.
    fn clean(&self, ci: usize, cands: Vec<Cand>, t: f64) -> Vec<Cand> {
        match &self.cfg.static_spots {
            Some(scfg) => cands
                .into_iter()
                .filter(|c| !self.cams[ci].statics.is_static(c, t, scfg))
                .collect(),
            None => cands,
        }
    }

    /// Whether the other camera tracks a confident ball that is not near
    /// anything `camera` sees: its predicted position, and points
    /// [`handoff_px`](CropTrackerConfig::handoff_px) from it in each
    /// direction, all map outside `camera`'s frame. Needs the mapper.
    fn other_holds_ball_away(&self, camera: CameraId, t: f64, w: f32, h: f32) -> bool {
        let Some(mapper) = &self.mapper else {
            return false;
        };
        let other = other_camera(camera);
        let st = &self.cams[cam_index(other)];
        if !st.confident(t, self.cfg.max_age_secs) {
            return false;
        }
        let Some((x, y)) = st.predict(t) else {
            return false;
        };
        let m = self.cfg.handoff_px * w / REFERENCE_WIDTH;
        let inside = |(nx, ny): (f32, f32)| (0.0..=1.0).contains(&nx) && (0.0..=1.0).contains(&ny);
        ![(0.0, 0.0), (-m, 0.0), (m, 0.0), (0.0, -m), (0.0, m)]
            .iter()
            .any(|(dx, dy)| mapper(other, (x + dx) / w, (y + dy) / h).is_some_and(inside))
    }

    /// The other camera's latest confident ball, mapped into `camera`
    /// (px), if it is recent. Without a mapper any recent ball there
    /// counts, at an unreachable position.
    fn other_ball_here(&self, camera: CameraId, t: f64, w: f32, h: f32) -> Option<(f32, f32)> {
        let other = other_camera(camera);
        let (ox, oy, ot) = self.cams[cam_index(other)].last_strong?;
        // At most about one detection step old (cameras alternate).
        if (t - ot).abs() > 0.25 {
            return None;
        }
        let Some(mapper) = &self.mapper else {
            return Some((f32::INFINITY, f32::INFINITY));
        };
        // `last_strong` is in the other camera's pixels; both cameras
        // share the frame size.
        match mapper(other, ox / w, oy / h) {
            Some((nx, ny)) => Some((nx * w, ny * h)),
            None => Some((f32::INFINITY, f32::INFINITY)),
        }
    }

    fn to_detection(&self, camera: CameraId, c: Cand, w: f32, h: f32) -> Detection {
        Detection {
            camera,
            class_id: self.full_ball,
            confidence: c.conf,
            center_x: (c.x / w).clamp(0.0, 1.0),
            center_y: (c.y / h).clamp(0.0, 1.0),
            width: (c.w / w).clamp(0.0, 1.0),
            height: (c.w / h).clamp(0.0, 1.0),
        }
    }
}

/// Copy `raw` (for the rare frame smaller than the crop).
fn copy_raw<'a>(raw: &RawFrame<'a>) -> RawFrame<'a> {
    RawFrame {
        y: raw.y,
        chroma: match &raw.chroma {
            ChromaFormat::Yuv420p { u, v } => ChromaFormat::Yuv420p { u, v },
            ChromaFormat::Nv12 { uv } => ChromaFormat::Nv12 { uv },
        },
        width: raw.width,
        height: raw.height,
    }
}

/// Copy an `s` x `s` region at even `(x0, y0)` of `raw` into `buf`.
fn crop_raw<'b>(
    raw: &RawFrame<'_>,
    x0: u32,
    y0: u32,
    s: u32,
    buf: &'b mut CropBuf,
) -> RawFrame<'b> {
    let (fw, s_us) = (raw.width as usize, s as usize);
    let (x0, y0) = (x0 as usize, y0 as usize);
    buf.y.clear();
    for row in y0..y0 + s_us {
        let start = row * fw + x0;
        buf.y.extend_from_slice(&raw.y[start..start + s_us]);
    }
    let (cx0, cy0, cs) = (x0 / 2, y0 / 2, s_us / 2);
    buf.c0.clear();
    buf.c1.clear();
    let chroma_nv12 = match &raw.chroma {
        ChromaFormat::Yuv420p { u, v } => {
            let cw = fw / 2;
            for row in cy0..cy0 + cs {
                let start = row * cw + cx0;
                buf.c0.extend_from_slice(&u[start..start + cs]);
                buf.c1.extend_from_slice(&v[start..start + cs]);
            }
            false
        }
        ChromaFormat::Nv12 { uv } => {
            for row in cy0..cy0 + cs {
                let start = row * fw + cx0 * 2;
                buf.c0.extend_from_slice(&uv[start..start + cs * 2]);
            }
            true
        }
    };
    RawFrame {
        y: &buf.y,
        chroma: if chroma_nv12 {
            ChromaFormat::Nv12 { uv: &buf.c0 }
        } else {
            ChromaFormat::Yuv420p {
                u: &buf.c0,
                v: &buf.c1,
            }
        },
        width: s,
        height: s,
    }
}

impl UnifiedDetector for CropBallDetector {
    /// The whole-frame model's backend: the session picks the frame kind
    /// to hand over by this name.
    fn name(&self) -> &'static str {
        self.full.name()
    }

    fn detect(
        &mut self,
        camera: CameraId,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let DetectorFrame::Cpu(raw) = frame else {
            if !self.warned_frame_kind {
                self.warned_frame_kind = true;
                log::warn!(
                    "Autocam crop tracker: {} frames can't be cropped; using the whole-frame ball \
                     model alone",
                    frame.variant_name()
                );
            }
            return self.full.detect(camera, frame);
        };
        if raw.width < 2 || raw.height < 2 {
            return Ok(Vec::new());
        }
        let (w, h) = (raw.width as f32, raw.height as f32);
        let found = self.step(camera, frame, raw)?;
        Ok(found
            .map(|c| vec![self.to_detection(camera, c, w, h)])
            .unwrap_or_default())
    }

    fn class_names(&self) -> Option<&[String]> {
        self.full.class_names()
    }

    fn set_frame_time(&mut self, secs: f64) {
        self.frame_secs = Some(secs);
        self.full.set_frame_time(secs);
        self.crop.set_frame_time(secs);
    }
}

impl Drop for CropBallDetector {
    fn drop(&mut self) {
        let c = &self.counts;
        let total = c.crop + c.whole_small + c.whole_large;
        if total > 0 {
            log::info!(
                "Autocam crop tracker: {} model runs - {} crops, {} whole frame (crop model), \
                 {} whole frame (full model); {} search(es) skipped while the other camera \
                 held the ball; {} static spot(s) learned",
                total,
                c.crop,
                c.whole_small,
                c.whole_large,
                c.idle,
                c.static_spots
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    const W: u32 = 2688;
    const H: u32 = 1520;

    /// A ball at a fixed frame position (px), seen by whichever model
    /// gets a frame containing it, plus optional extra objects.
    #[derive(Clone)]
    struct Scene {
        objects: Vec<(f32, f32, f32, f32)>, // x, y, width px, conf
        /// Only this camera sees the objects (`None`: both do).
        only: Option<CameraId>,
    }

    /// Fake model: reports the scene's objects that fall inside the
    /// frame it is given. A full-size frame is "the whole frame"; a
    /// smaller one is a crop whose origin is looked up from `origin`.
    struct FakeModel {
        name: &'static str,
        scene: Arc<Mutex<Scene>>,
        origin: Arc<Mutex<(f32, f32)>>,
        calls: Arc<Mutex<Vec<(u32, u32)>>>,
        names: Vec<String>,
    }

    impl UnifiedDetector for FakeModel {
        fn name(&self) -> &'static str {
            self.name
        }
        fn detect(
            &mut self,
            camera: CameraId,
            frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            let DetectorFrame::Cpu(raw) = frame else {
                return Err(DetectorError::UnsupportedFrameKind);
            };
            self.calls.lock().unwrap().push((raw.width, raw.height));
            if self.scene.lock().unwrap().only.is_some_and(|c| c != camera) {
                return Ok(Vec::new());
            }
            let (ox, oy) = if raw.width == W {
                (0.0, 0.0)
            } else {
                *self.origin.lock().unwrap()
            };
            let (fw, fh) = (raw.width as f32, raw.height as f32);
            Ok(self
                .scene
                .lock()
                .unwrap()
                .objects
                .iter()
                .filter(|o| o.0 >= ox && o.0 < ox + fw && o.1 >= oy && o.1 < oy + fh)
                .map(|o| Detection {
                    camera,
                    class_id: 0,
                    confidence: o.3,
                    center_x: (o.0 - ox) / fw,
                    center_y: (o.1 - oy) / fh,
                    width: o.2 / fw,
                    height: o.2 / fh,
                })
                .collect())
        }
        fn class_names(&self) -> Option<&[String]> {
            Some(&self.names)
        }
    }

    struct Rig {
        det: CropBallDetector,
        scene: Arc<Mutex<Scene>>,
        origin: Arc<Mutex<(f32, f32)>>,
        full_calls: Arc<Mutex<Vec<(u32, u32)>>>,
        crop_calls: Arc<Mutex<Vec<(u32, u32)>>>,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    }

    fn rig(objects: Vec<(f32, f32, f32, f32)>, cfg: CropTrackerConfig) -> Rig {
        rig_mapped(objects, cfg, None)
    }

    fn rig_mapped(
        objects: Vec<(f32, f32, f32, f32)>,
        cfg: CropTrackerConfig,
        mapper: Option<CameraMapper>,
    ) -> Rig {
        let scene = Arc::new(Mutex::new(Scene {
            objects,
            only: None,
        }));
        let origin = Arc::new(Mutex::new((0.0, 0.0)));
        let full_calls = Arc::new(Mutex::new(Vec::new()));
        let crop_calls = Arc::new(Mutex::new(Vec::new()));
        let full = FakeModel {
            name: "fake-full",
            scene: scene.clone(),
            origin: origin.clone(),
            calls: full_calls.clone(),
            names: vec!["ball".into()],
        };
        let crop = FakeModel {
            name: "fake-crop",
            scene: scene.clone(),
            origin: origin.clone(),
            calls: crop_calls.clone(),
            names: vec!["ball".into()],
        };
        let det = CropBallDetector::new(Box::new(full), 0, Box::new(crop), 0, 640, cfg, mapper);
        Rig {
            det,
            scene,
            origin,
            full_calls,
            crop_calls,
            y: vec![0; (W * H) as usize],
            u: vec![128; (W * H / 4) as usize],
            v: vec![128; (W * H / 4) as usize],
        }
    }

    impl Rig {
        /// Run one step at time `t` and return the reported ball (px).
        fn step(&mut self, camera: CameraId, t: f64) -> Option<(f32, f32, f32)> {
            self.det.set_frame_time(t);
            // The fake crop model needs the crop origin: compute it the
            // same way the detector will.
            let st = &self.det.cams[cam_index(camera)];
            if st.confident(t, self.det.cfg.max_age_secs)
                && let Some(p) = st.predict(t)
            {
                let x0 = ((p.0 - 320.0).clamp(0.0, (W - 640) as f32) as u32) & !1;
                let y0 = ((p.1 - 320.0).clamp(0.0, (H - 640) as f32) as u32) & !1;
                *self.origin.lock().unwrap() = (x0 as f32, y0 as f32);
            }
            let raw = RawFrame {
                y: &self.y,
                chroma: ChromaFormat::Yuv420p {
                    u: &self.u,
                    v: &self.v,
                },
                width: W,
                height: H,
            };
            let out = self.det.detect(camera, &DetectorFrame::Cpu(raw)).unwrap();
            out.first()
                .map(|d| (d.center_x * W as f32, d.center_y * H as f32, d.confidence))
        }
    }

    #[test]
    fn crop_raw_copies_the_region_and_chroma() {
        let (w, h) = (8u32, 6u32);
        let y: Vec<u8> = (0..w * h).map(|i| i as u8).collect();
        let u: Vec<u8> = (0..(w / 2) * (h / 2)).map(|i| 100 + i as u8).collect();
        let v: Vec<u8> = (0..(w / 2) * (h / 2)).map(|i| 200 + i as u8).collect();
        let raw = RawFrame {
            y: &y,
            chroma: ChromaFormat::Yuv420p { u: &u, v: &v },
            width: w,
            height: h,
        };
        let mut buf = CropBuf::default();
        let c = crop_raw(&raw, 2, 2, 4, &mut buf);
        assert_eq!(c.width, 4);
        assert_eq!(
            c.y,
            &[
                18, 19, 20, 21, 26, 27, 28, 29, 34, 35, 36, 37, 42, 43, 44, 45
            ]
        );
        match c.chroma {
            ChromaFormat::Yuv420p { u, v } => {
                // Chroma rows 1..3, cols 1..3 of a 4-wide plane.
                assert_eq!(u, &[105, 106, 109, 110]);
                assert_eq!(v, &[205, 206, 209, 210]);
            }
            ChromaFormat::Nv12 { .. } => panic!("format changed"),
        }
    }

    #[test]
    fn crop_raw_handles_nv12() {
        let (w, h) = (8u32, 4u32);
        let y = vec![0u8; (w * h) as usize];
        let uv: Vec<u8> = (0..w * h / 2).map(|i| i as u8).collect();
        let raw = RawFrame {
            y: &y,
            chroma: ChromaFormat::Nv12 { uv: &uv },
            width: w,
            height: h,
        };
        let mut buf = CropBuf::default();
        let c = crop_raw(&raw, 4, 0, 4, &mut buf);
        match c.chroma {
            // UV rows 0..2, byte columns 4..8 of an 8-byte-wide plane.
            ChromaFormat::Nv12 { uv } => assert_eq!(uv, &[4, 5, 6, 7, 12, 13, 14, 15]),
            ChromaFormat::Yuv420p { .. } => panic!("format changed"),
        }
    }

    #[test]
    fn confident_whole_frame_hit_starts_a_crop_track() {
        let mut r = rig(
            vec![(1000.0, 500.0, 9.0, 0.6)],
            CropTrackerConfig::default(),
        );
        let first = r.step(CameraId::Left, 0.0).unwrap();
        assert!((first.0 - 1000.0).abs() < 1.0 && (first.1 - 500.0).abs() < 1.0);
        assert_eq!(r.full_calls.lock().unwrap().as_slice(), &[(W, H)]);
        // Now tracking: the next step crops (640 x 640), not the whole frame.
        r.step(CameraId::Left, 0.1);
        assert_eq!(r.crop_calls.lock().unwrap().as_slice(), &[(640, 640)]);
        assert_eq!(r.full_calls.lock().unwrap().len(), 1);
    }

    #[test]
    fn weak_whole_frame_hit_does_not_start_a_track() {
        let mut r = rig(
            vec![(1000.0, 500.0, 9.0, 0.15)],
            CropTrackerConfig::default(),
        );
        // Reported (as the top candidate), but no track: whole frame again.
        assert!(r.step(CameraId::Left, 0.0).is_some());
        r.step(CameraId::Left, 0.1);
        assert!(r.crop_calls.lock().unwrap().is_empty());
        assert_eq!(r.full_calls.lock().unwrap().len(), 2);
    }

    #[test]
    fn crop_detections_map_back_to_frame_pixels() {
        // Ball near the top-left corner: the crop clamps to origin (0, 0),
        // where the fake's default origin also is.
        let mut r = rig(vec![(200.0, 150.0, 9.0, 0.6)], CropTrackerConfig::default());
        r.step(CameraId::Left, 0.0);
        let p = r.step(CameraId::Left, 0.1).unwrap();
        assert_eq!(r.crop_calls.lock().unwrap().len(), 1);
        assert!((p.0 - 200.0).abs() < 1.0, "x {}", p.0);
        assert!((p.1 - 150.0).abs() < 1.0, "y {}", p.1);
    }

    #[test]
    fn track_is_lost_after_max_age_without_confident_hits() {
        let mut r = rig(vec![(200.0, 150.0, 9.0, 0.6)], CropTrackerConfig::default());
        r.step(CameraId::Left, 0.0);
        // The ball disappears.
        r.scene.lock().unwrap().objects.clear();
        r.step(CameraId::Left, 0.5);
        assert_eq!(r.crop_calls.lock().unwrap().len(), 1);
        // 1.2 s after the last confident hit: back to the whole frame.
        r.step(CameraId::Left, 1.2);
        assert_eq!(r.crop_calls.lock().unwrap().len(), 1);
        assert_eq!(r.full_calls.lock().unwrap().len(), 2);
    }

    #[test]
    fn periodic_whole_frame_check_reseeds_a_wrong_track() {
        let cfg = CropTrackerConfig {
            static_spots: None,
            ..CropTrackerConfig::default()
        };
        // Start on an object near the corner, then a stronger ball far away.
        let mut r = rig(vec![(200.0, 150.0, 9.0, 0.4)], cfg);
        r.step(CameraId::Left, 0.0);
        r.scene
            .lock()
            .unwrap()
            .objects
            .push((2000.0, 900.0, 9.0, 0.9));
        let mut last = None;
        for i in 1..=5 {
            last = r.step(CameraId::Left, 0.1 * i as f64);
        }
        // Step 5 is a check step: the far, stronger ball wins.
        let p = last.unwrap();
        assert!((p.0 - 2000.0).abs() < 1.0, "reseeded to {p:?}");
    }

    #[test]
    fn static_spot_is_learned_while_a_ball_is_tracked_elsewhere() {
        // A cone (static) and a confident ball in the same crop region.
        // The ball is within the crop around (300, 300); the cone 200 px
        // away from it is evidence each step.
        let cfg = CropTrackerConfig {
            check_every: 0,
            ..CropTrackerConfig::default()
        };
        let mut r = rig(
            vec![(300.0, 300.0, 9.0, 0.7), (500.0, 300.0, 9.0, 0.5)],
            cfg,
        );
        for i in 0..40 {
            r.step(CameraId::Left, 0.1 * i as f64);
        }
        let statics = &r.det.cams[0].statics.statics;
        assert_eq!(statics.len(), 1, "cone learned: {statics:?}");
        let cone = Cand {
            x: 500.0,
            y: 300.0,
            w: 9.0,
            conf: 0.5,
        };
        let ball = Cand {
            x: 300.0,
            y: 300.0,
            w: 9.0,
            conf: 0.7,
        };
        let scfg = CropStaticConfig::default();
        assert!(r.det.cams[0].statics.is_static(&cone, 4.0, &scfg));
        assert!(!r.det.cams[0].statics.is_static(&ball, 4.0, &scfg));
    }

    #[test]
    fn nothing_is_static_without_a_confident_ball_elsewhere() {
        // Only a weak object (a ball waiting for a set piece seen weakly,
        // or a cone): no confident ball elsewhere, so no evidence.
        let mut r = rig(vec![(500.0, 300.0, 9.0, 0.2)], CropTrackerConfig::default());
        for i in 0..60 {
            r.step(CameraId::Left, 0.1 * i as f64);
        }
        assert!(r.det.cams[0].statics.statics.is_empty());
    }

    #[test]
    fn object_the_tracker_follows_becomes_static_after_staying_put() {
        // A cone the tracker locks onto: no ball anywhere else, so only
        // the still rule can catch it.
        let mut r = rig(vec![(500.0, 300.0, 9.0, 0.6)], CropTrackerConfig::default());
        let mut reported = Vec::new();
        for i in 0..=250 {
            reported.push(r.step(CameraId::Left, 0.1 * i as f64));
        }
        // Followed at first, then learned after 20 s and dropped.
        assert!(reported[10].is_some());
        assert!(
            reported[250].is_none(),
            "still reported: {:?}",
            reported[250]
        );
        let statics = &r.det.cams[0].statics.statics;
        assert_eq!(statics.len(), 1, "{statics:?}");
        assert_eq!(statics[0].2, CropStaticConfig::default().still_expire_secs);
    }

    #[test]
    fn a_moving_ball_is_never_still() {
        // A ball rolling slowly (4 px per step) for 25 s never stays
        // within the still radius of one point.
        let mut r = rig(vec![(500.0, 300.0, 9.0, 0.6)], CropTrackerConfig::default());
        for i in 0..=250 {
            let x = 500.0 + 4.0 * i as f32;
            r.scene.lock().unwrap().objects[0].0 = x;
            r.step(CameraId::Left, 0.1 * i as f64);
        }
        assert!(r.det.cams[0].statics.statics.is_empty());
    }

    /// Two cameras overlapping in a vertical band: the left camera's
    /// `x >= split` (normalized) is the right camera's `x - split`.
    fn band_mapper(split: f32) -> CameraMapper {
        Box::new(move |camera, x, y| {
            let nx = match camera {
                CameraId::Left => x - split,
                CameraId::Right => x + split,
            };
            (0.0..=1.0).contains(&nx).then_some((nx, y))
        })
    }

    /// Run both cameras for `steps` steps (left first, like the session)
    /// with the ball seen by the left camera only, and return the right
    /// camera's whole-frame runs.
    fn right_full_runs(ball_x: f32, steps: usize) -> usize {
        let mut r = rig_mapped(
            vec![(ball_x, 700.0, 9.0, 0.6)],
            CropTrackerConfig::default(),
            Some(band_mapper(0.8)),
        );
        r.scene.lock().unwrap().only = Some(CameraId::Left);
        let mut right = 0;
        for i in 0..steps {
            let t = i as f64 / 15.0;
            r.step(CameraId::Left, t);
            let before = r.full_calls.lock().unwrap().len();
            r.step(CameraId::Right, t);
            right += r.full_calls.lock().unwrap().len() - before;
        }
        right
    }

    #[test]
    fn camera_without_the_ball_searches_only_occasionally() {
        // The ball is far from the overlap: the left camera holds it from
        // step 1, so the right camera searches on steps 5, 10, 15, 20 only.
        assert_eq!(right_full_runs(500.0, 20), 4);
    }

    #[test]
    fn ball_near_the_overlap_keeps_the_other_camera_searching() {
        // 0.8 * 2688 = 2150 px is where the right camera's view starts;
        // the ball is within `handoff_px` of it.
        assert_eq!(right_full_runs(2000.0, 20), 20);
    }

    #[test]
    fn without_a_mapper_both_cameras_always_search() {
        let mut r = rig(vec![(500.0, 700.0, 9.0, 0.6)], CropTrackerConfig::default());
        r.scene.lock().unwrap().only = Some(CameraId::Left);
        for i in 0..10 {
            let t = i as f64 / 15.0;
            r.step(CameraId::Left, t);
            r.step(CameraId::Right, t);
        }
        // Left: first step plus check steps 5 and 10; right: every step.
        assert_eq!(r.full_calls.lock().unwrap().len(), 3 + 10);
    }

    #[test]
    fn idle_check_every_zero_searches_every_step() {
        let mut r = rig_mapped(
            vec![(500.0, 700.0, 9.0, 0.6)],
            CropTrackerConfig {
                idle_check_every: 0,
                ..CropTrackerConfig::default()
            },
            Some(band_mapper(0.8)),
        );
        r.scene.lock().unwrap().only = Some(CameraId::Left);
        for i in 0..10 {
            let t = i as f64 / 15.0;
            r.step(CameraId::Left, t);
            r.step(CameraId::Right, t);
        }
        assert_eq!(r.full_calls.lock().unwrap().len(), 3 + 10);
    }

    #[test]
    fn non_cpu_frames_go_to_the_whole_frame_model() {
        let mut r = rig(vec![], CropTrackerConfig::default());
        let data = vec![0.0f32; 3 * 4 * 4];
        let frame = DetectorFrame::PreprocessedChw {
            data: &data,
            input_size: 4,
            src_width: W,
            src_height: H,
        };
        // The fake rejects non-CPU frames, which proves it was called.
        assert!(matches!(
            r.det.detect(CameraId::Left, &frame),
            Err(DetectorError::UnsupportedFrameKind)
        ));
        assert!(r.crop_calls.lock().unwrap().is_empty());
    }

    #[test]
    fn name_and_labels_come_from_the_full_model() {
        let r = rig(vec![], CropTrackerConfig::default());
        assert_eq!(r.det.name(), "fake-full");
        assert_eq!(r.det.class_names().unwrap(), &["ball".to_string()]);
    }
}
