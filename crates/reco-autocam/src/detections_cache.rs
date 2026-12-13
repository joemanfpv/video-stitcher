//! Detection cache: record what the detector stack reports for each
//! frame during an export, and replay it in later exports of the same
//! videos without loading or running the models.
//!
//! The AI is about 90% of an export's time. With the detections saved, a
//! re-export with other camera settings (preset, sliders, lookahead, an
//! edit-file cut) only decodes, tracks, pans, stitches and encodes.
//!
//! What is recorded is the output of the whole detector stack the
//! session sees - models, crop tracking, field masks, static-spot
//! filter - per source frame and camera. Trackers and the panner run
//! after the detector, so they behave exactly as in a live export.
//!
//! # File format
//!
//! JSON lines. The first line is a [`CacheHeader`]: format name and
//! version, the [`DetectionSettings`] that produced the detections and
//! the detector's class names. Each following line is one detector call:
//!
//! ```text
//! {"f":462,"c":0,"d":[[0,0.81,0.512,0.403,0.004,0.007],...]}
//! ```
//!
//! `f` is the source frame number (source time x fps, rounded), `c` the
//! camera (0 left, 1 right) and `d` the detections as
//! `[class, confidence, center_x, center_y, width, height]` (normalized).
//!
//! A replay must use the same [`DetectionSettings`]: any difference (a
//! retrained model file, another interval or field mask) would make the
//! saved detections wrong for the new export, so it is refused with the
//! reason. The one exception is a higher confidence than the saved one:
//! the saved detections hold everything above it, so a replay leaves out
//! those below the new confidence ([`CacheFile::keep_confident`]).
//!
//! Recording with other settings never deletes saved detections: the old
//! file is kept as a backup ([`backup_path`]), replacing an older backup.

use std::collections::BTreeMap;
use std::io::{BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};

use reco_core::detect::detector::{
    CameraId, Detection, DetectorError, DetectorFrame, UnifiedDetector,
};
use serde::{Deserialize, Serialize};

/// Format name in the header line.
pub const FORMAT: &str = "reco-detections";
/// Format version in the header line.
pub const VERSION: u32 = 1;

/// What the detection cache does in an export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
    /// Run the models and save their output (merged into an existing
    /// file with the same settings).
    Record,
    /// Use the saved output instead of running the models.
    Replay,
}

/// Detection cache settings for [`AutocamConfig`](crate::AutocamConfig).
#[derive(Debug, Clone)]
pub struct DetectionCache {
    /// Record or replay.
    pub mode: CacheMode,
    /// The cache file.
    pub path: PathBuf,
    /// The source videos (left, right), by file name in the settings so a
    /// cache is never used for other footage.
    pub videos: Vec<PathBuf>,
}

/// A model file as it was when detections were made: name, size and
/// modification time, so a retrained file under the same name is caught.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelStamp {
    /// What the model does: `ball`, `players` or `crop`.
    pub role: String,
    /// File name (the folder may move).
    pub name: String,
    /// File size in bytes.
    pub bytes: u64,
    /// Modification time, seconds since the Unix epoch.
    pub modified: u64,
}

/// Everything that decides what the detector stack reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectionSettings {
    /// Source video file names (left, right).
    pub videos: Vec<String>,
    /// Source frame rate, rounded to 0.001.
    pub fps: f32,
    /// Tracking mode (`Field`, `Ball`).
    pub tracking_mode: String,
    /// The model files.
    pub models: Vec<ModelStamp>,
    /// Ball confidence threshold.
    pub ball_confidence: f32,
    /// Player confidence threshold.
    pub player_confidence: f32,
    /// Ball model interval, frames.
    pub detection_interval: u64,
    /// Player model interval, frames.
    pub player_interval: u64,
    /// Static-spot filter, seconds (`0`: off).
    pub static_spot_secs: f64,
    /// The field masks in effect (as JSON).
    pub field_masks: String,
    /// The marked hoops around which balls were kept (as JSON, with when
    /// each mask starts); empty when none were.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hoops: String,
    /// Camera sync per recording (`frame:offset,...`; empty when one
    /// offset holds for the whole match).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sync: String,
}

impl DetectionSettings {
    /// The settings `config` would detect with on `videos` at `fps`.
    /// Fails if a model file can't be read.
    pub fn for_config(
        config: &crate::AutocamConfig,
        videos: &[PathBuf],
        fps: f32,
    ) -> std::io::Result<Self> {
        let stamp = |role: &str, path: &Path| -> std::io::Result<ModelStamp> {
            let meta = std::fs::metadata(path)?;
            let modified = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            Ok(ModelStamp {
                role: role.into(),
                name: file_name(path),
                bytes: meta.len(),
                modified,
            })
        };
        let set = |p: &Option<PathBuf>| p.as_ref().filter(|p| !p.as_os_str().is_empty()).cloned();
        let mut models = vec![stamp("ball", &config.model_path)?];
        if let Some(p) = set(&config.player_model_path) {
            models.push(stamp("players", &p)?);
        }
        if let Some(p) = set(&config.ball_crop_model_path) {
            models.push(stamp("crop", &p)?);
        }
        // Goal marks don't change what the masks let through; hoops are
        // noted apart.
        let masks: Vec<reco_core::calibration::FieldRoiChange> = crate::field_mask_schedule(config)
            .into_iter()
            .map(|c| reco_core::calibration::FieldRoiChange {
                start_secs: c.start_secs,
                roi: c.roi.outline(),
            })
            .collect();
        let hoops: Vec<_> = if config.hoop_areas {
            crate::field_mask_schedule(config)
                .into_iter()
                .filter(|c| !c.roi.goals.is_empty())
                .map(|c| (c.start_secs, c.roi.goals))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            videos: videos.iter().map(|v| file_name(v)).collect(),
            fps: (fps * 1000.0).round() / 1000.0,
            tracking_mode: format!("{:?}", config.tracking_mode),
            models,
            ball_confidence: config
                .ball_confidence
                .unwrap_or_else(|| crate::default_ball_confidence(config.tracking_mode)),
            player_confidence: config.player_confidence,
            detection_interval: config.detection_interval.max(1),
            player_interval: config.player_interval,
            static_spot_secs: config.static_spot_secs,
            field_masks: serde_json::to_string(&masks).unwrap_or_default(),
            hoops: if hoops.is_empty() {
                String::new()
            } else {
                serde_json::to_string(&hoops).unwrap_or_default()
            },
            sync: config
                .sync_changes
                .iter()
                .map(|(f, o)| format!("{f}:{o}"))
                .collect::<Vec<_>>()
                .join(","),
        })
    }

    /// Why detections made with `self` can't be replayed in an export
    /// with `want`, or `None` when they can: like [`Self::mismatch`], but
    /// detections saved at a lower confidence fit too (the replay leaves
    /// out those below `want`'s, see [`CacheFile::keep_confident`]), and
    /// so do detections saved without field masks (the replay applies
    /// `want`'s, see [`CacheFile::apply_field_mask`]). Ones saved for other
    /// hoops fit as well, see [`Self::lacks_hoops`].
    pub fn replay_mismatch(&self, want: &Self) -> Option<String> {
        let mut want = want.clone();
        if self.ball_confidence <= want.ball_confidence
            && self.player_confidence <= want.player_confidence
        {
            want.ball_confidence = self.ball_confidence;
            want.player_confidence = self.player_confidence;
        }
        if self.field_masks == NO_FIELD_MASKS {
            want.field_masks = NO_FIELD_MASKS.into();
        }
        want.hoops = self.hoops.clone();
        self.mismatch(&want)
    }

    /// Whether `want` keeps balls around hoops that detections made with
    /// `self` left out: they can be replayed, but high balls near those
    /// hoops are missing until the models run again.
    pub fn lacks_hoops(&self, want: &Self) -> bool {
        !want.hoops.is_empty() && self.hoops != want.hoops && self.field_masks != NO_FIELD_MASKS
    }

    /// Why detections made with `self` don't fit an export with `want`
    /// exactly (as a recording must, to add to them), in words, or `None`
    /// when they do.
    pub fn mismatch(&self, want: &Self) -> Option<String> {
        if self.videos != want.videos {
            return Some(format!(
                "made for other videos ({} instead of {})",
                self.videos.join(" + "),
                want.videos.join(" + ")
            ));
        }
        if (self.fps - want.fps).abs() > 0.01 {
            return Some(format!(
                "made at {} fps, the video is {} fps",
                self.fps, want.fps
            ));
        }
        if self.tracking_mode != want.tracking_mode {
            return Some(format!("made in {} tracking mode", self.tracking_mode));
        }
        if self.models != want.models {
            let names = |m: &[ModelStamp]| {
                m.iter()
                    .map(|s| format!("{} {}", s.role, s.name))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            return Some(if names(&self.models) == names(&want.models) {
                "a model file has changed since (same name, different file)".into()
            } else {
                format!("made with other models ({})", names(&self.models))
            });
        }
        if self.ball_confidence != want.ball_confidence
            || self.player_confidence != want.player_confidence
        {
            return Some(format!(
                "made with other confidence settings (ball {:.2}, players {:.2}; this export:                  ball {:.2}, players {:.2})",
                self.ball_confidence,
                self.player_confidence,
                want.ball_confidence,
                want.player_confidence
            ));
        }
        if self.detection_interval != want.detection_interval
            || self.player_interval != want.player_interval
        {
            return Some(format!(
                "made with other detection intervals (ball every {}, players every {})",
                self.detection_interval, self.player_interval
            ));
        }
        if self.static_spot_secs != want.static_spot_secs {
            return Some("made with another static-spot setting".into());
        }
        if self.field_masks != want.field_masks {
            return Some("made with other field masks".into());
        }
        if self.hoops != want.hoops {
            return Some("made for other marked hoops".into());
        }
        if self.sync != want.sync {
            return Some("made with another camera sync per recording".into());
        }
        None
    }
}

/// [`DetectionSettings::field_masks`] of detections saved without masks.
pub const NO_FIELD_MASKS: &str = "[]";

/// Where a detections file is kept when an export with other settings
/// replaces it: `<name>.prev.jsonl` beside it.
pub fn backup_path(path: &Path) -> PathBuf {
    path.with_extension("prev.jsonl")
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.to_string_lossy().into_owned())
}

/// The first line of a cache file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheHeader {
    /// Always [`FORMAT`].
    pub format: String,
    /// [`VERSION`] when written.
    pub version: u32,
    /// What produced the detections.
    pub settings: DetectionSettings,
    /// The detector's class names (index = class id).
    pub class_names: Vec<String>,
    /// When the file was written, seconds since the Unix epoch.
    pub written: u64,
}

/// One detector call's output as stored.
type Row = (u16, f32, f32, f32, f32, f32);

#[derive(Serialize, Deserialize)]
struct Line {
    f: u64,
    c: u8,
    d: Vec<Row>,
}

/// Saved detections per source frame: left and right camera.
type Frames = BTreeMap<u64, [Option<Vec<Detection>>; 2]>;

fn cam_index(c: CameraId) -> usize {
    match c {
        CameraId::Left => 0,
        CameraId::Right => 1,
    }
}

fn cam_of(i: u8) -> CameraId {
    if i == 0 {
        CameraId::Left
    } else {
        CameraId::Right
    }
}

/// A cache file read into memory.
pub struct CacheFile {
    /// The header line.
    pub header: CacheHeader,
    frames: Frames,
}

impl CacheFile {
    /// Read a cache file. Fails on I/O errors, a different format or
    /// version, or a malformed line.
    pub fn read(path: &Path) -> std::io::Result<Self> {
        let bad = |what: String| std::io::Error::new(std::io::ErrorKind::InvalidData, what);
        let file = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut lines = file.lines();
        let first = lines.next().ok_or_else(|| bad("empty file".into()))??;
        let header: CacheHeader =
            serde_json::from_str(&first).map_err(|e| bad(format!("bad header: {e}")))?;
        if header.format != FORMAT || header.version != VERSION {
            return Err(bad(format!(
                "not a {FORMAT} v{VERSION} file ({} v{})",
                header.format, header.version
            )));
        }
        let mut frames = Frames::new();
        for (n, line) in lines.enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let l: Line =
                serde_json::from_str(&line).map_err(|e| bad(format!("line {}: {e}", n + 2)))?;
            let camera = cam_of(l.c);
            let dets =
                l.d.into_iter()
                    .map(
                        |(class_id, confidence, center_x, center_y, width, height)| Detection {
                            camera,
                            class_id,
                            confidence,
                            center_x,
                            center_y,
                            width,
                            height,
                        },
                    )
                    .collect();
            frames.entry(l.f).or_default()[cam_index(camera)] = Some(dets);
        }
        Ok(Self { header, frames })
    }

    /// Number of frames with saved detections.
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// The source-frame ranges (inclusive) the file covers: saved frames
    /// closer together than `2 x detection_interval` count as one range.
    pub fn coverage(&self) -> Vec<(u64, u64)> {
        let gap = 2 * self.header.settings.detection_interval.max(1);
        let mut out: Vec<(u64, u64)> = Vec::new();
        for &f in self.frames.keys() {
            match out.last_mut() {
                Some(last) if f <= last.1 + gap => last.1 = f,
                _ => out.push((f, f)),
            }
        }
        out
    }

    /// The saved detections in frame order: the source frame and, per
    /// camera (left, right), what was saved for it.
    pub fn frames(&self) -> impl Iterator<Item = (u64, [Option<&[Detection]>; 2])> + '_ {
        self.frames
            .iter()
            .map(|(&f, [l, r])| (f, [l.as_deref(), r.as_deref()]))
    }

    /// Leave out detections below these confidences (ball classes by
    /// `ball`, players by `player`), for replaying detections saved at a
    /// lower confidence. Returns how many were left out.
    pub fn keep_confident(&mut self, ball: f32, player: f32) -> usize {
        let mut dropped = 0;
        for cams in self.frames.values_mut() {
            for dets in cams.iter_mut().flatten() {
                let before = dets.len();
                dets.retain(|d| {
                    let min = if d.class_id == crate::class_roles::PLAYER_CLASS {
                        player
                    } else {
                        ball
                    };
                    d.confidence >= min
                });
                dropped += before - dets.len();
            }
        }
        dropped
    }

    /// Apply `mask` to detections saved without one, as a live export
    /// with the mask would have filtered them; masks change with the
    /// frame's time (frame / fps). Names `outside_class` `outside_name`
    /// when the mask re-labels to it. Returns how many were left out.
    pub fn apply_field_mask(
        &mut self,
        mask: &crate::FieldMask,
        outside_class: u16,
        outside_name: &str,
    ) -> usize {
        let fps = f64::from(self.header.settings.fps).max(1e-3);
        let mut dropped = 0;
        for (&f, cams) in self.frames.iter_mut() {
            let index = mask.index_at(f as f64 / fps);
            for dets in cams.iter_mut().flatten() {
                let before = dets.len();
                *dets = mask.filter(index, std::mem::take(dets));
                dropped += before - dets.len();
            }
        }
        if mask.outside_class() == Some(outside_class) {
            crate::roi_filter::name_class(
                &mut self.header.class_names,
                outside_class,
                outside_name,
            );
        }
        if let Some(class) = mask.hoop_class() {
            crate::roi_filter::name_class(
                &mut self.header.class_names,
                class,
                crate::BALL_HOOP_NAME,
            );
        }
        dropped
    }

    /// Whether every frame from `from` to `to` (source frames, inclusive)
    /// is within a covered range.
    pub fn covers(&self, from: u64, to: u64) -> bool {
        self.coverage().iter().any(|&(a, b)| a <= from && to <= b)
    }
}

fn write_file(path: &Path, header: &CacheHeader, frames: &Frames) -> std::io::Result<()> {
    let tmp = path.with_extension("partial");
    {
        let mut w = BufWriter::new(std::fs::File::create(&tmp)?);
        serde_json::to_writer(&mut w, header)?;
        writeln!(w)?;
        for (&f, cams) in frames {
            for (c, dets) in cams.iter().enumerate() {
                let Some(dets) = dets else { continue };
                let line = Line {
                    f,
                    c: c as u8,
                    d: dets
                        .iter()
                        .map(|d| {
                            (
                                d.class_id,
                                d.confidence,
                                d.center_x,
                                d.center_y,
                                d.width,
                                d.height,
                            )
                        })
                        .collect(),
                };
                serde_json::to_writer(&mut w, &line)?;
                writeln!(w)?;
            }
        }
        w.flush()?;
    }
    std::fs::rename(&tmp, path)
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Wraps the detector stack and saves what it reports, written to the
/// cache file when the session drops the detector. Frames already in a
/// file with the same settings are kept, so exports of different parts
/// of a match add up.
pub struct Recorder {
    inner: Box<dyn UnifiedDetector>,
    path: PathBuf,
    settings: DetectionSettings,
    fps: f64,
    frame: Option<u64>,
    frames: Frames,
    recorded: usize,
    warned_no_time: bool,
}

impl Recorder {
    /// Record `inner`'s output to `path`. An existing file with the same
    /// settings is loaded and extended; any other file is moved to
    /// [`backup_path`] (replacing an older backup) and a new one started.
    pub fn new(
        inner: Box<dyn UnifiedDetector>,
        path: PathBuf,
        settings: DetectionSettings,
    ) -> Self {
        let frames = match CacheFile::read(&path) {
            Ok(old) if old.header.settings.mismatch(&settings).is_none() => {
                log::info!(
                    "Detection cache: adding to {} ({} frames already saved)",
                    path.display(),
                    old.frame_count()
                );
                old.frames
            }
            Ok(old) => {
                let backup = backup_path(&path);
                log::info!(
                    "Detection cache: starting a new {} ({}); the old one ({} frames) is kept as {}",
                    path.display(),
                    old.header.settings.mismatch(&settings).unwrap_or_default(),
                    old.frame_count(),
                    backup.display()
                );
                if let Err(e) = std::fs::rename(&path, &backup) {
                    log::error!(
                        "Detection cache: could not keep {} as {}: {e}",
                        path.display(),
                        backup.display()
                    );
                }
                Frames::new()
            }
            Err(_) => {
                log::info!("Detection cache: saving detections to {}", path.display());
                Frames::new()
            }
        };
        Self {
            fps: settings.fps as f64,
            inner,
            path,
            settings,
            frame: None,
            frames,
            recorded: 0,
            warned_no_time: false,
        }
    }
}

impl UnifiedDetector for Recorder {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn detect(
        &mut self,
        camera: CameraId,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let dets = self.inner.detect(camera, frame)?;
        match self.frame {
            Some(f) => {
                self.frames.entry(f).or_default()[cam_index(camera)] = Some(dets.clone());
                self.recorded += 1;
            }
            None if !self.warned_no_time => {
                self.warned_no_time = true;
                log::warn!("Detection cache: the source reports no frame times, nothing is saved");
            }
            None => {}
        }
        Ok(dets)
    }

    fn class_names(&self) -> Option<&[String]> {
        self.inner.class_names()
    }

    fn set_frame_time(&mut self, secs: f64) {
        self.frame = Some((secs * self.fps).round().max(0.0) as u64);
        self.inner.set_frame_time(secs);
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        if self.recorded == 0 {
            return;
        }
        let header = CacheHeader {
            format: FORMAT.into(),
            version: VERSION,
            settings: self.settings.clone(),
            class_names: self
                .inner
                .class_names()
                .map(<[String]>::to_vec)
                .unwrap_or_default(),
            written: now_secs(),
        };
        match write_file(&self.path, &header, &self.frames) {
            Ok(()) => log::info!(
                "Detection cache: saved {} detector calls ({} frames in the file) to {}",
                self.recorded,
                self.frames.len(),
                self.path.display()
            ),
            Err(e) => log::error!(
                "Detection cache: could not write {}: {e}",
                self.path.display()
            ),
        }
    }
}

/// A detector that returns saved detections instead of running models.
///
/// Detections are looked up by source frame. The detection interval's
/// phase depends on where an export starts, so a frame that was not a
/// detection step when recording takes the nearest saved frame within
/// the interval (earlier first). A frame with nothing saved near it
/// reports nothing, and the misses are counted in the end-of-run log.
pub struct Replay {
    file: CacheFile,
    fps: f64,
    window: u64,
    frame: Option<u64>,
    hits: u64,
    misses: u64,
    /// Hindsight ball path, see [`Replay::with_ball_path`].
    ball_path: Option<BallPathFilter>,
}

/// The hindsight ball path a [`Replay`] reports.
struct BallPathFilter {
    /// Per saved frame: the one ball detection to report (camera, index).
    chosen: std::collections::HashMap<u64, (usize, usize)>,
    /// The ball classes it replaces.
    ball_classes: Vec<u16>,
    /// The class the chosen ball is reported as.
    report_as: u16,
}

/// Saved ball detections laid out as [`hindsight`](crate::hindsight)
/// steps, with where each candidate came from.
pub struct BallSteps {
    /// One step per saved frame, in time order.
    pub steps: Vec<crate::hindsight::PathStep>,
    /// Per step: the saved frame and, per candidate, (camera, index).
    pub origin: Vec<(u64, Vec<(usize, usize)>)>,
}

impl CacheFile {
    /// Lay the saved detections out as hindsight steps. `map` turns a
    /// camera point (normalized) in a source frame into panorama (yaw,
    /// pitch); detections it can't map are left out. `ball` and `outside`
    /// are the ball classes (in the field, outside it), `player` the
    /// player class. With `hoops`, outside balls near one are marked so,
    /// and those saved as [`BALL_HOOP_CLASS`](crate::BALL_HOOP_CLASS) are
    /// candidates too; without, they are left out.
    pub fn ball_steps(
        &self,
        map: impl Fn(u64, CameraId, f32, f32) -> Option<(f32, f32)>,
        ball: u16,
        outside: u16,
        player: u16,
        hoops: Option<&crate::HoopAreas>,
    ) -> BallSteps {
        use crate::hindsight::HoopBall;
        let fps = self.header.settings.fps.max(1.0) as f64;
        let mut steps = Vec::with_capacity(self.frames.len());
        let mut origin = Vec::with_capacity(self.frames.len());
        for (&f, cams) in &self.frames {
            let mut step = crate::hindsight::PathStep {
                t: f as f64 / fps,
                ..Default::default()
            };
            let mut from = Vec::new();
            for (ci, dets) in cams.iter().enumerate() {
                let Some(dets) = dets else { continue };
                for (k, d) in dets.iter().enumerate() {
                    let Some((yaw, pitch)) = map(f, cam_of(ci as u8), d.center_x, d.center_y)
                    else {
                        continue;
                    };
                    let near_hoop = || {
                        hoops.is_some_and(|h| {
                            h.contains(step.t, cam_of(ci as u8), d.center_x, d.center_y)
                        })
                    };
                    let hoop_only = d.class_id == crate::BALL_HOOP_CLASS;
                    if d.class_id == ball || d.class_id == outside || (hoop_only && near_hoop()) {
                        let hoop = match d.class_id {
                            c if c == ball => HoopBall::No,
                            _ if hoop_only => HoopBall::HoopOnly,
                            _ if near_hoop() => HoopBall::NearField,
                            _ => HoopBall::No,
                        };
                        step.cands.push(crate::hindsight::PathCand {
                            yaw,
                            pitch,
                            conf: d.confidence,
                            outside: d.class_id != ball,
                            rejected: None,
                            hoop,
                        });
                        from.push((ci, k));
                    } else if d.class_id == player {
                        step.players.push((yaw, pitch));
                    }
                }
            }
            steps.push(step);
            origin.push((f, from));
        }
        BallSteps { steps, origin }
    }
}

impl Replay {
    /// Replay `file`.
    pub fn new(file: CacheFile) -> Self {
        Self {
            fps: file.header.settings.fps as f64,
            window: file.header.settings.detection_interval.max(1) - 1,
            file,
            frame: None,
            hits: 0,
            misses: 0,
            ball_path: None,
        }
    }

    /// Report only the ball on `path` (from [`choose_ball_path`] over
    /// `steps`), as class `report_as`; other detections of the
    /// `ball_classes` are dropped. Players and other classes are kept.
    ///
    /// [`choose_ball_path`]: crate::hindsight::choose_ball_path
    pub fn with_ball_path(
        mut self,
        steps: &BallSteps,
        path: &[Option<usize>],
        ball_classes: Vec<u16>,
        report_as: u16,
    ) -> Self {
        let chosen = steps
            .origin
            .iter()
            .zip(path)
            .filter_map(|((f, from), k)| k.map(|k| (*f, from[k])))
            .collect();
        self.ball_path = Some(BallPathFilter {
            chosen,
            ball_classes,
            report_as,
        });
        self
    }

    /// Whether the saved detector reported players.
    pub fn has_players(&self) -> bool {
        self.file.header.class_names.iter().any(|n| n == "person")
    }

    /// The saved frame used for frame `f` and its detections.
    fn lookup(&self, f: u64, cam: usize) -> Option<(u64, &Vec<Detection>)> {
        let at = |g: u64| {
            self.file
                .frames
                .get(&g)
                .and_then(|c| c[cam].as_ref())
                .map(|d| (g, d))
        };
        (0..=self.window)
            .find_map(|d| at(f.saturating_sub(d)).or_else(|| if d > 0 { at(f + d) } else { None }))
    }
}

impl UnifiedDetector for Replay {
    fn name(&self) -> &'static str {
        "replay"
    }

    fn detect(
        &mut self,
        camera: CameraId,
        _frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let ci = cam_index(camera);
        let found = self
            .frame
            .and_then(|f| self.lookup(f, ci))
            .map(|(g, dets)| match &self.ball_path {
                None => dets.clone(),
                Some(BallPathFilter {
                    chosen,
                    ball_classes,
                    report_as,
                }) => {
                    let pick = chosen.get(&g).filter(|(c, _)| *c == ci).map(|(_, k)| *k);
                    dets.iter()
                        .enumerate()
                        .filter_map(|(k, d)| {
                            if !ball_classes.contains(&d.class_id) {
                                Some(*d)
                            } else if pick == Some(k) {
                                Some(Detection {
                                    class_id: *report_as,
                                    ..*d
                                })
                            } else {
                                None
                            }
                        })
                        .collect()
                }
            });
        match found {
            Some(d) => {
                self.hits += 1;
                Ok(d)
            }
            None => {
                self.misses += 1;
                Ok(Vec::new())
            }
        }
    }

    fn class_names(&self) -> Option<&[String]> {
        Some(&self.file.header.class_names)
    }

    fn set_frame_time(&mut self, secs: f64) {
        self.frame = Some((secs * self.fps).round().max(0.0) as u64);
    }
}

impl Drop for Replay {
    fn drop(&mut self) {
        if self.misses > 0 {
            log::warn!(
                "Detection cache: {} of {} detector calls had no saved detections \
                 (outside the saved part of the video); they reported nothing",
                self.misses,
                self.hits + self.misses
            );
        } else if self.hits > 0 {
            log::info!(
                "Detection cache: replayed {} detector calls, none missing",
                self.hits
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reports one ball per call whose x is the frame time.
    struct Probe {
        t: f64,
    }

    impl UnifiedDetector for Probe {
        fn name(&self) -> &'static str {
            "probe"
        }
        fn detect(
            &mut self,
            camera: CameraId,
            _frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            Ok(vec![Detection {
                camera,
                class_id: 0,
                confidence: 0.5,
                center_x: self.t as f32,
                center_y: 0.25,
                width: 0.01,
                height: 0.02,
            }])
        }
        fn class_names(&self) -> Option<&[String]> {
            None
        }
        fn set_frame_time(&mut self, secs: f64) {
            self.t = secs;
        }
    }

    fn settings(interval: u64) -> DetectionSettings {
        DetectionSettings {
            videos: vec!["l.mp4".into(), "r.mp4".into()],
            fps: 30.0,
            tracking_mode: "Field".into(),
            models: vec![ModelStamp {
                role: "ball".into(),
                name: "ball.onnx".into(),
                bytes: 1,
                modified: 2,
            }],
            ball_confidence: 0.12,
            player_confidence: 0.4,
            detection_interval: interval,
            player_interval: 6,
            static_spot_secs: 20.0,
            field_masks: "[]".into(),
            hoops: String::new(),
            sync: String::new(),
        }
    }

    fn frame() -> DetectorFrame<'static> {
        DetectorFrame::Cpu(reco_core::detect::detector::RawFrame {
            y: &[],
            chroma: reco_core::detect::detector::ChromaFormat::Nv12 { uv: &[] },
            width: 0,
            height: 0,
        })
    }

    fn record(path: &Path, from: u64, to: u64, interval: u64) {
        let mut r = Recorder::new(
            Box::new(Probe { t: 0.0 }),
            path.to_path_buf(),
            settings(interval),
        );
        for f in (from..=to).step_by(interval as usize) {
            r.set_frame_time(f as f64 / 30.0);
            r.detect(CameraId::Left, &frame()).unwrap();
            r.detect(CameraId::Right, &frame()).unwrap();
        }
    }

    fn tmp(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("reco_dc_{}_{name}", std::process::id()));
        let _ = std::fs::remove_file(&p);
        p
    }

    #[test]
    fn replay_returns_what_was_recorded() {
        let path = tmp("roundtrip.jsonl");
        record(&path, 300, 400, 2);
        let mut rp = Replay::new(CacheFile::read(&path).unwrap());
        rp.set_frame_time(310.0 / 30.0);
        let d = rp.detect(CameraId::Right, &frame()).unwrap();
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].camera, CameraId::Right);
        assert!((d[0].center_x - 310.0 / 30.0).abs() < 1e-4);
        // An odd frame (other interval phase) takes the frame before.
        rp.set_frame_time(311.0 / 30.0);
        let d = rp.detect(CameraId::Left, &frame()).unwrap();
        assert!((d[0].center_x - 310.0 / 30.0).abs() < 1e-4);
        // Outside the saved range: nothing.
        rp.set_frame_time(500.0 / 30.0);
        assert!(rp.detect(CameraId::Left, &frame()).unwrap().is_empty());
        assert_eq!(rp.misses, 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn recording_again_adds_to_a_matching_file() {
        let path = tmp("merge.jsonl");
        record(&path, 0, 100, 2);
        record(&path, 300, 400, 2);
        let f = CacheFile::read(&path).unwrap();
        assert_eq!(f.coverage(), vec![(0, 100), (300, 400)]);
        assert!(f.covers(10, 90));
        assert!(!f.covers(90, 310));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn recording_with_other_settings_replaces_the_file() {
        let path = tmp("replace.jsonl");
        record(&path, 0, 100, 2);
        record(&path, 300, 400, 3);
        let f = CacheFile::read(&path).unwrap();
        assert_eq!(f.header.settings.detection_interval, 3);
        assert_eq!(f.coverage(), vec![(300, 399)]);
        // The old detections are kept as the backup.
        let backup = backup_path(&path);
        let old = CacheFile::read(&backup).unwrap();
        assert_eq!(old.header.settings.detection_interval, 2);
        assert_eq!(old.coverage(), vec![(0, 100)]);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&backup);
    }

    #[test]
    fn backup_sits_beside_the_file() {
        assert_eq!(
            backup_path(Path::new("games/REC-1_detections.jsonl")),
            PathBuf::from("games/REC-1_detections.prev.jsonl")
        );
    }

    #[test]
    fn a_higher_confidence_replays_lower_confidence_detections() {
        let saved = settings(2);
        let mut higher = saved.clone();
        higher.ball_confidence = 0.25;
        assert!(
            saved.mismatch(&higher).is_some(),
            "a recording can't add to it"
        );
        assert!(saved.replay_mismatch(&higher).is_none());
        let mut lower = saved.clone();
        lower.ball_confidence = 0.05;
        assert!(
            saved
                .replay_mismatch(&lower)
                .unwrap()
                .contains("confidence")
        );
        // Higher ball confidence but lower player confidence: no.
        let mut mixed = higher.clone();
        mixed.player_confidence = 0.3;
        assert!(saved.replay_mismatch(&mixed).is_some());
    }

    #[test]
    fn keep_confident_leaves_out_weak_detections_by_role() {
        let det = |class_id, confidence| Detection {
            camera: CameraId::Left,
            class_id,
            confidence,
            center_x: 0.5,
            center_y: 0.5,
            width: 0.01,
            height: 0.01,
        };
        let mut frames = Frames::new();
        frames.insert(
            10,
            [
                Some(vec![
                    det(crate::class_roles::BALL_CLASS, 0.2),
                    det(crate::class_roles::BALL_CLASS, 0.3),
                    det(crate::class_roles::BALL_OUTSIDE_CLASS, 0.1),
                    det(crate::class_roles::PLAYER_CLASS, 0.3),
                    det(crate::class_roles::PLAYER_CLASS, 0.5),
                ]),
                None,
            ],
        );
        let mut file = CacheFile {
            header: CacheHeader {
                format: FORMAT.into(),
                version: VERSION,
                settings: settings(2),
                class_names: vec![],
                written: 0,
            },
            frames,
        };
        assert_eq!(file.keep_confident(0.25, 0.4), 3);
        let (_, [left, _]) = file.frames().next().unwrap();
        let kept: Vec<f32> = left.unwrap().iter().map(|d| d.confidence).collect();
        assert_eq!(kept, vec![0.3, 0.5]);
    }

    #[test]
    fn detections_without_masks_replay_with_masks_but_not_back() {
        let saved = settings(2);
        let mut masked = saved.clone();
        masked.field_masks = r#"[{"start_secs":0.0}]"#.into();
        assert!(saved.mismatch(&masked).is_some(), "a recording can't add");
        assert!(saved.replay_mismatch(&masked).is_none());
        assert!(
            masked
                .replay_mismatch(&saved)
                .unwrap()
                .contains("field masks"),
            "masked detections can't be unmasked"
        );
        let mut other = masked.clone();
        other.field_masks = r#"[{"start_secs":5.0}]"#.into();
        assert!(masked.replay_mismatch(&other).is_some());
    }

    #[test]
    fn apply_field_mask_filters_saved_detections_by_frame_time() {
        use crate::class_roles::{BALL_CLASS, BALL_OUTSIDE_CLASS, PLAYER_CLASS};
        use reco_core::calibration::{FieldRoi, FieldRoiChange};
        let det = |class_id, x: f32, y: f32| Detection {
            camera: CameraId::Left,
            class_id,
            confidence: 0.9,
            center_x: x,
            center_y: y,
            width: 0.01,
            height: 0.02,
        };
        let square = |x0: f64, x1: f64| FieldRoi {
            goals: Vec::new(),
            left: vec![[x0, 0.2], [x1, 0.2], [x1, 0.8], [x0, 0.8]],
            right: Vec::new(),
        };
        // Field [0.2, 0.8] until 10 s, then [0.0, 0.4].
        let mask = crate::FieldMask::scheduled(vec![
            FieldRoiChange {
                start_secs: 0.0,
                roi: square(0.2, 0.8),
            },
            FieldRoiChange {
                start_secs: 10.0,
                roi: square(0.0, 0.4),
            },
        ])
        .with_class_anchor(PLAYER_CLASS, crate::RoiAnchor::Feet)
        .with_outside_class(
            BALL_CLASS,
            BALL_OUTSIDE_CLASS,
            crate::OutsideBand::default(),
        );
        let row = || {
            Some(vec![
                det(PLAYER_CLASS, 0.5, 0.5),  // mid frame
                det(PLAYER_CLASS, 0.95, 0.5), // far right: off both fields
                det(BALL_CLASS, 0.43, 0.5),   // just right of the second field
            ])
        };
        let mut frames = Frames::new();
        frames.insert(30, [row(), None]); // 1 s
        let right = row().map(|d| {
            d.into_iter()
                .map(|d| Detection {
                    camera: CameraId::Right,
                    ..d
                })
                .collect()
        });
        frames.insert(330, [row(), right]); // 11 s; right camera unmasked
        let mut file = CacheFile {
            header: CacheHeader {
                format: FORMAT.into(),
                version: VERSION,
                settings: settings(2),
                class_names: vec!["ball".into(), "player".into()],
                written: 0,
            },
            frames,
        };
        assert_eq!(
            file.apply_field_mask(&mask, BALL_OUTSIDE_CLASS, "ball_outside"),
            3
        );
        let rows: Vec<_> = file.frames().collect();
        let classes = |d: &[Detection]| d.iter().map(|d| d.class_id).collect::<Vec<_>>();
        // 1 s: the first mask keeps the mid player and the ball.
        assert_eq!(
            classes(rows[0].1[0].unwrap()),
            vec![PLAYER_CLASS, BALL_CLASS]
        );
        // 11 s: mid frame is off the second field; the ball beside it
        // is kept as outside the field.
        assert_eq!(classes(rows[1].1[0].unwrap()), vec![BALL_OUTSIDE_CLASS]);
        assert_eq!(
            rows[1].1[1].unwrap().len(),
            3,
            "no mask for the right camera"
        );
        assert_eq!(
            file.header.class_names[BALL_OUTSIDE_CLASS as usize],
            "ball_outside"
        );
    }

    #[test]
    fn mismatch_names_the_difference() {
        let a = settings(2);
        assert!(a.mismatch(&a.clone()).is_none());
        let mut b = a.clone();
        b.models[0].bytes = 9;
        assert!(a.mismatch(&b).unwrap().contains("model file has changed"));
        let mut c = a.clone();
        c.ball_confidence = 0.2;
        assert!(a.mismatch(&c).unwrap().contains("confidence"));
        let mut d = a.clone();
        d.videos[0] = "other.mp4".into();
        assert!(a.mismatch(&d).unwrap().contains("other videos"));
    }

    #[test]
    fn detections_saved_without_hoops_replay_but_lack_them() {
        let saved = DetectionSettings {
            field_masks: r#"[{"start_secs":0.0}]"#.into(),
            ..settings(2)
        };
        let want = DetectionSettings {
            hoops: "[[0.0,[]]]".into(),
            ..saved.clone()
        };
        assert!(saved.replay_mismatch(&want).is_none());
        assert!(want.replay_mismatch(&saved).is_none());
        assert!(saved.mismatch(&want).unwrap().contains("hoops"));
        assert!(saved.lacks_hoops(&want) && !want.lacks_hoops(&saved));
        assert!(!want.lacks_hoops(&want));
        // Saved without any mask, nothing was left out.
        let raw = settings(2);
        assert!(!raw.lacks_hoops(&want));
    }
}
