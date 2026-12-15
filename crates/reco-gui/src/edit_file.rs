//! Per-match edit file: the export start/end range and the timeline cuts,
//! saved next to the left video as `<left stem>_edit.json`.
//!
//! The file sits beside `<left stem>_calibration.json` but is kept
//! separate from it: a calibration describes a camera rig and is reused
//! across matches, while the edit belongs to one recording. The file
//! names the videos it was made for, so loading it against different
//! footage is detected instead of silently applying cuts to the wrong
//! match. It also records where the right videos and the calibration
//! are, so picking the left video can offer to load the whole session
//! (see [`plan_reload`]).
//!
//! Format (version 1), times in seconds on the stitched timeline:
//!
//! ```json
//! {
//!   "version": 1,
//!   "left": ["match_left.mp4"],
//!   "right": ["match_right.mp4"],
//!   "right_paths": ["../right/match_right.mp4"],
//!   "calibration": "match_left_calibration.json",
//!   "duration_secs": 5400.0,
//!   "start_secs": 120.0,
//!   "end_secs": 5350.0,
//!   "cuts": [{ "start": 2820.0, "end": 3720.0 }],
//!   "field_masks": [
//!     { "start_secs": 0.0, "left": [[0.1, 0.9], ...], "right": [...] },
//!     { "start_secs": 3000.0, "left": [...], "right": [...] }
//!   ],
//!   "camera_framing": {
//!     "tightest_fov_deg": 22.0, "preferred_fov_deg": 34.0,
//!     "widest_fov_deg": 52.0, "pitch_deg": -3.5
//!   }
//! }
//! ```
//!
//! `image` (optional) is the match's brightness, contrast and
//! saturation, in the units of
//! [`ImageAdjust`](reco_core::render::image_adjust::ImageAdjust):
//! `{ "brightness": 0.05, "contrast": 1.2, "saturation": 1.3 }`; missing
//! means unchanged.
//!
//! `camera_framing` holds the planned camera's framing for this match
//! (zoom limits, preferred view, tilt), set from the preview; each value
//! is optional and falls back to a default when missing.
//!
//! `left_paths` / `right_paths` / `calibration_path` are relative to the
//! file's folder (`/`-separated, absolute when on another drive) and are
//! omitted when the files sit next to it. The plain names stay the
//! identity check, so a moved footage folder still matches.
//!
//! Pure data and file I/O, no Slint types, so it is unit tested here.

use std::path::{Component, Path, PathBuf};

use reco_io::stitch_job::InputPath;
use serde::{Deserialize, Serialize};

/// Current format version. Files with a newer version are refused rather
/// than half-read.
pub const VERSION: u32 = 1;

/// How far the recorded clip duration may differ from the loaded one
/// before the file is treated as belonging to other footage.
const DURATION_TOLERANCE_SECS: f64 = 1.0;

/// One removed time range.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CutEntry {
    /// Start of the cut, seconds.
    pub start: f64,
    /// End of the cut, seconds.
    pub end: f64,
}

/// The planned camera's framing for a match, set from the preview's view
/// ("use this view as the tightest / preferred / widest"). FOVs are
/// vertical degrees; the tilt is the level pitch (against the horizon)
/// of the view it was captured from. Missing values use defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CameraFraming {
    /// Most zoomed-in view allowed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tightest_fov_deg: Option<f64>,
    /// The view the planner aims for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_fov_deg: Option<f64>,
    /// Most zoomed-out view allowed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub widest_fov_deg: Option<f64>,
    /// Camera tilt, degrees against the horizon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_deg: Option<f64>,
    /// Keep views inside the cameras' coverage (the preview's
    /// "constrained look"); `Some(false)` allows black edges, also in
    /// the export. `None` = on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constrained_look: Option<bool>,
}

impl CameraFraming {
    /// Whether views stay inside the coverage (default on).
    pub fn fits_coverage(&self) -> bool {
        self.constrained_look.unwrap_or(true)
    }
}

impl CameraFraming {
    /// True when nothing is set.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// One recording's camera sync (see [`reco_core::sync`]): the cameras
/// were (re)started together here, and `offset` holds from `left_frame`
/// on. Measured by Auto sync and adjustable by hand.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordingSync {
    /// First frame of the recording on the joined left input.
    pub left_frame: u64,
    /// Sync offset from here on, frames (right frame minus left frame).
    pub offset: i64,
    /// The recording's first files, for display.
    #[serde(default)]
    pub files: String,
    /// The offset Auto sync measured (differs from `offset` when edited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<i64>,
    /// Lag from sound, frames, within the recording's first files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sound_frames: Option<f64>,
    /// Lag from rig sway, frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sway_frames: Option<f64>,
    /// How the measurement went, for the user.
    #[serde(default)]
    pub note: String,
}

/// Contents of an `_edit.json` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditFile {
    /// Format version, see [`VERSION`].
    pub version: u32,
    /// Left input file names (several for chained recordings).
    pub left: Vec<String>,
    /// Right input file names.
    pub right: Vec<String>,
    /// Where the left files are, relative to this file's folder; empty
    /// when they all sit next to it. See the module docs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub left_paths: Vec<String>,
    /// Where the right files are; same rules as `left_paths`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub right_paths: Vec<String>,
    /// Calibration file name in use when the edit was saved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<String>,
    /// Where the calibration is, when not next to this file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_path: Option<String>,
    /// Clip length the edit was made against.
    pub duration_secs: f64,
    /// Export start.
    pub start_secs: f64,
    /// Export end.
    pub end_secs: f64,
    /// Removed ranges, sorted.
    #[serde(default)]
    pub cuts: Vec<CutEntry>,
    /// Field masks for this match, sorted by start time (see
    /// [`crate::field_masks`]). Empty: the calibration's mask applies.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub field_masks: Vec<reco_core::calibration::FieldRoiChange>,
    /// The planned camera's framing for this match (see [`CameraFraming`]).
    #[serde(default, skip_serializing_if = "CameraFraming::is_empty")]
    pub camera_framing: CameraFraming,
    /// Camera sync per recording (empty: the calibration's sync offset
    /// for the whole match). The first entry starts at frame 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recording_sync: Vec<RecordingSync>,
    /// The game log imported from the phone app, with where it sits on
    /// the timeline (see [`crate::game_log`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_log: Option<crate::game_log::GameLogEntry>,
    /// Brightness, contrast and saturation for this match (`None` =
    /// unchanged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<ImageEntry>,
    /// Ball detections marked "not the ball" (see
    /// [`reco_autocam::hindsight::NotBallMark`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_ball: Vec<NotBallEntry>,
    /// Camera review moments checked and found right (see
    /// [`CheckedMoment`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checked_moments: Vec<CheckedMoment>,
    /// Frames flagged in the camera review as training images (the ball
    /// missed), see [`TrainingFlag`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub training_flags: Vec<TrainingFlag>,
}

/// A frame flagged as a training image: where in the match, and, when
/// the user pointed at it, where the ball is (camera and normalized
/// point in that camera's image).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingFlag {
    /// Match frame (the timeline's frame number).
    pub frame: u64,
    /// Match time, seconds (frame / the source's nominal rate).
    pub secs: f64,
    /// `"left"` or `"right"`, when the ball's position was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    /// The ball, normalized in that camera's image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<f32>,
    /// See `x`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<f32>,
    /// `false_positive` for a detection that wasn't the ball; `None` for
    /// a missed ball.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// The flagged detection's box `[x1, y1, x2, y2]`, normalized in that
    /// camera's image (false positives).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[f32; 4]>,
}

impl TrainingFlag {
    /// The flag type: `missed_ball` unless set.
    pub fn kind(&self) -> &str {
        self.kind.as_deref().unwrap_or("missed_ball")
    }
}

/// A camera review moment (the camera away from most players) checked
/// and found right: its source time span, seconds. A moment found again
/// after the plan changes counts as checked when it overlaps this span.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CheckedMoment {
    /// Start, seconds.
    pub start: f64,
    /// End, seconds.
    pub end: f64,
}

impl CheckedMoment {
    /// Whether the span `start..=end` overlaps this one.
    pub fn covers(&self, start: f64, end: f64) -> bool {
        start <= self.end && end >= self.start
    }
}

/// A "not the ball" mark as saved: a saved ball detection's source time,
/// camera (`"left"` or `"right"`) and box centre in that camera's image
/// (normalized).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotBallEntry {
    /// Source time, seconds.
    pub secs: f64,
    /// `"left"` or `"right"`.
    pub camera: String,
    /// Box centre, normalized.
    pub x: f32,
    /// See `x`.
    pub y: f32,
}

#[cfg(feature = "autocam")]
impl NotBallEntry {
    /// The entry for `mark`.
    pub fn of(mark: &reco_autocam::hindsight::NotBallMark) -> Self {
        use reco_core::detect::detector::CameraId;
        Self {
            secs: mark.secs,
            camera: match mark.camera {
                CameraId::Left => "left",
                CameraId::Right => "right",
            }
            .into(),
            x: mark.x,
            y: mark.y,
        }
    }

    /// The mark, or `None` for an unknown camera or a non-finite value.
    pub fn mark(&self) -> Option<reco_autocam::hindsight::NotBallMark> {
        use reco_core::detect::detector::CameraId;
        let camera = match self.camera.as_str() {
            "left" => CameraId::Left,
            "right" => CameraId::Right,
            _ => return None,
        };
        (self.secs.is_finite() && self.x.is_finite() && self.y.is_finite()).then_some(
            reco_autocam::hindsight::NotBallMark {
                secs: self.secs,
                camera,
                x: self.x,
                y: self.y,
            },
        )
    }
}

/// A match's image adjustment as saved (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImageEntry {
    /// Added to luma, full-scale units (0 = unchanged).
    pub brightness: f32,
    /// Luma scale around mid-grey (1 = unchanged).
    pub contrast: f32,
    /// Chroma scale (1 = unchanged).
    pub saturation: f32,
}

impl ImageEntry {
    /// The entry for `adjust`, or `None` when it changes nothing.
    pub fn of(adjust: reco_core::render::image_adjust::ImageAdjust) -> Option<Self> {
        (!adjust.is_neutral()).then_some(Self {
            brightness: adjust.brightness,
            contrast: adjust.contrast,
            saturation: adjust.saturation,
        })
    }

    /// The adjustment to render, or neutral when the saved values are
    /// out of range (a hand-edited file).
    pub fn adjust(self) -> reco_core::render::image_adjust::ImageAdjust {
        let a = reco_core::render::image_adjust::ImageAdjust {
            brightness: self.brightness,
            contrast: self.contrast,
            saturation: self.saturation,
        };
        match a.validate() {
            Ok(()) => a,
            Err(e) => {
                log::warn!("Edit file image settings ignored: {e}");
                reco_core::render::image_adjust::ImageAdjust::NEUTRAL
            }
        }
    }
}

impl EditFile {
    /// True when nothing is trimmed, cut or masked: the whole clip is
    /// kept with the calibration's field mask. Such a state is not worth
    /// a new file.
    pub fn is_untrimmed(&self) -> bool {
        self.cuts.is_empty()
            && self.field_masks.is_empty()
            && self.camera_framing.is_empty()
            && self.recording_sync.is_empty()
            && self.game_log.is_none()
            && self.image.is_none()
            && self.start_secs <= 0.0
            && self.end_secs >= self.duration_secs
    }

    /// Where the trim ends on a clip `clip_secs` long: an end at the
    /// clip's end stays there when the same clip is now measured longer.
    pub fn trim_end(&self, clip_secs: f64) -> f64 {
        let whole = self.duration_secs > 0.0 && self.end_secs >= self.duration_secs - 0.05;
        let same_clip = (self.duration_secs - clip_secs).abs() <= 0.005 * clip_secs;
        if self.end_secs <= 0.0 || (whole && same_clip) {
            clip_secs
        } else {
            self.end_secs.min(clip_secs)
        }
    }

    /// Check the file was made for these inputs. Returns a user-facing
    /// reason when it was not.
    /// How this file fits the loaded inputs (file names, clip length).
    /// Inputs that only add or drop files at the end keep every time in
    /// the shared part, so the edit still applies there.
    pub fn fit(&self, left: &[String], right: &[String], duration_secs: f64) -> Fit {
        if self.check_matches(left, right, duration_secs).is_ok() {
            return Fit::Exact;
        }
        let shares_start = |saved: &[String], now: &[String]| {
            let n = saved.len().min(now.len());
            n > 0 && saved[..n] == now[..n]
        };
        let (grew, shrank) = (
            left.len() >= self.left.len() && right.len() >= self.right.len(),
            left.len() <= self.left.len() && right.len() <= self.right.len(),
        );
        if shares_start(&self.left, left)
            && shares_start(&self.right, right)
            && (grew || shrank)
            && (self.left.len() != left.len() || self.right.len() != right.len())
        {
            let what = if grew { "more" } else { "fewer" };
            return Fit::SameStart(format!(
                "it was saved for {} / {}; these videos have {what} files at the end, so the \
                 times still line up",
                self.left.join(", "),
                self.right.join(", ")
            ));
        }
        match self.check_matches(left, right, duration_secs) {
            Err(reason) => Fit::Mismatch(reason),
            Ok(()) => Fit::Exact,
        }
    }

    pub fn check_matches(
        &self,
        left: &[String],
        right: &[String],
        duration_secs: f64,
    ) -> Result<(), String> {
        if self.left != left || self.right != right {
            return Err(format!(
                "it was saved for {} / {}",
                self.left.join(", "),
                self.right.join(", ")
            ));
        }
        // Clip lengths were once estimated from the declared frame rate,
        // up to a few tenths of a percent short.
        let tolerance = DURATION_TOLERANCE_SECS.max(0.005 * duration_secs);
        if (self.duration_secs - duration_secs).abs() > tolerance {
            return Err(format!(
                "it was saved for a {:.0} s clip, but this one is {:.0} s",
                self.duration_secs, duration_secs
            ));
        }
        Ok(())
    }
}

/// How a saved edit file fits the loaded inputs (see [`EditFile::fit`]).
#[derive(Debug, Clone, PartialEq)]
pub enum Fit {
    /// Made for these files.
    Exact,
    /// Made for the same first files, with files added or dropped at the
    /// end: times line up, so it applies (cut to the shorter clip). Says
    /// what differs.
    SameStart(String),
    /// Made for other files: applying it could put cuts and masks in the
    /// wrong places. Says why.
    Mismatch(String),
}

/// Copy `path` to a dated backup beside it (`<stem>.<date>_<time>.json`,
/// UTC) before it is replaced. Returns the backup's path.
pub fn backup(path: &Path) -> Result<PathBuf, String> {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "edit".into());
    let mut to = path.with_file_name(format!("{stem}.{}.json", utc_stamp(secs)));
    // Two backups in the same minute: number them.
    let mut n = 2;
    while to.exists() {
        to = path.with_file_name(format!("{stem}.{}-{n}.json", utc_stamp(secs)));
        n += 1;
    }
    std::fs::copy(path, &to).map_err(|e| format!("could not back up {}: {e}", path.display()))?;
    Ok(to)
}

/// `YYYY-MM-DD_HHMM` (UTC) for Unix time `secs`.
fn utc_stamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}_{:02}{:02}",
        rem / 3_600,
        (rem % 3_600) / 60
    )
}

/// The edit file path for a left input: `<first left file stem>_edit.json`
/// in the same folder, matching `<stem>_calibration.json`.
pub fn path_for(left: &InputPath) -> PathBuf {
    let first = left.first_path();
    let stem = first
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "reco".into());
    first.with_file_name(format!("{stem}_edit.json"))
}

/// File names (no folders) of an input, so the edit file still matches
/// after the footage folder is moved or copied to another machine.
pub fn file_names(input: &InputPath) -> Vec<String> {
    let paths: Vec<&Path> = match input {
        InputPath::Single(p) => vec![p.as_path()],
        InputPath::Chained(ps) => ps.iter().map(PathBuf::as_path).collect(),
    };
    paths
        .into_iter()
        .map(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        })
        .collect()
}

/// The paths of an input's files.
pub fn input_paths(input: &InputPath) -> Vec<PathBuf> {
    match input {
        InputPath::Single(p) => vec![p.clone()],
        InputPath::Chained(ps) => ps.clone(),
    }
}

/// Lexically resolve `.` and `..` (no filesystem access), so a path
/// built from a relative entry reads and compares like a picked one.
pub fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else {
                    out.push(c);
                }
            }
            _ => out.push(c),
        }
    }
    out
}

/// Where `path` is as seen from `dir`, for the `*_paths` fields: `None`
/// when it sits in `dir` itself (its name says it all), a `/`-separated
/// relative path when the two share a drive/root, otherwise `path` as is.
pub fn relative_location(dir: &Path, path: &Path) -> Option<String> {
    let dir = normalize(dir);
    let path = normalize(path);
    if path.parent() == Some(dir.as_path()) {
        return None;
    }
    let base: Vec<Component> = dir.components().collect();
    let target: Vec<Component> = path.components().collect();
    let common = base.iter().zip(&target).take_while(|(a, b)| a == b).count();
    let rooted = |c: &Component| matches!(c, Component::Prefix(_) | Component::RootDir);
    // No shared drive or root: a relative path can't express it.
    if common == 0 || (base.first().is_some_and(rooted) && !base[..common].iter().any(rooted)) {
        return Some(path.to_string_lossy().into_owned());
    }
    let parts: Vec<String> = std::iter::repeat_n("..".to_string(), base.len() - common)
        .chain(
            target[common..]
                .iter()
                .map(|c| c.as_os_str().to_string_lossy().into_owned()),
        )
        .collect();
    Some(parts.join("/"))
}

/// [`relative_location`] for a list of files: empty when every file sits
/// in `dir`, else one entry per file (the plain name for those that do).
pub fn relative_locations(dir: &Path, paths: &[PathBuf]) -> Vec<String> {
    let rel: Vec<Option<String>> = paths.iter().map(|p| relative_location(dir, p)).collect();
    if rel.iter().all(Option::is_none) {
        return Vec::new();
    }
    rel.into_iter()
        .zip(paths)
        .map(|(r, p)| {
            r.unwrap_or_else(|| {
                p.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            })
        })
        .collect()
}

/// Find a recorded file: at its recorded location first, then by name
/// next to the edit file (the footage was moved or flattened).
fn resolve(dir: &Path, location: Option<&str>, name: &str) -> Option<PathBuf> {
    location
        .into_iter()
        .chain(std::iter::once(name))
        .filter(|s| !s.is_empty())
        .map(|s| normalize(&dir.join(s)))
        .find(|p| p.is_file())
}

/// What picking the left video can load from its edit file, beyond what
/// is already loaded.
#[derive(Debug, Default, PartialEq)]
pub struct ReloadPlan {
    /// Further left files of a chained recording, when only the first
    /// part(s) were picked.
    pub extra_left: Vec<PathBuf>,
    /// The right files, all found; empty when already loaded or when any
    /// is missing (a partial chain would give the wrong timeline).
    pub right: Vec<PathBuf>,
    /// The calibration, when found and not already loaded.
    pub calibration: Option<PathBuf>,
    /// Names of recorded files that were not found.
    pub missing: Vec<String>,
}

impl ReloadPlan {
    /// True when there is nothing to offer.
    pub fn is_empty(&self) -> bool {
        self.extra_left.is_empty() && self.right.is_empty() && self.calibration.is_none()
    }
}

/// Work out what to offer after the left video is picked. `None` when
/// the file was made for other left footage. Files already loaded
/// (`current_right`, `current_cal`) are left out of the plan.
pub fn plan_reload(
    edit_path: &Path,
    file: &EditFile,
    left: &InputPath,
    current_right: Option<&InputPath>,
    current_cal: Option<&Path>,
) -> Option<ReloadPlan> {
    let dir = edit_path.parent().unwrap_or(Path::new(""));
    let picked = file_names(left);
    if picked.len() > file.left.len() || file.left[..picked.len()] != picked[..] {
        return None;
    }
    let mut missing = Vec::new();
    // Resolve a whole side, or nothing if any part is missing.
    let mut resolve_all = |names: &[String], locations: &[String]| -> Vec<PathBuf> {
        let found: Vec<Option<PathBuf>> = names
            .iter()
            .enumerate()
            .map(|(i, name)| resolve(dir, locations.get(i).map(String::as_str), name))
            .collect();
        let before = missing.len();
        missing.extend(
            names
                .iter()
                .zip(&found)
                .filter(|(_, f)| f.is_none())
                .map(|(n, _)| n.clone()),
        );
        if missing.len() == before {
            found.into_iter().flatten().collect()
        } else {
            Vec::new()
        }
    };
    let n = picked.len();
    let extra_left = resolve_all(&file.left[n..], file.left_paths.get(n..).unwrap_or(&[]));
    let mut right = resolve_all(&file.right, &file.right_paths);
    let loaded_right: Option<Vec<PathBuf>> =
        current_right.map(|r| input_paths(r).iter().map(|p| normalize(p)).collect());
    if loaded_right.as_ref() == Some(&right) {
        right.clear();
    }
    let mut calibration = None;
    if let Some(name) = &file.calibration {
        match resolve(dir, file.calibration_path.as_deref(), name) {
            Some(cal) if current_cal.map(normalize).as_ref() != Some(&cal) => {
                calibration = Some(cal);
            }
            Some(_) => {}
            None => missing.push(name.clone()),
        }
    }
    Some(ReloadPlan {
        extra_left,
        right,
        calibration,
        missing,
    })
}

/// Read an edit file. `Ok(None)` when there is none.
pub fn load(path: &Path) -> Result<Option<EditFile>, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("could not read {}: {e}", path.display())),
    };
    // Windows editors and PowerShell often save UTF-8 with a BOM, which
    // serde_json rejects; a hand-edited or app-written file must still load.
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let file: EditFile = serde_json::from_str(text)
        .map_err(|e| format!("{} is not a valid edit file: {e}", path.display()))?;
    if file.version > VERSION {
        return Err(format!(
            "{} was written by a newer version of Reco (format {}, this version reads up to {VERSION})",
            path.display(),
            file.version
        ));
    }
    Ok(Some(file))
}

/// Write an edit file. Writes a temporary file and renames it over the
/// old one, so a crash mid-write never leaves a truncated file.
pub fn save(path: &Path, file: &EditFile) -> Result<(), String> {
    let json =
        serde_json::to_string_pretty(file).map_err(|e| format!("serialize edit file: {e}"))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json).map_err(|e| format!("could not write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("could not write {}: {e}", path.display())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> EditFile {
        EditFile {
            version: VERSION,
            left: vec!["l.mp4".into()],
            right: vec!["r.mp4".into()],
            left_paths: Vec::new(),
            right_paths: vec!["../right/r.mp4".into()],
            calibration: Some("l_calibration.json".into()),
            calibration_path: None,
            field_masks: Vec::new(),
            camera_framing: CameraFraming::default(),
            recording_sync: Vec::new(),
            game_log: None,
            image: None,
            not_ball: vec![NotBallEntry {
                secs: 12.5,
                camera: "right".into(),
                x: 0.25,
                y: 0.75,
            }],
            checked_moments: vec![CheckedMoment {
                start: 30.0,
                end: 34.5,
            }],
            training_flags: vec![
                TrainingFlag {
                    frame: 46846,
                    secs: 794.0,
                    camera: Some("left".into()),
                    x: Some(0.4),
                    y: Some(0.6),
                    kind: Some("false_positive".into()),
                    bbox: Some([0.39, 0.59, 0.41, 0.61]),
                },
                TrainingFlag {
                    frame: 100,
                    secs: 100.0 / 59.0,
                    camera: None,
                    x: None,
                    y: None,
                    kind: None,
                    bbox: None,
                },
            ],
            duration_secs: 100.0,
            start_secs: 5.0,
            end_secs: 95.0,
            cuts: vec![CutEntry {
                start: 40.0,
                end: 55.0,
            }],
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("reco-edit-test-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn path_sits_next_to_the_first_left_file() {
        let single = InputPath::Single(PathBuf::from("games/match_left.mp4"));
        assert_eq!(
            path_for(&single),
            PathBuf::from("games/match_left_edit.json")
        );
        let chained = InputPath::Chained(vec![
            PathBuf::from("d/GX010001.MP4"),
            PathBuf::from("d/GX020001.MP4"),
        ]);
        assert_eq!(path_for(&chained), PathBuf::from("d/GX010001_edit.json"));
        assert_eq!(file_names(&chained), vec!["GX010001.MP4", "GX020001.MP4"]);
    }

    #[test]
    fn save_and_load_round_trip() {
        let dir = temp_dir("roundtrip");
        let path = dir.join("m_edit.json");
        assert_eq!(load(&path).unwrap(), None);
        save(&path, &sample()).unwrap();
        assert_eq!(load(&path).unwrap(), Some(sample()));
        assert!(!path.with_extension("json.tmp").exists());
        // Overwrite in place.
        let mut changed = sample();
        changed.cuts.clear();
        save(&path, &changed).unwrap();
        assert_eq!(load(&path).unwrap(), Some(changed));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn image_settings_round_trip_and_neutral_is_not_saved() {
        use reco_core::render::image_adjust::ImageAdjust;
        assert_eq!(ImageEntry::of(ImageAdjust::NEUTRAL), None);
        let look = ImageAdjust {
            brightness: 0.05,
            contrast: 1.2,
            saturation: 1.3,
        };
        let mut f = sample();
        f.image = ImageEntry::of(look);
        let json = serde_json::to_string(&f).unwrap();
        assert!(json.contains("\"image\""));
        let back: EditFile = serde_json::from_str(&json).unwrap();
        assert_eq!(back.image.unwrap().adjust(), look);
        // Without image settings the key is left out, and the match
        // counts as edited only with them.
        assert!(!serde_json::to_string(&sample()).unwrap().contains("image"));
        let mut whole = sample();
        whole.cuts.clear();
        (whole.start_secs, whole.end_secs) = (0.0, whole.duration_secs);
        assert!(whole.is_untrimmed());
        whole.image = ImageEntry::of(look);
        assert!(!whole.is_untrimmed());
        // Out-of-range values from a hand edit render unchanged.
        let bad = ImageEntry {
            brightness: 2.0,
            contrast: 1.0,
            saturation: 1.0,
        };
        assert!(bad.adjust().is_neutral());
    }

    #[test]
    fn load_rejects_bad_and_newer_files() {
        let dir = temp_dir("bad");
        let path = dir.join("m_edit.json");
        // A UTF-8 BOM (as written by PowerShell / Notepad) is accepted.
        let with_bom = format!("\u{feff}{}", serde_json::to_string(&sample()).unwrap());
        std::fs::write(&path, with_bom).unwrap();
        assert_eq!(load(&path).unwrap(), Some(sample()));
        std::fs::write(&path, "{ not json").unwrap();
        assert!(load(&path).unwrap_err().contains("not a valid edit file"));
        let mut newer = sample();
        newer.version = VERSION + 1;
        std::fs::write(&path, serde_json::to_string(&newer).unwrap()).unwrap();
        assert!(load(&path).unwrap_err().contains("newer version"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn check_matches_names_and_duration() {
        let f = sample();
        let l = vec!["l.mp4".to_string()];
        let r = vec!["r.mp4".to_string()];
        assert!(f.check_matches(&l, &r, 100.4).is_ok());
        assert!(
            f.check_matches(&l, &r, 130.0)
                .unwrap_err()
                .contains("100 s clip")
        );
        assert!(f.check_matches(&r, &l, 100.0).is_err());
    }

    #[test]
    fn relative_locations_are_slash_separated() {
        let dir = Path::new("/m/left");
        assert_eq!(relative_location(dir, Path::new("/m/left/l.mp4")), None);
        assert_eq!(
            relative_location(dir, Path::new("/m/right/r.mp4")).as_deref(),
            Some("../right/r.mp4")
        );
        assert_eq!(
            relative_location(dir, Path::new("/m/left/sub/x.json")).as_deref(),
            Some("sub/x.json")
        );
        assert_eq!(
            relative_locations(dir, &[PathBuf::from("/m/left/a.mp4")]),
            Vec::<String>::new()
        );
        assert_eq!(
            relative_locations(
                dir,
                &[PathBuf::from("/m/left/a.mp4"), PathBuf::from("/m/b/c.mp4")]
            ),
            vec!["a.mp4", "../b/c.mp4"]
        );
        assert_eq!(
            normalize(Path::new("/m/left/../right/./r.mp4")),
            PathBuf::from("/m/right/r.mp4")
        );
    }

    #[test]
    fn reload_plan_finds_the_session_files() {
        let root = temp_dir("reload");
        let left_dir = root.join("left");
        let right_dir = root.join("right");
        std::fs::create_dir_all(&left_dir).unwrap();
        std::fs::create_dir_all(&right_dir).unwrap();
        for p in [
            left_dir.join("l.mp4"),
            left_dir.join("l2.mp4"),
            right_dir.join("r.mp4"),
            left_dir.join("l_calibration.json"),
        ] {
            std::fs::write(p, b"").unwrap();
        }
        let edit_path = left_dir.join("l_edit.json");
        let mut f = sample();
        f.left = vec!["l.mp4".into(), "l2.mp4".into()];
        let left = InputPath::Single(left_dir.join("l.mp4"));

        // Fresh pick: rest of the left chain, the right video in its own
        // folder, and the calibration next to the edit file.
        let plan = plan_reload(&edit_path, &f, &left, None, None).unwrap();
        assert_eq!(plan.extra_left, vec![normalize(&left_dir.join("l2.mp4"))]);
        assert_eq!(plan.right, vec![normalize(&right_dir.join("r.mp4"))]);
        assert_eq!(
            plan.calibration,
            Some(normalize(&left_dir.join("l_calibration.json")))
        );
        assert!(plan.missing.is_empty());

        // Already loaded: nothing to offer.
        let right = InputPath::Single(right_dir.join("r.mp4"));
        let cal = left_dir.join("l_calibration.json");
        let both = InputPath::Chained(vec![left_dir.join("l.mp4"), left_dir.join("l2.mp4")]);
        let plan = plan_reload(&edit_path, &f, &both, Some(&right), Some(&cal)).unwrap();
        assert!(plan.is_empty(), "{plan:?}");

        // Footage flattened into one folder: found by name instead.
        std::fs::rename(right_dir.join("r.mp4"), left_dir.join("r.mp4")).unwrap();
        let plan = plan_reload(&edit_path, &f, &both, None, None).unwrap();
        assert_eq!(plan.right, vec![normalize(&left_dir.join("r.mp4"))]);

        // Missing right file: reported, not half-loaded.
        std::fs::remove_file(left_dir.join("r.mp4")).unwrap();
        let plan = plan_reload(&edit_path, &f, &both, None, None).unwrap();
        assert!(plan.right.is_empty());
        assert_eq!(plan.missing, vec!["r.mp4"]);

        // A file made for other left footage offers nothing.
        let other = InputPath::Single(left_dir.join("x.mp4"));
        assert_eq!(plan_reload(&edit_path, &f, &other, None, None), None);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn untrimmed_state_is_detected() {
        let mut f = sample();
        assert!(!f.is_untrimmed());
        f.cuts.clear();
        f.start_secs = 0.0;
        f.end_secs = 100.0;
        assert!(f.is_untrimmed());
    }

    #[test]
    fn edits_saved_with_the_old_clip_length_still_fit() {
        // Saved when a 2726 s clip was estimated at 2718.3 s.
        let mut saved = sample();
        (saved.duration_secs, saved.end_secs) = (2718.3, 2718.3);
        assert_eq!(saved.fit(&saved.left, &saved.right, 2726.0), Fit::Exact);
        // An untouched end follows the clip; a set one stays.
        assert_eq!(saved.trim_end(2726.0), 2726.0);
        saved.end_secs = 2706.9;
        assert_eq!(saved.trim_end(2726.0), 2706.9);
        // A really different clip doesn't fit, nor move the end.
        assert_ne!(saved.fit(&saved.left, &saved.right, 2800.0), Fit::Exact);
        assert_eq!(saved.trim_end(1000.0), 1000.0);
    }

    #[test]
    fn fit_applies_files_added_or_dropped_at_the_end() {
        let mut saved = sample();
        saved.left = vec!["a.mp4".into(), "b.mp4".into()];
        saved.right = vec!["x.mp4".into(), "y.mp4".into()];
        saved.duration_secs = 2000.0;
        let v = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!(
            saved.fit(&v(&["a.mp4", "b.mp4"]), &v(&["x.mp4", "y.mp4"]), 2000.0),
            Fit::Exact
        );
        assert!(matches!(
            saved.fit(
                &v(&["a.mp4", "b.mp4", "c.mp4"]),
                &v(&["x.mp4", "y.mp4", "z.mp4"]),
                3000.0
            ),
            Fit::SameStart(_)
        ));
        assert!(matches!(
            saved.fit(&v(&["a.mp4"]), &v(&["x.mp4"]), 1000.0),
            Fit::SameStart(_)
        ));
        // Other first files, a reordered list, or one camera longer and
        // the other shorter: not safe.
        assert!(matches!(
            saved.fit(&v(&["c.mp4", "d.mp4"]), &v(&["x.mp4", "y.mp4"]), 2000.0),
            Fit::Mismatch(_)
        ));
        assert!(matches!(
            saved.fit(&v(&["b.mp4", "a.mp4"]), &v(&["y.mp4", "x.mp4"]), 2000.0),
            Fit::Mismatch(_)
        ));
        assert!(matches!(
            saved.fit(&v(&["a.mp4", "b.mp4", "c.mp4"]), &v(&["x.mp4"]), 2000.0),
            Fit::Mismatch(_)
        ));
    }

    #[test]
    fn backups_are_dated_and_never_overwrite_each_other() {
        assert_eq!(utc_stamp(0), "1970-01-01_0000");
        assert_eq!(utc_stamp(1_796_175_000), "2026-12-02_0130");
        let dir = std::env::temp_dir().join(format!("reco_edit_backup_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m_edit.json");
        std::fs::write(&path, "{}").unwrap();
        let a = backup(&path).unwrap();
        let b = backup(&path).unwrap();
        assert_ne!(a, b);
        assert!(a.exists() && b.exists() && path.exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
