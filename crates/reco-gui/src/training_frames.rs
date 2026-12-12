//! Export frames flagged in the camera review as training images, in
//! the `reco-flag/1` format (`docs/reco-flag-format.md`).
//!
//! Each flag ([`TrainingFlag`]) is a match frame where the AI missed the
//! ball (optionally with where it is) or a detection that wasn't the
//! ball. The export saves the raw camera frame (the camera the point is
//! in, or both without a point) as a JPG named like the training sets
//! (`D1206L-REC-0030-A_t0792.13.jpg`: date, camera, recording, picture
//! time in that recording) and, beside it, a JSON with the flag, what the
//! live detector stack saved near that moment, the settings it ran with,
//! the field mask, the tracker's state and the model files. `flags.json`
//! indexes the folder. Images already there are skipped, so exporting
//! again only adds new flags.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use crate::edit_file::TrainingFlag;
use reco_io::stitch_job::InputPath;

/// The JSON's schema name.
pub const SCHEMA: &str = "reco-flag/1";

/// JPG quality of saved frames.
const JPEG_QUALITY: u8 = 95;

/// The index's file name.
const INDEX: &str = "flags.json";

/// A detection as the review holds it: normalized in its camera's image.
#[derive(Debug, Clone, PartialEq)]
pub struct SeenDetection {
    /// `ball` or `person`.
    pub class: &'static str,
    /// Detector confidence.
    pub conf: f32,
    /// Box centre and size, normalized.
    pub center: (f32, f32),
    /// See `center`.
    pub size: (f32, f32),
    /// Balls: detected outside the field mask.
    pub outside_field: Option<bool>,
    /// Balls: what the camera planner made of it.
    pub fate: Option<&'static str>,
}

/// What the review knew about a flagged moment in one camera.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CameraContext {
    /// The saved detections (see [`FrameContext::detections_frame`]).
    pub detections: Vec<SeenDetection>,
    /// Index in `detections` of the ball the camera followed.
    pub followed: Option<usize>,
    /// The field mask in effect, normalized.
    pub field_roi: Option<Vec<[f64; 2]>>,
}

/// What the review knew about a flagged moment.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FrameContext {
    /// The saved detection step used (the nearest to the flag), or `None`
    /// when there is none near it.
    pub detections_frame: Option<u64>,
    /// The camera planner followed a ball at that step (any camera).
    pub tracking: bool,
    /// Per camera: left, right.
    pub cameras: [CameraContext; 2],
}

/// A model file of the export settings.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelFile {
    /// `ball`, `crop` or `player`.
    pub role: String,
    /// The file.
    pub path: PathBuf,
}

/// What to export.
pub struct ExportRequest {
    /// Left camera input.
    pub left: InputPath,
    /// Right camera input.
    pub right: InputPath,
    /// The match's camera sync.
    pub sync: reco_core::sync::SyncPlan,
    /// The flags, each with what the review knew about it.
    pub flags: Vec<(TrainingFlag, FrameContext)>,
    /// The detection cache the review read, for its settings.
    pub cache: Option<PathBuf>,
    /// The model files in the export settings.
    pub models: Vec<ModelFile>,
    /// The folder to write to.
    pub folder: PathBuf,
}

/// How an export went.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ExportSummary {
    /// Images written.
    pub written: usize,
    /// Images already in the folder.
    pub skipped: usize,
    /// Images that couldn't be made, with why.
    pub failed: Vec<String>,
    /// Stopped early.
    pub cancelled: bool,
}

/// `<key>.json`: one exported image (see `docs/reco-flag-format.md`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlagRecord {
    /// [`SCHEMA`].
    pub schema: String,
    /// When written, ISO 8601 UTC.
    pub created_at: String,
    /// The reco version that wrote it.
    pub reco_version: String,
    /// The flag.
    pub flag: FlagOut,
    /// Where the image is from.
    pub source: SourceOut,
    /// The image's file name.
    pub image: String,
    /// The saved detection step the detections are from.
    pub detections_frame: Option<u64>,
    /// What the live detector stack saved near this moment.
    pub detections: Vec<DetectionOut>,
    /// The settings the saved detections were made with.
    pub detector: Option<DetectorOut>,
    /// The field mask in effect.
    pub field_roi: Option<FieldRoiOut>,
    /// The camera planner's state.
    pub tracker: Option<TrackerOut>,
    /// The model files, by role.
    pub models: BTreeMap<String, ModelOut>,
}

/// The flag itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlagOut {
    /// `missed_ball`, `false_positive` or `other`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Where the user pointed, pixels.
    pub point: Option<[f32; 2]>,
    /// The flagged detection's box, pixels.
    #[serde(rename = "box")]
    pub bbox: Option<[f32; 4]>,
    /// Free text.
    pub note: String,
}

/// Where the image is from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceOut {
    /// The recording file.
    pub video: PathBuf,
    /// `left` or `right`.
    pub camera: String,
    /// The frame reco asked for in `video` (approximate).
    pub frame: u64,
    /// Always true: see `secs`.
    pub frame_is_approximate: bool,
    /// The picture's own time in `video`, seconds (authoritative).
    pub secs: f64,
    /// The file's nominal frame rate.
    pub fps: f64,
    /// Image width.
    pub width: u32,
    /// Image height.
    pub height: u32,
    /// The review timeline's frame.
    pub match_frame: u64,
}

/// A saved detection, in image pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectionOut {
    /// Always `cache` in v1.
    pub source: String,
    /// `ball` or `person`.
    pub class: String,
    /// Detector confidence.
    pub conf: f32,
    /// `[x1, y1, x2, y2]`.
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    /// Balls: outside the field mask.
    pub outside_field: Option<bool>,
    /// Balls: what the camera planner made of it.
    pub fate: Option<String>,
}

/// The detector settings of the saved detections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectorOut {
    /// Ball confidence threshold.
    pub ball_conf: f32,
    /// Player confidence threshold.
    pub player_conf: f32,
    /// Ball model interval, frames.
    pub interval: u64,
    /// A field mask was in effect.
    pub roi_enabled: bool,
    /// The static-spot filter was on.
    pub static_filter_enabled: bool,
}

/// The field mask, image pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldRoiOut {
    /// Polygon vertices.
    pub polygon: Vec<[f32; 2]>,
}

/// The camera planner's state at the detection step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackerOut {
    /// `tracking` or `lost`.
    pub state: String,
    /// Index in `detections` of the followed ball, when in this camera.
    pub followed: Option<usize>,
    /// Always `None` in v1.
    pub predicted: Option<[f32; 2]>,
}

/// A model file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelOut {
    /// File name.
    pub file: String,
    /// Bytes.
    pub size: u64,
    /// Modification time, Unix seconds.
    pub mtime: u64,
    /// SHA-256, hex.
    pub sha256: String,
}

/// One `flags.json` entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexEntry {
    /// The file key.
    pub key: String,
    /// The image file.
    pub image: String,
    /// The JSON file.
    pub json: String,
    /// The flag type.
    #[serde(rename = "type")]
    pub kind: String,
    /// `left` or `right`.
    pub camera: String,
    /// The recording file.
    pub video: PathBuf,
    /// The picture's time in it.
    pub secs: f64,
    /// The review timeline's frame.
    pub match_frame: u64,
}

/// One image to write. Until decoded, `video` is the input's first file
/// and `frame` the position in the whole input (all its files).
#[derive(Debug, Clone, PartialEq)]
struct Job {
    camera: &'static str,
    video: PathBuf,
    frame: u64,
    flag: TrainingFlag,
    context: FrameContext,
}

/// Shared parts of every record in an export.
struct Common {
    detector: Option<DetectorOut>,
    models: BTreeMap<String, ModelOut>,
}

/// Export `req`, calling `progress(done, total)` after each image and
/// stopping early when `cancel` is set.
pub fn export(
    req: &ExportRequest,
    cancel: &AtomicBool,
    progress: impl Fn(usize, usize),
) -> Result<ExportSummary, String> {
    std::fs::create_dir_all(&req.folder)
        .map_err(|e| format!("can't create {}: {e}", req.folder.display()))?;
    let files = [segments(&req.left)?, segments(&req.right)?];
    let jobs: Vec<Job> = req
        .flags
        .iter()
        .flat_map(|(flag, ctx)| jobs_for(flag, ctx, &req.sync, &req.left, &req.right))
        .collect();
    // Each camera's whole input, opened as the playback opens it, so a
    // frame is found exactly as the review found it.
    let mut decoders: [Option<reco_io::ffmpeg::decoder::VideoDecoder>; 2] = [None, None];
    let common = Common {
        detector: req.cache.as_deref().and_then(detector_settings),
        models: req
            .models
            .iter()
            .filter_map(|m| match model_out(&m.path) {
                Ok(out) => Some((m.role.clone(), out)),
                Err(e) => {
                    log::warn!("Training frames: model {}: {e}", m.path.display());
                    None
                }
            })
            .collect(),
    };

    let mut summary = ExportSummary::default();
    for (i, job) in jobs.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            summary.cancelled = true;
            break;
        }
        let side = usize::from(job.camera == "right");
        if decoders[side].is_none() {
            let input = if side == 0 { &req.left } else { &req.right };
            decoders[side] = Some(
                reco_io::ffmpeg::decoder::VideoDecoder::open_input(input)
                    .map_err(|e| format!("can't open the {} camera: {e}", job.camera))?,
            );
        }
        let dec = decoders[side].as_mut().expect("opened above");
        match write_job(job, dec, &files[side], &common, &req.folder) {
            Ok(true) => summary.written += 1,
            Ok(false) => summary.skipped += 1,
            Err(e) => {
                log::warn!("Training frames: {e}");
                summary.failed.push(e);
            }
        }
        progress(i + 1, jobs.len());
    }
    write_index(&req.folder)?;
    Ok(summary)
}

/// A recording of an input: its file, frame count and duration (the
/// container's, as the playback chains them).
#[derive(Debug, Clone, PartialEq)]
struct Segment {
    path: PathBuf,
    frames: u64,
    secs: f64,
}

/// Each recording of `input`.
fn segments(input: &InputPath) -> Result<Vec<Segment>, String> {
    let paths = match input {
        InputPath::Single(p) => vec![p.clone()],
        InputPath::Chained(ps) => ps.clone(),
    };
    paths
        .into_iter()
        .map(|p| {
            let dec = reco_io::ffmpeg::decoder::VideoDecoder::open(&p)
                .map_err(|e| format!("can't open {}: {e}", p.display()))?;
            let frames = dec
                .frame_count()
                .ok_or_else(|| format!("{} has no frame count", p.display()))?;
            let secs = dec
                .duration_secs()
                .ok_or_else(|| format!("{} has no duration", p.display()))?;
            Ok(Segment {
                path: p,
                frames,
                secs,
            })
        })
        .collect()
}

/// The recording holding time `secs` of a chained input (each file
/// starting where the one before ends), the time within it, and roughly
/// its frame there (at the file's average rate).
fn locate(files: &[Segment], secs: f64) -> Option<(&Path, f64, u64)> {
    let mut start = 0.0;
    for (i, s) in files.iter().enumerate() {
        let last = i + 1 == files.len();
        if secs < start + s.secs || last {
            let local = (secs - start).max(0.0);
            let rate = s.frames as f64 / s.secs.max(1e-9);
            return Some((&s.path, local, (local * rate).round() as u64));
        }
        start += s.secs;
    }
    None
}

/// The images for `flag`: the camera its point is in, else both.
fn jobs_for(
    flag: &TrainingFlag,
    context: &FrameContext,
    sync: &reco_core::sync::SyncPlan,
    left: &InputPath,
    right: &InputPath,
) -> Vec<Job> {
    let (lp, rp) = sync.cursor_at(flag.frame).positions();
    let cameras: Vec<&'static str> = match flag.camera.as_deref() {
        Some("left") => vec!["left"],
        Some("right") => vec!["right"],
        _ => vec!["left", "right"],
    };
    cameras
        .into_iter()
        .map(|camera| {
            let (input, position) = if camera == "left" {
                (left, lp)
            } else {
                (right, rp)
            };
            Job {
                camera,
                video: input.first_path().to_path_buf(),
                frame: position,
                flag: flag.clone(),
                context: context.clone(),
            }
        })
        .collect()
}

/// `MMDD` from the first folder above `video` named like a date
/// (`2026.12.06`, `2026-12-6`), or `None`.
fn date_tag(video: &Path) -> Option<String> {
    video.ancestors().skip(1).find_map(|dir| {
        let name = dir.file_name()?.to_str()?;
        let parts: Vec<&str> = name.split(['.', '-', '_']).collect();
        let [year, month, day] = parts.as_slice() else {
            return None;
        };
        let (_, month, day): (u32, u32, u32) =
            (year.parse().ok()?, month.parse().ok()?, day.parse().ok()?);
        ((1..=12).contains(&month) && (1..=31).contains(&day))
            .then(|| format!("{month:02}{day:02}"))
    })
}

/// The image's base name: `D<MMDD><L|R>-<recording>_t<secs>`, as in the
/// training sets.
fn image_name(video: &Path, camera: &str, secs: f64) -> String {
    let side = if camera == "left" { "L" } else { "R" };
    let stem = video
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let date = date_tag(video).unwrap_or_default();
    format!("D{date}{side}-{stem}_t{secs:07.2}")
}

/// The detector settings in the cache file's header, or `None`.
fn detector_settings(cache: &Path) -> Option<DetectorOut> {
    use std::io::BufRead;
    let file = std::fs::File::open(cache).ok()?;
    let first = std::io::BufReader::new(file).lines().next()?.ok()?;
    let header: reco_autocam::detections_cache::CacheHeader = serde_json::from_str(&first).ok()?;
    let s = header.settings;
    let masks = s.field_masks.trim();
    Some(DetectorOut {
        ball_conf: s.ball_confidence,
        player_conf: s.player_confidence,
        interval: s.detection_interval,
        roi_enabled: !(masks.is_empty() || masks == "[]" || masks == "null"),
        static_filter_enabled: s.static_spot_secs > 0.0,
    })
}

/// A model file's name, size, modification time and SHA-256.
fn model_out(path: &Path) -> std::io::Result<ModelOut> {
    let meta = std::fs::metadata(path)?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    let mut file = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf)?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    let sha256 = ctx
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok(ModelOut {
        file: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        size: meta.len(),
        mtime,
        sha256,
    })
}

/// `job`'s record, for a `width` x `height` picture at `secs`.
fn record(
    job: &Job,
    common: &Common,
    image: String,
    secs: f64,
    fps: f64,
    (width, height): (u32, u32),
) -> FlagRecord {
    let (w, h) = (width as f32, height as f32);
    let cam = &job.context.cameras[usize::from(job.camera == "right")];
    let pointed = job.flag.camera.as_deref() == Some(job.camera);
    let point = job
        .flag
        .x
        .zip(job.flag.y)
        .filter(|_| pointed)
        .map(|(x, y)| [x * w, y * h]);
    let bbox = job
        .flag
        .bbox
        .filter(|_| pointed)
        .map(|[x1, y1, x2, y2]| [x1 * w, y1 * h, x2 * w, y2 * h]);
    let detections = cam
        .detections
        .iter()
        .map(|d| {
            let (cx, cy) = (d.center.0 * w, d.center.1 * h);
            let (hw, hh) = (d.size.0 * w / 2.0, d.size.1 * h / 2.0);
            DetectionOut {
                source: "cache".into(),
                class: d.class.into(),
                conf: d.conf,
                bbox: [cx - hw, cy - hh, cx + hw, cy + hh],
                outside_field: d.outside_field,
                fate: d.fate.map(Into::into),
            }
        })
        .collect();
    FlagRecord {
        schema: SCHEMA.into(),
        created_at: crate::telemetry_client::now_iso(),
        reco_version: env!("CARGO_PKG_VERSION").into(),
        flag: FlagOut {
            kind: job.flag.kind().into(),
            point,
            bbox,
            note: String::new(),
        },
        source: SourceOut {
            video: std::path::absolute(&job.video).unwrap_or_else(|_| job.video.clone()),
            camera: job.camera.into(),
            frame: job.frame,
            frame_is_approximate: true,
            secs,
            fps,
            width,
            height,
            match_frame: job.flag.frame,
        },
        image,
        detections_frame: job.context.detections_frame,
        detections,
        detector: common.detector.clone(),
        field_roi: cam.field_roi.as_ref().map(|poly| FieldRoiOut {
            polygon: poly
                .iter()
                .map(|[x, y]| [*x as f32 * w, *y as f32 * h])
                .collect(),
        }),
        tracker: job.context.detections_frame.map(|_| TrackerOut {
            state: if job.context.tracking {
                "tracking"
            } else {
                "lost"
            }
            .into(),
            followed: cam.followed,
            predicted: None,
        }),
        models: common.models.clone(),
    }
}

/// Write `job`'s image and JSON: `false` when the image is already there.
/// The frame is found as the playback finds it after a seek (by time), so
/// it is the picture the review showed.
fn write_job(
    job: &Job,
    dec: &mut reco_io::ffmpeg::decoder::VideoDecoder,
    files: &[Segment],
    common: &Common,
    folder: &Path,
) -> Result<bool, String> {
    let full_range = dec.is_full_range();
    let fps = dec.fps();
    let frame = decode_frame(dec, job.frame)
        .map_err(|e| format!("{} camera frame {}: {e}", job.camera, job.frame))?;
    // The picture's time in the whole input says which recording it is
    // from and when in it: frame times can drift from frame number / rate,
    // and the name should say which picture it is.
    let (video, secs, local_frame) = locate(files, frame.timestamp_us as f64 / 1e6)
        .ok_or_else(|| format!("{} camera: no recordings", job.camera))?;
    let job = &Job {
        video: video.to_path_buf(),
        frame: local_frame,
        ..job.clone()
    };
    let key = image_name(&job.video, job.camera, secs);
    let image_file = format!("{key}.jpg");
    let image_path = folder.join(&image_file);
    if image_path.exists() {
        return Ok(false);
    }
    let rgb = to_rgb(&frame, full_range);
    save_jpeg(&rgb, &image_path)?;
    let rec = record(
        job,
        common,
        image_file.clone(),
        secs,
        fps,
        (frame.width, frame.height),
    );
    let json_path = folder.join(format!("{key}.json"));
    let text = serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())?;
    std::fs::write(&json_path, text)
        .map_err(|e| format!("can't write {}: {e}", json_path.display()))?;
    log::info!("Training frames: wrote {image_file}");
    Ok(true)
}

/// Rebuild `flags.json` from the folder's `reco-flag` JSON files.
fn write_index(folder: &Path) -> Result<(), String> {
    let mut entries: Vec<IndexEntry> = std::fs::read_dir(folder)
        .map_err(|e| format!("can't read {}: {e}", folder.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json") && !p.ends_with(INDEX))
        .filter_map(|p| {
            let rec: FlagRecord = serde_json::from_str(&std::fs::read_to_string(&p).ok()?).ok()?;
            let key = p.file_stem()?.to_string_lossy().into_owned();
            let json = p.file_name()?.to_string_lossy().into_owned();
            (rec.schema == SCHEMA).then_some(IndexEntry {
                key,
                json,
                image: rec.image,
                kind: rec.flag.kind,
                camera: rec.source.camera,
                video: rec.source.video,
                secs: rec.source.secs,
                match_frame: rec.source.match_frame,
            })
        })
        .collect();
    entries.sort_by(|a, b| a.key.cmp(&b.key));
    let path = folder.join(INDEX);
    let text = serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| format!("can't write {}: {e}", path.display()))
}

/// Decode frame `index`: seek to its time, then step to the first frame
/// within half a frame of it (as the playback source does).
fn decode_frame(
    dec: &mut reco_io::ffmpeg::decoder::VideoDecoder,
    index: u64,
) -> Result<reco_core::source::YuvFrame, String> {
    let secs = dec.frame_secs(index);
    dec.seek_to_secs(secs).map_err(|e| e.to_string())?;
    let target_us = ((secs - 0.5 / dec.fps().max(1.0)) * 1e6) as i64;
    loop {
        match dec.next_frame().map_err(|e| e.to_string())? {
            Some(f) if f.timestamp_us < target_us => {}
            Some(f) => return Ok(f),
            None => return Err("past the end of the video".into()),
        }
    }
}

/// YUV 4:2:0 to RGB (BT.709, limited or full range).
fn to_rgb(frame: &reco_core::source::YuvFrame, full_range: bool) -> image::RgbImage {
    let w = frame.width as usize;
    let cw = w.div_ceil(2);
    image::RgbImage::from_fn(frame.width, frame.height, |x, y| {
        let (x, y) = (x as usize, y as usize);
        let c = (y / 2) * cw + x / 2;
        let luma = f32::from(frame.y[y * w + x]);
        let (cb, cr) = (
            f32::from(frame.u.get(c).copied().unwrap_or(128)) - 128.0,
            f32::from(frame.v.get(c).copied().unwrap_or(128)) - 128.0,
        );
        let (yy, k) = if full_range {
            (luma, 1.0)
        } else {
            ((luma - 16.0) * 255.0 / 219.0, 255.0 / 224.0)
        };
        let px = |v: f32| v.round().clamp(0.0, 255.0) as u8;
        image::Rgb([
            px(yy + 1.5748 * k * cr),
            px(yy - 0.1873 * k * cb - 0.4681 * k * cr),
            px(yy + 1.8556 * k * cb),
        ])
    })
}

/// Save `img` as a JPG.
fn save_jpeg(img: &image::RgbImage, path: &Path) -> Result<(), String> {
    let file =
        std::fs::File::create(path).map_err(|e| format!("can't write {}: {e}", path.display()))?;
    let mut out = std::io::BufWriter::new(file);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY)
        .encode_image(img)
        .map_err(|e| format!("can't write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_the_training_sets() {
        let video = Path::new("D:/games/2026.12.06/L/REC-0030-A.mp4");
        assert_eq!(date_tag(video).as_deref(), Some("1206"));
        assert_eq!(
            image_name(video, "left", 792.1514),
            "D1206L-REC-0030-A_t0792.15"
        );
        assert_eq!(
            image_name(Path::new("D:/x/2026-1-5/REC-1.mp4"), "right", 3.0),
            "D0105R-REC-1_t0003.00"
        );
        // No dated folder: no date.
        assert_eq!(
            image_name(Path::new("C:/videos/REC-1.mp4"), "left", 3.0),
            "DL-REC-1_t0003.00"
        );
    }

    #[test]
    fn chained_times_find_their_recording() {
        let seg = |p: &str, frames, secs| Segment {
            path: PathBuf::from(p),
            frames,
            secs,
        };
        // a: 100 frames in 2 s (50/s), b: 60 frames in 1 s.
        let files = vec![seg("a.mp4", 100, 2.0), seg("b.mp4", 60, 1.0)];
        assert_eq!(locate(&files, 0.0), Some((Path::new("a.mp4"), 0.0, 0)));
        assert_eq!(locate(&files, 1.0), Some((Path::new("a.mp4"), 1.0, 50)));
        assert_eq!(locate(&files, 2.5), Some((Path::new("b.mp4"), 0.5, 30)));
        // Past the end stays in the last file.
        assert_eq!(locate(&files, 3.5), Some((Path::new("b.mp4"), 1.5, 90)));
        assert_eq!(locate(&[], 1.0), None);
    }

    #[test]
    fn a_flag_without_the_ball_saves_both_cameras() {
        let left = InputPath::Single(PathBuf::from("l.mp4"));
        let right = InputPath::Single(PathBuf::from("r.mp4"));
        // The right camera started 3 frames late: skip 3 of the left's.
        let sync = reco_core::sync::SyncPlan::constant(-3);
        let flag = TrainingFlag {
            frame: 10,
            secs: 10.0 / 59.0,
            camera: None,
            x: None,
            y: None,
            kind: None,
            bbox: None,
        };
        let ctx = FrameContext::default();
        let jobs = jobs_for(&flag, &ctx, &sync, &left, &right);
        assert_eq!(jobs.len(), 2);
        let (lp, rp) = sync.cursor_at(10).positions();
        assert_eq!((jobs[0].frame, jobs[1].frame), (lp, rp));
        let pointed = TrainingFlag {
            camera: Some("right".into()),
            x: Some(0.25),
            y: Some(0.5),
            ..flag
        };
        let jobs = jobs_for(&pointed, &ctx, &sync, &left, &right);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].camera, "right");
    }

    #[test]
    fn records_are_in_image_pixels() {
        let ball = SeenDetection {
            class: "ball",
            conf: 0.4,
            center: (0.5, 0.5),
            size: (0.01, 0.02),
            outside_field: Some(false),
            fate: Some("not_chosen"),
        };
        let job = Job {
            camera: "left",
            video: PathBuf::from("D:/x/2026.12.06/L/REC-1.mp4"),
            frame: 100,
            flag: TrainingFlag {
                frame: 99,
                secs: 99.0 / 59.0,
                camera: Some("left".into()),
                x: Some(0.5),
                y: Some(0.5),
                kind: Some("false_positive".into()),
                bbox: Some([0.495, 0.49, 0.505, 0.51]),
            },
            context: FrameContext {
                detections_frame: Some(98),
                tracking: true,
                cameras: [
                    CameraContext {
                        detections: vec![ball],
                        followed: None,
                        field_roi: Some(vec![[0.0, 0.5], [1.0, 0.5], [1.0, 1.0]]),
                    },
                    CameraContext::default(),
                ],
            },
        };
        let common = Common {
            detector: None,
            models: BTreeMap::new(),
        };
        let rec = record(&job, &common, "a.jpg".into(), 1.7, 59.0, (2000, 1000));
        assert_eq!(rec.schema, SCHEMA);
        assert_eq!(rec.flag.kind, "false_positive");
        assert_eq!(rec.flag.point, Some([1000.0, 500.0]));
        assert_eq!(rec.flag.bbox, Some([990.0, 490.0, 1010.0, 510.0]));
        assert_eq!(rec.detections[0].bbox, [990.0, 490.0, 1010.0, 510.0]);
        assert_eq!(
            rec.field_roi.unwrap().polygon,
            vec![[0.0, 500.0], [2000.0, 500.0], [2000.0, 1000.0]]
        );
        let tracker = rec.tracker.unwrap();
        assert_eq!(
            (tracker.state.as_str(), tracker.followed),
            ("tracking", None)
        );
        assert_eq!((rec.source.frame, rec.source.match_frame), (100, 99));
        // The JSON uses the spec's field names.
        let text = serde_json::to_string(&rec.flag).unwrap();
        assert!(text.contains("\"type\":\"false_positive\"") && text.contains("\"box\""));
    }

    #[test]
    fn grey_stays_grey() {
        let frame = reco_core::source::YuvFrame {
            y: vec![126; 4],
            u: vec![128],
            v: vec![128],
            width: 2,
            height: 2,
            timestamp_us: 0,
        };
        let rgb = to_rgb(&frame, false);
        assert_eq!(rgb.get_pixel(1, 1).0, [128, 128, 128]);
    }
}
