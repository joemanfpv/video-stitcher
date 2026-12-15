//! Camera sync for each recording of a match (needs the `io` feature).
//!
//! A match's videos are pairs of files: each camera splits a long
//! recording into several files, and a restart (half-time, a battery
//! swap) begins a new recording. Within a recording each camera's files
//! continue each other exactly, so the cameras' offset holds; a restart
//! starts the two cameras at slightly different moments.
//!
//! [`group_recordings`] finds the recordings from the files' modification
//! times (a file that continues the previous one was last written its
//! own duration after it). [`measure_recordings`] measures each
//! recording's offset from sound (fast: audio only), and from rig sway
//! only when the sound is unclear (decodes video; see
//! [`crate::stream_sync`]), and turns it into a sync offset on the
//! joined inputs (see [`reco_core::sync`]).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use reco_io::ffmpeg::decoder::VideoDecoder;
use reco_io::ffmpeg::frame_clock::FrameClock;

use crate::stream_sync::{BandMotion, LagEstimate, audio_lag, motion_lag};

/// Seconds of slack when checking that a file continues the previous one.
const CONTINUITY_SLACK_SECS: f64 = 3.0;
/// Where to measure in a recording's first files (fractions of their
/// length).
const MEASURE_AT: [f64; 3] = [0.2, 0.5, 0.8];
/// Audio sample rate for correlation.
const AUDIO_RATE: u32 = 16_000;
/// Audio window (left), seconds; the right window adds the search range
/// on both sides.
const AUDIO_SECS: f64 = 40.0;
/// How far apart restarted cameras may be, seconds (audio search).
const AUDIO_SEARCH_SECS: f64 = 15.0;
/// Video window for the sway, seconds.
const SWAY_SECS: f64 = 30.0;
/// Sway search around the audio's answer (frames), or without one.
const SWAY_SEARCH_NEAR: i64 = 8;
const SWAY_SEARCH_WIDE: i64 = 60;
/// Scores a measurement needs to be trusted.
const MIN_SWAY_SCORE: f64 = 0.3;
const MIN_AUDIO_SCORE: f64 = 0.05;
const MIN_DISTINCT: f64 = 1.15;

/// One recording: a run of file pairs that continue each other.
#[derive(Debug, Clone, PartialEq)]
pub struct Recording {
    /// File pairs of this recording (indices into the input lists).
    pub files: std::ops::Range<usize>,
    /// First frame of the recording on the joined left / right input.
    pub left_frame: u64,
    pub right_frame: u64,
}

/// A recording's measured sync.
#[derive(Debug, Clone)]
pub struct RecordingSync {
    /// The recording.
    pub recording: Recording,
    /// Lag from sound, frames (right frame minus left frame within the
    /// recording's first files).
    pub audio: Option<LagEstimate>,
    /// Lag from rig sway, frames.
    pub sway: Option<LagEstimate>,
    /// The lag chosen from the two, frames.
    pub lag: Option<f64>,
    /// Sync offset on the joined inputs from this recording on (see
    /// [`reco_core::sync`]); `None` when nothing could be measured.
    pub offset: Option<i64>,
    /// What happened, for the user.
    pub note: String,
}

/// Frame count, real length (seconds) and modification time (seconds) of
/// a video file.
pub(crate) fn file_facts(path: &Path) -> Result<(u64, f64, Option<f64>), String> {
    let dec = VideoDecoder::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let frames = dec
        .frame_count()
        .ok_or_else(|| format!("{}: unknown frame count", path.display()))?;
    // Not frames over the declared rate, which can be seconds off.
    let secs = FrameClock::open(&path.into()).map_or_else(
        |_| frames as f64 / dec.fps().max(1.0),
        |c| c.duration_secs(),
    );
    let mtime = std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64());
    Ok((frames, secs, mtime))
}

/// Split the file pairs into recordings. A pair continues the previous
/// recording when, on both cameras, its file was last written its own
/// duration after the previous file (within a few seconds). Unequal file
/// counts pair up as far as both go.
pub fn group_recordings(left: &[PathBuf], right: &[PathBuf]) -> Result<Vec<Recording>, String> {
    let n = left.len().min(right.len());
    if n == 0 {
        return Err("no videos".into());
    }
    let facts = |files: &[PathBuf]| -> Result<Vec<_>, String> {
        files[..n].iter().map(|p| file_facts(p)).collect()
    };
    let (lf, rf) = (facts(left)?, facts(right)?);
    let continues = |f: &[(u64, f64, Option<f64>)], i: usize| match (f[i - 1].2, f[i].2) {
        (Some(prev), Some(cur)) => (cur - f[i].1 - prev).abs() <= CONTINUITY_SLACK_SECS,
        _ => false,
    };
    let mut out: Vec<Recording> = Vec::new();
    let (mut lpos, mut rpos) = (0u64, 0u64);
    for i in 0..n {
        if i > 0 && continues(&lf, i) && continues(&rf, i) {
            if let Some(last) = out.last_mut() {
                last.files.end = i + 1;
            }
        } else {
            out.push(Recording {
                files: i..i + 1,
                left_frame: lpos,
                right_frame: rpos,
            });
        }
        lpos += lf[i].0;
        rpos += rf[i].0;
    }
    Ok(out)
}

/// The band of distant background to watch for sway in each camera,
/// normalized `[x0, y0, x1, y1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyncBands {
    /// Left camera band.
    pub left: [f32; 4],
    /// Right camera band.
    pub right: [f32; 4],
}

impl SyncBands {
    /// A strip above the highest point of each camera's field mask (the
    /// trees, buildings and skyline beyond the far touchline), or of the
    /// upper picture without a mask.
    pub fn from_field_roi(roi: Option<&reco_core::calibration::FieldRoi>) -> Self {
        let band = |poly: Option<&Vec<[f64; 2]>>| {
            let top = poly
                .filter(|p| p.len() >= 3)
                .map(|p| p.iter().map(|q| q[1]).fold(1.0f64, f64::min))
                .unwrap_or(0.35) as f32;
            let y1 = (top - 0.02).max(0.06);
            [0.02, (y1 - 0.15).max(0.0), 0.98, y1]
        };
        Self {
            left: band(roi.map(|r| &r.left)),
            right: band(roi.map(|r| &r.right)),
        }
    }
}

/// Measure every recording's sync. `progress(fraction, message)` reports
/// along the way; `cancel` stops early (returns what was measured).
pub fn measure_recordings(
    left: &[PathBuf],
    right: &[PathBuf],
    bands: &SyncBands,
    progress: &mut dyn FnMut(f32, &str),
    cancel: &AtomicBool,
) -> Result<Vec<RecordingSync>, String> {
    let recordings = group_recordings(left, right)?;
    let total = recordings.len() as f32;
    let mut out = Vec::new();
    for (k, rec) in recordings.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let i = rec.files.start;
        let (lp, rp) = (&left[i], &right[i]);
        let msg = format!(
            "Recording {} of {}: {} + {}",
            k + 1,
            total as usize,
            file_name(lp),
            file_name(rp)
        );
        progress(k as f32 / total, &msg);
        // Lags are measured in seconds: count them in frames at the rate
        // frames really come.
        let fps = FrameClock::open(&lp.as_path().into())
            .map_err(|e| e.to_string())?
            .real_fps();
        let (dur_l, dur_r) = (file_facts(lp)?.1, file_facts(rp)?.1);
        // Sound first, at a few points of the first files (clear of
        // start-up noise): cheap, and usually enough. Only when it is
        // unclear is video decoded to measure the rig sway.
        let span = dur_l.min(dur_r);
        let points: Vec<f64> = MEASURE_AT
            .iter()
            .map(|at| (span * at).max(0.0))
            .filter(|t0| t0 + SWAY_SECS + 2.0 <= span)
            .collect();
        let mut audios: Vec<(f64, Option<LagEstimate>)> = Vec::new();
        for (w, &t0) in points.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let step = (k as f32 + 0.2 * w as f32 / points.len() as f32) / total;
            progress(step, &format!("{msg}: sound {} of {}", w + 1, points.len()));
            audios.push((t0, measure_audio(lp, rp, t0, fps)));
        }
        let measured: Vec<LagEstimate> = audios.iter().filter_map(|a| a.1).collect();
        let audio = median_estimate(&measured);
        let sway = if sound_is_clear(&measured) {
            None
        } else {
            let mut sways = Vec::new();
            for (w, &(t0, a)) in audios.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let step = (k as f32 + 0.2 + 0.8 * w as f32 / audios.len() as f32) / total;
                progress(
                    step,
                    &format!(
                        "{msg}: sound unclear, rig sway {} of {}",
                        w + 1,
                        audios.len()
                    ),
                );
                let expected = a.filter(clear_audio).map(|a| a.frames);
                sways.extend(measure_sway(lp, rp, bands, t0, fps, expected, cancel));
            }
            median_estimate(&sways)
        };
        let (lag, note) = choose(audio, sway);
        let offset = lag.map(|l| rec.right_frame as i64 - rec.left_frame as i64 + l.round() as i64);
        log::info!(
            "Sync {msg}: audio {}, sway {} -> {note}",
            describe(audio),
            describe(sway)
        );
        out.push(RecordingSync {
            recording: rec,
            audio,
            sway,
            lag,
            offset,
            note,
        });
    }
    progress(1.0, "Sync measured");
    Ok(out)
}

/// The estimate with the median lag among those that matched clearly
/// (all of them when none did).
fn median_estimate(v: &[LagEstimate]) -> Option<LagEstimate> {
    let good: Vec<LagEstimate> = v
        .iter()
        .copied()
        .filter(|e| e.distinct >= MIN_DISTINCT)
        .collect();
    let mut pick = if good.is_empty() { v.to_vec() } else { good };
    pick.sort_by(|a, b| a.frames.total_cmp(&b.frames));
    pick.get(pick.len() / 2).copied()
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn describe(l: Option<LagEstimate>) -> String {
    l.map_or("-".into(), |l| {
        format!(
            "{:+.1} frames (score {:.2}, {:.1}x)",
            l.frames, l.score, l.distinct
        )
    })
}

/// Pick the lag: the sway when it is clear (it measures the pictures
/// themselves), else the sound; say when they disagree.
/// A sound measurement that matched clearly.
fn clear_audio(a: &LagEstimate) -> bool {
    a.score >= MIN_AUDIO_SCORE && a.distinct >= MIN_DISTINCT
}

/// The sound settles the sync: at least two points matched clearly
/// within a frame of their median, and they are most of the clear ones
/// (one stray point is outvoted).
fn sound_is_clear(points: &[LagEstimate]) -> bool {
    let mut clear: Vec<f64> = points
        .iter()
        .filter(|a| clear_audio(a))
        .map(|a| a.frames)
        .collect();
    if clear.len() < 2 {
        return false;
    }
    clear.sort_by(f64::total_cmp);
    let median = clear[clear.len() / 2];
    let near = clear.iter().filter(|v| (*v - median).abs() <= 1.0).count();
    near >= 2 && 2 * near > clear.len()
}

fn choose(audio: Option<LagEstimate>, sway: Option<LagEstimate>) -> (Option<f64>, String) {
    let good_a = audio.filter(clear_audio);
    let good_s = sway.filter(|s| s.score >= MIN_SWAY_SCORE && s.distinct >= MIN_DISTINCT);
    match (good_a, good_s) {
        (Some(a), Some(s)) if (a.frames - s.frames).abs() <= 1.5 => {
            // Two independent measurements of the same thing: average.
            let lag = 0.5 * (a.frames + s.frames);
            (Some(lag), "sound and sway agree".into())
        }
        (Some(a), Some(s)) => (
            Some(s.frames),
            format!(
                "sound ({:+.1}) and sway ({:+.1}) disagree - using the sway; check it",
                a.frames, s.frames
            ),
        ),
        (None, Some(s)) => (Some(s.frames), "from sway (sound unclear)".into()),
        (Some(a), None) if sway.is_none() => (Some(a.frames), "from sound".into()),
        (Some(a), None) => (Some(a.frames), "from sound (little sway)".into()),
        (None, None) => (None, "couldn't measure - set it by hand".into()),
    }
}

fn measure_audio(left: &Path, right: &Path, t0: f64, fps: f64) -> Option<LagEstimate> {
    use reco_io::ffmpeg::calibration_io::extract_audio_window;
    let a = extract_audio_window(left, t0, AUDIO_SECS, AUDIO_RATE)
        .map_err(|e| log::info!("Sync: no audio from {}: {e}", left.display()))
        .ok()?;
    let start = (t0 - AUDIO_SEARCH_SECS).max(0.0);
    let b = extract_audio_window(
        right,
        start,
        AUDIO_SECS + 2.0 * AUDIO_SEARCH_SECS,
        AUDIO_RATE,
    )
    .map_err(|e| log::info!("Sync: no audio from {}: {e}", right.display()))
    .ok()?;
    audio_lag(&a, &b, AUDIO_RATE, start - t0, AUDIO_SEARCH_SECS, fps)
}

/// Decode `secs` of video from `start_secs` and track the background
/// bands; returns the motion and the first frame's number.
fn track_bands(
    path: &Path,
    band: [f32; 4],
    start_secs: f64,
    secs: f64,
    fps: f64,
    cancel: &AtomicBool,
) -> Option<(BandMotion, i64)> {
    let mut dec = VideoDecoder::open(path).ok()?;
    let (w, h) = (dec.width() as usize, dec.height() as usize);
    let px = |v: f32, n: usize| (v.clamp(0.0, 1.0) * n as f32) as usize & !1;
    let rect = [
        px(band[0], w),
        px(band[1], h),
        px(band[2], w),
        px(band[3], h),
    ];
    if rect[2] < rect[0] + 64 || rect[3] < rect[1] + 32 {
        return None;
    }
    let start_secs = start_secs.max(0.0);
    dec.seek_to_secs(start_secs).ok()?;
    let target_us = (start_secs * 1e6) as i64;
    let want = (secs * fps) as usize;
    let mut motion = BandMotion::new();
    let mut first = None;
    while motion.len() < want {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let f = dec.next_frame().ok()??;
        if f.timestamp_us < target_us - 1000 {
            continue;
        }
        first.get_or_insert((f.timestamp_us as f64 * fps / 1e6).round() as i64);
        motion.push(&f.y, w, rect);
    }
    Some((motion, first?))
}

fn measure_sway(
    left: &Path,
    right: &Path,
    bands: &SyncBands,
    t0: f64,
    fps: f64,
    expected: Option<f64>,
    cancel: &AtomicBool,
) -> Option<LagEstimate> {
    let search = if expected.is_some() {
        SWAY_SEARCH_NEAR
    } else {
        SWAY_SEARCH_WIDE
    };
    let e = expected.unwrap_or(0.0);
    let margin = (search as f64 + 2.0) / fps;
    let (lm, lf) = track_bands(left, bands.left, t0, SWAY_SECS, fps, cancel)?;
    let (rm, rf) = track_bands(
        right,
        bands.right,
        t0 + e / fps - margin,
        SWAY_SECS + 2.0 * margin,
        fps,
        cancel,
    )?;
    motion_lag(&lm, &rm, lf, rf, e, search)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn est(frames: f64, score: f64) -> Option<LagEstimate> {
        Some(LagEstimate {
            frames,
            score,
            distinct: 2.0,
        })
    }

    #[test]
    fn sound_is_clear_when_two_points_agree() {
        let e = |f| est(f, 0.2).unwrap();
        assert!(sound_is_clear(&[e(-0.2), e(-0.4), e(5.0)]));
        assert!(!sound_is_clear(&[e(-0.2), e(1.5)]));
        assert!(!sound_is_clear(&[e(-0.2)]));
        let weak = est(0.0, 0.01).unwrap();
        assert!(!sound_is_clear(&[e(0.0), weak]));
    }

    #[test]
    fn choose_averages_agreement_and_flags_disagreement() {
        let lag = choose(est(3.2, 0.4), est(3.6, 0.6)).0.unwrap();
        assert!((lag - 3.4).abs() < 1e-9, "{lag}");
        let (lag, note) = choose(est(0.0, 0.4), est(4.0, 0.6));
        assert_eq!(lag, Some(4.0));
        assert!(note.contains("disagree"));
        assert_eq!(choose(est(2.0, 0.4), est(9.0, 0.1)).0, Some(2.0));
        assert_eq!(choose(est(2.0, 0.02), est(9.0, 0.1)).0, None);
    }
}
