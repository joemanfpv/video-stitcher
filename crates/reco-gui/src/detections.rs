//! Saved detections for exports: the file next to the left video, and
//! whether an export can reuse it instead of running the AI (see
//! [`reco_autocam::detections_cache`]).
//!
//! The decision is made twice with the same function: for the status
//! line in the export dialog, and again when the export starts, so the
//! dialog never promises something the export then does differently.

use std::path::PathBuf;

use reco_autocam::detections_cache::{CacheFile, CacheMode, DetectionCache, DetectionSettings};
use reco_io::stitch_job::InputPath;

/// The detections file for a left input: `<first left file stem>_detections.jsonl`
/// in the same folder, beside the match's `_edit.json`.
pub fn path_for(left: &InputPath) -> PathBuf {
    let first = left.first_path();
    let stem = first
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "reco".into());
    first.with_file_name(format!("{stem}_detections.jsonl"))
}

/// The source frames an export of `a..b` seconds needs saved, or `None`
/// for an empty range. Detections are saved on detection steps only, so
/// a recording of the same range ends up to a step short of its last
/// frame (and a range can start a frame off the saved phase); replay
/// answers those edge frames from the nearest saved step, so two steps
/// of slack at each end are not required.
fn needed_frames(a: f32, b: f32, fps: f32, interval: u64) -> Option<(u64, u64)> {
    let f = |secs: f32| (secs.max(0.0) as f64 * fps as f64).round() as u64;
    let slack = 2 * interval.max(1);
    let (from, to) = (f(a) + slack, f(b).saturating_sub(1 + slack));
    (b > a).then_some((from, to.max(from)))
}

/// What an export with saved detections on will do.
pub struct CacheChoice {
    /// The cache to put in the autocam config.
    pub cache: DetectionCache,
    /// The saved detections are used and the AI is skipped.
    pub replay: bool,
    /// One sentence for the export dialog.
    pub text: String,
}

/// Decide whether an export of `ranges` (source seconds) with `config`
/// can replay the saved detections, else record them.
pub fn choose(
    config: &reco_autocam::AutocamConfig,
    left: &InputPath,
    right: &InputPath,
    fps: f32,
    ranges: &[(f32, f32)],
    rerun_ai: bool,
) -> CacheChoice {
    let path = path_for(left);
    let videos = vec![
        left.first_path().to_path_buf(),
        right.first_path().to_path_buf(),
    ];
    let choice = |replay: bool, text: String| CacheChoice {
        cache: DetectionCache {
            mode: if replay {
                CacheMode::Replay
            } else {
                CacheMode::Record
            },
            path: path.clone(),
            videos: videos.clone(),
        },
        replay,
        text,
    };
    let record = |why: String| {
        choice(
            false,
            format!("{why} The AI will run and save its detections."),
        )
    };

    if !path.exists() {
        return record("No saved detections for this match yet.".into());
    }
    let file = match CacheFile::read(&path) {
        Ok(f) => f,
        Err(e) => return record(format!("The saved detections can't be read ({e}).")),
    };
    let want = match DetectionSettings::for_config(config, &videos, fps) {
        Ok(w) => w,
        Err(e) => return record(format!("A model file can't be read ({e}).")),
    };
    if let Some(why) = file.header.settings.mismatch(&want) {
        return record(format!("The saved detections were {why}."));
    }
    let missing = ranges
        .iter()
        .filter(|&&(a, b)| {
            needed_frames(a, b, want.fps, want.detection_interval)
                .is_some_and(|(from, to)| !file.covers(from, to))
        })
        .count();
    if missing > 0 {
        return choice(
            false,
            "The saved detections don't cover all of this export. The AI will run and add to them."
                .into(),
        );
    }
    if rerun_ai {
        return choice(
            false,
            "Saved detections fit, but \"Re-run AI\" is on: the AI will run and update them."
                .into(),
        );
    }
    choice(
        true,
        format!(
            "Saved detections fit this export ({} frames): the AI step will be skipped.",
            file.frame_count()
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_frames_of_a_range_need_not_be_saved() {
        // 60 s to 120 s at 30 fps, interval 2: frames 1800..3599 less
        // two steps (4 frames) at each end.
        assert_eq!(needed_frames(60.0, 120.0, 30.0, 2), Some((1804, 3595)));
        assert_eq!(needed_frames(5.0, 5.0, 30.0, 2), None);
        // A range shorter than the slack still checks one frame.
        assert_eq!(needed_frames(5.0, 5.1, 30.0, 2), Some((154, 154)));
    }

    #[test]
    fn detections_file_sits_beside_the_left_video() {
        let left = InputPath::Single(PathBuf::from("games/REC-0026-A.mp4"));
        assert_eq!(
            path_for(&left),
            PathBuf::from("games/REC-0026-A_detections.jsonl")
        );
    }
}
