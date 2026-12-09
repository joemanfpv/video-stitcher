//! Field masks that change during a match.
//!
//! A match can have several field masks (the camera was moved at
//! half-time), each applying from a time on the clip timeline; the
//! earliest also covers the time before it (see
//! [`reco_core::calibration::active_field_roi`]). They are saved in the
//! match's edit file; the calibration's own `field_roi` is only the
//! default for matches without any.
//!
//! Pure helpers (no Slint types) so they are unit tested here.

use std::path::{Path, PathBuf};

use reco_core::calibration::{FieldRoi, FieldRoiChange};
use reco_io::stitch_job::InputPath;

/// Masks set within this many seconds of an existing one replace it
/// instead of adding another change.
pub const SAME_TIME_SECS: f64 = 0.5;

/// Add `roi` from `start_secs`, replacing a mask set at (nearly) the same
/// time, keeping the list sorted. When the list is empty and `default`
/// (the calibration's mask) exists, it is kept as the mask before
/// `start_secs`, so setting a second-half mask doesn't also replace the
/// first half. Returns the new mask's index.
pub fn set_mask(
    masks: &mut Vec<FieldRoiChange>,
    start_secs: f64,
    roi: FieldRoi,
    default: Option<&FieldRoi>,
) -> usize {
    let start_secs = start_secs.max(0.0);
    if masks.is_empty()
        && start_secs > SAME_TIME_SECS
        && let Some(default) = default
    {
        masks.push(FieldRoiChange {
            start_secs: 0.0,
            roi: default.clone(),
        });
    }
    if let Some(i) = masks
        .iter()
        .position(|m| (m.start_secs - start_secs).abs() <= SAME_TIME_SECS)
    {
        masks[i].roi = roi;
        return i;
    }
    let i = masks.partition_point(|m| m.start_secs < start_secs);
    masks.insert(i, FieldRoiChange { start_secs, roi });
    i
}

/// Raw frame index in one camera's recording for a frame on the
/// stitched timeline, under the match's camera sync (see
/// [`reco_core::sync`]; a constant offset skips that many right frames
/// when positive, left frames when negative).
pub fn camera_frame(timeline_frame: u64, sync: &reco_core::sync::SyncPlan, left: bool) -> u64 {
    let mut c = sync.cursor_at(timeline_frame);
    let (l, r) = c.skips();
    c.skipped(l, r);
    let (lp, rp) = c.positions();
    if left { lp } else { rp }
}

/// Which file of a (possibly split) recording holds frame `index`, and
/// the frame number within that file. `frames_in` gives each file's
/// frame count; `None` when a count is unknown or `index` is past the
/// end (the last file is then used, clamped to its last frame).
pub fn locate_frame(
    input: &InputPath,
    index: u64,
    frames_in: impl Fn(&Path) -> Option<u64>,
) -> Option<(PathBuf, u64)> {
    let files: Vec<&PathBuf> = match input {
        InputPath::Single(p) => return Some((p.clone(), index)),
        InputPath::Chained(ps) => ps.iter().collect(),
    };
    let mut remaining = index;
    for (i, file) in files.iter().enumerate() {
        let count = frames_in(file)?;
        if remaining < count || i + 1 == files.len() {
            return Some(((*file).clone(), remaining.min(count.saturating_sub(1))));
        }
        remaining -= count;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roi(x: f64) -> FieldRoi {
        FieldRoi {
            goals: Vec::new(),
            left: vec![[x, 0.0], [x, 1.0], [1.0, 1.0]],
            right: Vec::new(),
        }
    }

    #[test]
    fn second_half_mask_keeps_the_default_for_the_first_half() {
        let mut masks = Vec::new();
        assert_eq!(set_mask(&mut masks, 1800.0, roi(0.2), Some(&roi(0.1))), 1);
        assert_eq!(masks.len(), 2);
        assert_eq!(masks[0].start_secs, 0.0);
        assert_eq!(masks[0].roi, roi(0.1));
        assert_eq!(masks[1].start_secs, 1800.0);
    }

    #[test]
    fn masks_stay_sorted_and_same_time_replaces() {
        let mut masks = Vec::new();
        set_mask(&mut masks, 0.0, roi(0.1), Some(&roi(0.9)));
        assert_eq!(masks.len(), 1, "a mask at the start replaces the default");
        set_mask(&mut masks, 2000.0, roi(0.3), None);
        assert_eq!(set_mask(&mut masks, 1000.0, roi(0.2), None), 1);
        let starts: Vec<f64> = masks.iter().map(|m| m.start_secs).collect();
        assert_eq!(starts, vec![0.0, 1000.0, 2000.0]);
        assert_eq!(set_mask(&mut masks, 1000.3, roi(0.4), None), 1);
        assert_eq!(masks.len(), 3);
        assert_eq!(masks[1].roi, roi(0.4));
    }

    #[test]
    fn sync_offset_shifts_the_late_camera() {
        let plan = |o: i64| reco_core::sync::SyncPlan::constant(o);
        assert_eq!(camera_frame(100, &plan(5), true), 100);
        assert_eq!(camera_frame(100, &plan(5), false), 105);
        assert_eq!(camera_frame(100, &plan(-7), true), 107);
        assert_eq!(camera_frame(100, &plan(-7), false), 100);
        // A restart at left frame 50 with the right camera 3 frames late.
        let restart = reco_core::sync::SyncPlan::new(0, [(50, 3)]).unwrap();
        assert_eq!(camera_frame(40, &restart, false), 40);
        assert_eq!(camera_frame(100, &restart, true), 100);
        assert_eq!(camera_frame(100, &restart, false), 103);
    }

    #[test]
    fn split_recordings_map_to_the_right_file() {
        let input = InputPath::Chained(vec![
            PathBuf::from("a.mp4"),
            PathBuf::from("b.mp4"),
            PathBuf::from("c.mp4"),
        ]);
        let frames = |_: &Path| Some(100);
        assert_eq!(
            locate_frame(&input, 50, frames),
            Some((PathBuf::from("a.mp4"), 50))
        );
        assert_eq!(
            locate_frame(&input, 100, frames),
            Some((PathBuf::from("b.mp4"), 0))
        );
        assert_eq!(
            locate_frame(&input, 250, frames),
            Some((PathBuf::from("c.mp4"), 50))
        );
        // Past the end: last frame of the last file.
        assert_eq!(
            locate_frame(&input, 999, frames),
            Some((PathBuf::from("c.mp4"), 99))
        );
        assert_eq!(locate_frame(&input, 5, |_| None), None);
        let single = InputPath::Single(PathBuf::from("x.mp4"));
        assert_eq!(
            locate_frame(&single, 7, |_| None),
            Some((PathBuf::from("x.mp4"), 7))
        );
    }
}
