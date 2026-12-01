//! Auto sync: measure the cameras' sync for each recording of the loaded
//! match (each time the cameras were started) in the background, from
//! sound and rig sway (see [`reco_calibrate::recording_sync`]).
//!
//! The results are saved with the match ([`crate::edit_file`]) and shown
//! per recording, where the user can adjust an offset. Preview and export
//! pair the cameras' frames by the resulting [`SyncPlan`].

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;

use reco_core::sync::SyncPlan;
use reco_io::stitch_job::InputPath;

use crate::edit_file::RecordingSync;

/// A running Auto sync.
pub struct SyncJob {
    /// The result, when done.
    pub rx: Receiver<Result<Vec<RecordingSync>, String>>,
    /// Set to stop early.
    pub cancel: Arc<AtomicBool>,
}

/// The match's sync: `base` (the calibration's offset) unless a
/// recording's entry replaces it, then each recording's offset from its
/// first frame on. Falls back to `base` for the whole match if the
/// entries don't form a valid plan.
pub fn plan(base: i64, entries: &[RecordingSync]) -> SyncPlan {
    SyncPlan::new(base, changes(entries)).unwrap_or_else(|e| {
        log::warn!("Camera sync per recording ignored: {e}");
        SyncPlan::constant(base)
    })
}

/// The entries as `(left input frame, offset)` changes.
pub fn changes(entries: &[RecordingSync]) -> Vec<(u64, i64)> {
    entries.iter().map(|e| (e.left_frame, e.offset)).collect()
}

fn files(input: &InputPath) -> Vec<PathBuf> {
    match input {
        InputPath::Single(p) => vec![p.clone()],
        InputPath::Chained(v) => v.clone(),
    }
}

/// Start measuring on a background thread. `base` is the offset to keep
/// for a recording that can't be measured (the previous recording's
/// otherwise); `progress` gets status text along the way.
pub fn start(
    left: &InputPath,
    right: &InputPath,
    roi: Option<reco_core::calibration::FieldRoi>,
    base: i64,
    progress: impl Fn(String) + Send + 'static,
) -> SyncJob {
    let (left, right) = (files(left), files(right));
    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let stop = Arc::clone(&cancel);
    std::thread::Builder::new()
        .name("auto_sync".into())
        .spawn(move || {
            let bands = reco_calibrate::recording_sync::SyncBands::from_field_roi(roi.as_ref());
            let result = reco_calibrate::recording_sync::measure_recordings(
                &left,
                &right,
                &bands,
                &mut |f, msg| progress(format!("{:.0}% - {msg}", f * 100.0)),
                &stop,
            )
            .map(|measured| entries(&measured, &left, &right, base));
            let _ = tx.send(result);
        })
        .expect("spawn auto sync thread");
    SyncJob { rx, cancel }
}

/// Measured recordings as edit-file entries; one that couldn't be
/// measured keeps the previous recording's offset (or `base`).
fn entries(
    measured: &[reco_calibrate::recording_sync::RecordingSync],
    left: &[PathBuf],
    right: &[PathBuf],
    base: i64,
) -> Vec<RecordingSync> {
    let name = |p: Option<&PathBuf>| {
        p.and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    let mut prev = base;
    measured
        .iter()
        .map(|m| {
            let first = m.recording.files.start;
            let offset = m.offset.unwrap_or(prev);
            prev = offset;
            RecordingSync {
                left_frame: m.recording.left_frame,
                offset,
                files: format!("{} + {}", name(left.get(first)), name(right.get(first))),
                measured: m.offset,
                sound_frames: m.audio.map(|a| a.frames),
                sway_frames: m.sway.map(|s| s.frames),
                note: m.note.clone(),
            }
        })
        .collect()
}

/// One row of the sync list in the UI: `(label, offset, detail, warn)`.
pub fn row(i: usize, e: &RecordingSync) -> (String, i32, String, bool) {
    let lag = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:+.1}"));
    let mut detail = format!(
        "{} - sound {}, sway {}: {}",
        e.files,
        lag(e.sound_frames),
        lag(e.sway_frames),
        e.note
    );
    if let Some(m) = e.measured
        && m != e.offset
    {
        detail.push_str(&format!(" (measured {m:+}, edited)"));
    }
    let warn = e.measured.is_none() || e.note.contains("disagree");
    (
        format!("Recording {}", i + 1),
        e.offset as i32,
        detail,
        warn,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_calibrate::recording_sync::{Recording, RecordingSync as Measured};
    use reco_calibrate::stream_sync::LagEstimate;

    fn measured(left_frame: u64, offset: Option<i64>, files: std::ops::Range<usize>) -> Measured {
        Measured {
            recording: Recording {
                files,
                left_frame,
                right_frame: left_frame,
            },
            audio: Some(LagEstimate {
                frames: 0.2,
                score: 0.3,
                distinct: 2.0,
            }),
            sway: None,
            lag: offset.map(|o| o as f64),
            offset,
            note: "from sound".into(),
        }
    }

    #[test]
    fn unmeasured_recordings_keep_the_previous_offset() {
        let left: Vec<PathBuf> = ["a.mp4", "b.mp4", "c.mp4"]
            .iter()
            .map(PathBuf::from)
            .collect();
        let right: Vec<PathBuf> = ["x.mp4", "y.mp4", "z.mp4"]
            .iter()
            .map(PathBuf::from)
            .collect();
        let e = entries(
            &[measured(0, Some(2), 0..2), measured(5000, None, 2..3)],
            &left,
            &right,
            7,
        );
        assert_eq!(e[0].offset, 2);
        assert_eq!(e[1].offset, 2);
        assert_eq!(e[1].measured, None);
        assert_eq!(e[1].files, "c.mp4 + z.mp4");
        assert!(row(1, &e[1]).3, "an unmeasured recording is flagged");
        let plan = plan(7, &e);
        assert_eq!(plan.base(), 2);
        assert!(plan.is_constant());
    }
}
