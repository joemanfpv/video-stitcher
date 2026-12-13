//! Saved detections for exports: the file next to the left video, and
//! whether an export can reuse it instead of running the AI (see
//! [`reco_autocam::detections_cache`]).
//!
//! The decision is made twice with the same function: for the status
//! line in the export dialog, and again when the export starts, so the
//! dialog never promises something the export then does differently.

use std::path::PathBuf;

use reco_autocam::detections_cache::{
    CacheFile, CacheMode, DetectionCache, DetectionSettings, backup_path,
};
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
    /// The export will set saved detections aside (kept as the backup)
    /// and run the AI: worth a warning before starting.
    pub warning: bool,
}

/// The saved detections files of a match: the file, then its backup.
/// The saved detections files for `left` (the file and its backup) and
/// when each last changed, as text: changes when an export saves new
/// detections.
pub fn saved_stamp(left: &InputPath) -> String {
    let main = path_for(left);
    let backup = backup_path(&main);
    [main, backup]
        .iter()
        .filter_map(|p| {
            let meta = std::fs::metadata(p).ok()?;
            let modified = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_millis());
            Some(format!("{}:{}:{modified}", p.display(), meta.len()))
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn saved_files(left: &InputPath) -> Vec<(PathBuf, std::io::Result<CacheFile>)> {
    let main = path_for(left);
    let backup = backup_path(&main);
    [main, backup]
        .into_iter()
        .filter(|p| p.exists())
        .map(|p| {
            let file = CacheFile::read(&p);
            (p, file)
        })
        .collect()
}

/// The saved detections a review of `config` should use: a file (or its
/// backup) that the export would replay, the fuller one if both are, else
/// the file itself (reviewed as stale). `None` when nothing is saved.
pub fn review_file(
    config: &reco_autocam::AutocamConfig,
    left: &InputPath,
    right: &InputPath,
    fps: f32,
) -> Option<PathBuf> {
    let videos = vec![
        left.first_path().to_path_buf(),
        right.first_path().to_path_buf(),
    ];
    let want = DetectionSettings::for_config(config, &videos, fps).ok();
    let files = saved_files(left);
    // Of the files the export would replay, the one holding the most of
    // the match (the file itself on a tie).
    let mut best: Option<(&PathBuf, usize)> = None;
    for (p, f) in &files {
        if let (Ok(f), Some(w)) = (f, &want)
            && f.header.settings.replay_mismatch(w).is_none()
            && best.is_none_or(|(_, n)| f.frame_count() > n)
        {
            best = Some((p, f.frame_count()));
        }
    }
    best.map(|(p, _)| p)
        .or_else(|| files.first().map(|(p, _)| p))
        .cloned()
}

fn thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Decide whether an export of `ranges` (source seconds) with `config`
/// can replay saved detections (the match's file or its backup), else
/// record them: adding to a file with exactly these settings, or starting
/// a new file and keeping the old one as the backup.
pub fn choose(
    config: &reco_autocam::AutocamConfig,
    left: &InputPath,
    right: &InputPath,
    fps: f32,
    ranges: &[(f32, f32)],
    rerun_ai: bool,
) -> CacheChoice {
    let main = path_for(left);
    let videos = vec![
        left.first_path().to_path_buf(),
        right.first_path().to_path_buf(),
    ];
    let choice = |path: &PathBuf, replay: bool, text: String, warning: bool| CacheChoice {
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
        warning,
    };

    let want = match DetectionSettings::for_config(config, &videos, fps) {
        Ok(w) => w,
        Err(e) => {
            return choice(
                &main,
                false,
                format!(
                    "A model file can't be read ({e}). The AI will run and save its detections."
                ),
                false,
            );
        }
    };
    let files = saved_files(left);
    let covers = |file: &CacheFile| {
        ranges.iter().all(|&(a, b)| {
            needed_frames(a, b, want.fps, want.detection_interval)
                .is_none_or(|(from, to)| file.covers(from, to))
        })
    };
    let which = |p: &PathBuf| {
        if *p == main {
            String::new()
        } else {
            " (the kept earlier detections)".into()
        }
    };

    // Saved detections that fit and cover the export: replay them.
    if !rerun_ai {
        for (p, f) in &files {
            let Ok(f) = f else { continue };
            if f.header.settings.replay_mismatch(&want).is_none() && covers(f) {
                let saved = &f.header.settings;
                let filtered = saved.ball_confidence < want.ball_confidence
                    || saved.player_confidence < want.player_confidence;
                return choice(
                    p,
                    true,
                    format!(
                        "Saved detections{} fit this export ({} frames){}: the AI step will be \
                         skipped.{}",
                        which(p),
                        thousands(f.frame_count()),
                        if filtered {
                            ", leaving out those below this export's higher confidence"
                        } else {
                            ""
                        },
                        if saved.lacks_hoops(&want) {
                            " They were saved without the high balls around the hoops: turn on \
                             \"Re-run AI\" to include them."
                        } else {
                            ""
                        }
                    ),
                    false,
                );
            }
        }
    }
    // Saved detections with exactly these settings: run the AI and add
    // to them.
    for (p, f) in &files {
        let Ok(f) = f else { continue };
        if f.header.settings.mismatch(&want).is_none() {
            let text = if rerun_ai && covers(f) {
                format!(
                    "Saved detections{} fit, but \"Re-run AI\" is on: the AI will run and update \
                     them.",
                    which(p)
                )
            } else {
                format!(
                    "The saved detections{} don't cover all of this export. The AI will run and \
                     add to them.",
                    which(p)
                )
            };
            return choice(p, false, text, false);
        }
    }
    // Start a new file; the old one (if any) becomes the backup.
    let backup_note = || match files.iter().find(|(p, _)| *p != main) {
        Some((_, Ok(old))) => format!(
            ", replacing the older backup ({} frames)",
            thousands(old.frame_count())
        ),
        Some((_, Err(_))) => ", replacing the older backup".into(),
        None => String::new(),
    };
    match files.iter().find(|(p, _)| *p == main) {
        None => choice(
            &main,
            false,
            "No saved detections for this match yet. The AI will run and save its detections."
                .into(),
            false,
        ),
        Some((_, Err(e))) => choice(
            &main,
            false,
            format!(
                "The saved detections can't be read ({e}). The AI will run and save new ones; \
                 the unreadable file is kept as the backup{}.",
                backup_note()
            ),
            true,
        ),
        Some((_, Ok(f))) => {
            let why = match f.header.settings.replay_mismatch(&want) {
                Some(why) => format!("were {why}"),
                None if f.header.settings.lacks_hoops(&want) => {
                    "were saved without the high balls around the hoops".into()
                }
                None => "don't cover all of this export".into(),
            };
            choice(
                &main,
                false,
                format!(
                    "The saved detections ({} frames) {why}. The AI will run and save new ones; \
                     the old ones are kept as the backup{}.",
                    thousands(f.frame_count()),
                    backup_note()
                ),
                true,
            )
        }
    }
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
    fn frame_counts_read_easily() {
        assert_eq!(thousands(23196), "23,196");
        assert_eq!(thousands(408), "408");
        assert_eq!(thousands(1234567), "1,234,567");
    }

    #[test]
    fn detections_file_sits_beside_the_left_video() {
        let left = InputPath::Single(PathBuf::from("games/REC-0026-A.mp4"));
        assert_eq!(
            path_for(&left),
            PathBuf::from("games/REC-0026-A_detections.jsonl")
        );
    }

    /// A match folder with a model file and a detections file saved at
    /// `conf` (frames `0..=to`, every 5th), in a fresh temp folder.
    fn saved_match(name: &str, conf: f32, to: u64) -> (PathBuf, InputPath, InputPath) {
        let dir = std::env::temp_dir().join(format!("reco_det_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("ball.onnx");
        std::fs::write(&model, b"model").unwrap();
        let left = InputPath::Single(dir.join("L.mp4"));
        let right = InputPath::Single(dir.join("R.mp4"));
        write_saved(&model, &left, &right, conf, to);
        (model, left, right)
    }

    fn config(model: &std::path::Path, conf: f32) -> reco_autocam::AutocamConfig {
        reco_autocam::AutocamConfig::new(model)
            .with_detection_interval(5)
            .with_confidence(conf, 0.4)
    }

    fn write_saved(
        model: &std::path::Path,
        left: &InputPath,
        right: &InputPath,
        conf: f32,
        to: u64,
    ) {
        use std::io::Write;
        let videos = vec![
            left.first_path().to_path_buf(),
            right.first_path().to_path_buf(),
        ];
        let settings = DetectionSettings::for_config(&config(model, conf), &videos, 30.0).unwrap();
        let header = reco_autocam::detections_cache::CacheHeader {
            format: reco_autocam::detections_cache::FORMAT.into(),
            version: reco_autocam::detections_cache::VERSION,
            settings,
            class_names: vec!["ball".into(), "person".into()],
            written: 0,
        };
        let mut w = std::fs::File::create(path_for(left)).unwrap();
        writeln!(w, "{}", serde_json::to_string(&header).unwrap()).unwrap();
        for f in (0..=to).step_by(5) {
            writeln!(w, "{{\"f\":{f},\"c\":0,\"d\":[]}}").unwrap();
        }
    }

    #[test]
    fn a_higher_confidence_replays_and_a_lower_one_keeps_a_backup() {
        let (model, left, right) = saved_match("conf", 0.15, 3000);
        let ranges = [(10.0, 60.0)];
        // Raised: replay, leaving out the weaker detections.
        let c = choose(&config(&model, 0.25), &left, &right, 30.0, &ranges, false);
        assert!(c.replay, "{}", c.text);
        assert!(c.text.contains("higher confidence"), "{}", c.text);
        assert!(!c.warning);
        // Lowered: the AI runs, and the export warns the file is set aside.
        let c = choose(&config(&model, 0.10), &left, &right, 30.0, &ranges, false);
        assert!(!c.replay);
        assert!(c.warning);
        assert_eq!(c.cache.path, path_for(&left));
        assert!(c.text.contains("601 frames"), "{}", c.text);
        assert!(c.text.contains("kept as the backup"), "{}", c.text);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn detections_without_the_hoops_replay_and_say_so() {
        use reco_core::calibration::{FieldMark, FieldRoi, FieldRoiChange, MarkCamera};
        let (model, left, right) = saved_match("hoops", 0.25, 3000);
        let mut with_hoops = config(&model, 0.25).with_hoop_areas(true);
        with_hoops.field_roi_changes = vec![FieldRoiChange {
            start_secs: 0.0,
            roi: FieldRoi {
                left: vec![[0.1, 0.5], [0.9, 0.5], [0.5, 0.9]],
                right: Vec::new(),
                goals: vec![FieldMark {
                    camera: MarkCamera::Left,
                    x: 0.3,
                    y: 0.3,
                }],
            },
        }];
        let ranges = [(10.0, 60.0)];
        // Saved without a field mask, they hold every ball.
        let c = choose(&with_hoops, &left, &right, 30.0, &ranges, false);
        assert!(c.replay && !c.text.contains("hoops"), "{}", c.text);
        // Saved with the mask but not the hoops: used, with the hint.
        let path = path_for(&left);
        let videos = [left.first_path(), right.first_path()].map(|p| p.to_path_buf());
        let want = DetectionSettings::for_config(&with_hoops, &videos, 30.0).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let masks = serde_json::to_string(&want.field_masks).unwrap();
        let masked = text.replacen(
            "\"field_masks\":\"[]\"",
            &format!("\"field_masks\":{masks}"),
            1,
        );
        assert_ne!(text, masked);
        std::fs::write(&path, masked).unwrap();
        let c = choose(&with_hoops, &left, &right, 30.0, &ranges, false);
        assert!(
            c.replay && c.text.contains("around the hoops"),
            "{}",
            c.text
        );
        assert!(!c.text.contains("higher confidence"), "{}", c.text);
        // Running the AI again starts a new file.
        let c = choose(&with_hoops, &left, &right, 30.0, &ranges, true);
        assert!(!c.replay && c.warning, "{}", c.text);
        assert!(c.text.contains("without the high balls"), "{}", c.text);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn the_kept_backup_is_used_when_its_settings_fit() {
        let (model, left, right) = saved_match("backup", 0.25, 3000);
        // A short export at 0.10 set the whole-game file aside.
        let main = path_for(&left);
        std::fs::rename(&main, backup_path(&main)).unwrap();
        write_saved(&model, &left, &right, 0.10, 200);
        let ranges = [(10.0, 60.0)];
        let c = choose(&config(&model, 0.25), &left, &right, 30.0, &ranges, false);
        assert!(c.replay, "{}", c.text);
        assert_eq!(c.cache.path, backup_path(&main));
        assert!(c.text.contains("kept earlier"), "{}", c.text);
        // The review uses the backup too.
        assert_eq!(
            review_file(&config(&model, 0.25), &left, &right, 30.0),
            Some(backup_path(&main))
        );
        // At 0.10 the new file covers a short range only: replay that,
        // and add to it for a longer one.
        let c = choose(
            &config(&model, 0.10),
            &left,
            &right,
            30.0,
            &[(1.0, 5.0)],
            false,
        );
        assert!(c.replay, "{}", c.text);
        assert_eq!(c.cache.path, main);
        let c = choose(&config(&model, 0.10), &left, &right, 30.0, &ranges, false);
        assert!(!c.replay && !c.warning, "{}", c.text);
        assert_eq!(c.cache.path, main);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }
}
