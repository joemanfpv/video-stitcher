//! Export queue: exports set up now and run later, one after another
//! (e.g. a weekend of games overnight).
//!
//! Each queued export is a full [`ExportJob`] copied when it was queued,
//! so editing or opening another match afterwards doesn't change it. The
//! queue is saved under the reco config directory (`export_queue.json`)
//! whenever it changes, so closing the app keeps it; an export that was
//! running when the app closed is waiting again on the next start.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::export::{ExportJob, ExportOutcome};

/// Settings namespace: the queue lives at `<config>/reco/export_queue.json`.
const NAMESPACE: &str = "export_queue";

/// Where a queued export stands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum JobStatus {
    /// Not run yet.
    Waiting,
    /// Exporting now.
    Running,
    /// Finished: this many frames written.
    Done {
        /// Frames written.
        frames: u64,
    },
    /// Stopped with an error.
    Failed {
        /// What went wrong, for the list.
        reason: String,
    },
    /// Cancelled or skipped by the user.
    Cancelled,
}

impl JobStatus {
    /// The status an export's outcome leaves its job in.
    pub fn of(outcome: &ExportOutcome) -> Self {
        match outcome {
            ExportOutcome::Ok(frames, _) => Self::Done { frames: *frames },
            ExportOutcome::Cancelled => Self::Cancelled,
            ExportOutcome::Failed(e) => Self::Failed {
                reason: e.detail.clone(),
            },
        }
    }

    /// Short name for the UI (`waiting`, `running`, `done`, `failed`,
    /// `cancelled`).
    pub fn key(&self) -> &'static str {
        match self {
            Self::Waiting => "waiting",
            Self::Running => "running",
            Self::Done { .. } => "done",
            Self::Failed { .. } => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    /// Finished one way or another (not waiting or running).
    pub fn finished(&self) -> bool {
        !matches!(self, Self::Waiting | Self::Running)
    }
}

/// One export in the queue.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedExport {
    /// Stable id within the queue (rows refer to jobs by it).
    pub id: u64,
    /// The export, as set up when it was queued.
    pub job: ExportJob,
    /// Where it stands.
    pub status: JobStatus,
    /// A warning from when it was queued (e.g. it will set saved
    /// detections aside and run the AI).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl QueuedExport {
    /// The game's name: the first left video file's name without
    /// extension.
    pub fn game(&self) -> String {
        file_stem(self.job.left.first_path())
    }

    /// One line describing the export: range, cuts, camera, size, codec
    /// and output file.
    pub fn detail(&self) -> String {
        let j = &self.job;
        let mut parts = vec![format!("{}-{}", clock(j.start_secs), clock(j.end_secs))];
        if let Some(segments) = &j.keep_segments {
            let cuts = segments.len().saturating_sub(1);
            if cuts > 0 {
                parts.push(format!("{cuts} cut{}", if cuts == 1 { "" } else { "s" }));
            }
        }
        parts.push(camera_label(&j.autocam).to_string());
        parts.push(format!("{}x{} {}", j.width, j.height, j.codec_str));
        let out = j
            .output
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        parts.push(format!("-> {out}"));
        parts.join(", ")
    }

    /// The status line for the list.
    pub fn status_text(&self) -> String {
        match &self.status {
            JobStatus::Waiting => "Waiting".into(),
            JobStatus::Running => "Exporting".into(),
            JobStatus::Done { frames } => format!("Done ({frames} frames)"),
            JobStatus::Failed { reason } => format!("Failed: {reason}"),
            JobStatus::Cancelled => "Cancelled".into(),
        }
    }
}

/// The camera an export uses, as the list shows it.
fn camera_label(ac: &crate::export::AutocamUiConfig) -> &'static str {
    if !ac.enabled || ac.model_path.is_empty() {
        return "no AI camera";
    }
    match ac.tracking_mode.as_str() {
        "ball" => "AI ball camera",
        "sweep" => "AI sweep camera",
        _ => match ac.planned.camera_mode.as_str() {
            "two_pass" => "AI planned camera (two-pass)",
            "light" => "AI planned camera (light)",
            _ => "AI camera",
        },
    }
}

fn file_stem(path: &Path) -> String {
    path.file_stem().map_or_else(
        || path.display().to_string(),
        |s| s.to_string_lossy().into_owned(),
    )
}

/// `h:mm:ss` (or `m:ss` under an hour).
fn clock(secs: f32) -> String {
    let t = secs.max(0.0).round() as u64;
    let (h, m, s) = (t / 3600, t / 60 % 60, t % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

/// The queue of exports, in the order they run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExportQueue {
    /// Queued exports, first to run first.
    pub jobs: Vec<QueuedExport>,
    /// Next id to hand out.
    next_id: u64,
}

impl ExportQueue {
    /// Load the saved queue (empty when there is none or it can't be
    /// read). An export left running by a closed app is waiting again.
    pub fn load() -> Self {
        let mut queue: Self = reco_io::settings::load_or_default(NAMESPACE);
        queue.reset_running();
        queue
    }

    /// Save the queue. Errors are logged: the queue still runs this
    /// session.
    pub fn save(&self) {
        if let Err(e) = reco_io::settings::save(NAMESPACE, self) {
            log::warn!("Export queue not saved: {e}");
        }
    }

    fn reset_running(&mut self) {
        for j in &mut self.jobs {
            if j.status == JobStatus::Running {
                j.status = JobStatus::Waiting;
            }
        }
    }

    /// Add an export at the end, with an optional warning for the list.
    ///
    /// # Errors
    /// Refuses an export writing to the same file as one still waiting or
    /// running (the later one would overwrite the earlier).
    pub fn push(&mut self, job: ExportJob, note: Option<String>) -> Result<u64, String> {
        if let Some(other) = self
            .jobs
            .iter()
            .find(|j| !j.status.finished() && same_file(&j.job.output, &job.output))
        {
            return Err(format!(
                "\"{}\" in the queue already exports to {}. Pick another output file.",
                other.game(),
                job.output.display()
            ));
        }
        let id = self.next_id;
        self.next_id += 1;
        self.jobs.push(QueuedExport {
            id,
            job,
            status: JobStatus::Waiting,
            note,
        });
        Ok(id)
    }

    /// Remove an export unless it is running. Returns whether it was
    /// removed.
    pub fn remove(&mut self, id: u64) -> bool {
        let before = self.jobs.len();
        self.jobs
            .retain(|j| j.id != id || j.status == JobStatus::Running);
        self.jobs.len() != before
    }

    /// Remove every finished export.
    pub fn clear_finished(&mut self) {
        self.jobs.retain(|j| !j.status.finished());
    }

    /// The first waiting export.
    pub fn next_waiting(&self) -> Option<&QueuedExport> {
        self.jobs.iter().find(|j| j.status == JobStatus::Waiting)
    }

    /// The export with this id.
    pub fn get_mut(&mut self, id: u64) -> Option<&mut QueuedExport> {
        self.jobs.iter_mut().find(|j| j.id == id)
    }

    /// How many exports are waiting.
    pub fn waiting(&self) -> usize {
        self.jobs
            .iter()
            .filter(|j| j.status == JobStatus::Waiting)
            .count()
    }

    /// `(position, count)` of an export in the whole list, for "game 3
    /// of 6".
    pub fn position(&self, id: u64) -> (usize, usize) {
        let pos = self
            .jobs
            .iter()
            .position(|j| j.id == id)
            .map_or(0, |i| i + 1);
        (pos, self.jobs.len())
    }

    /// A summary of the finished exports: "4 done, 1 failed, 1
    /// cancelled".
    pub fn summary(&self) -> String {
        let count = |key: &str| self.jobs.iter().filter(|j| j.status.key() == key).count();
        let mut parts = vec![format!("{} done", count("done"))];
        for (key, n) in [
            ("failed", count("failed")),
            ("cancelled", count("cancelled")),
        ] {
            if n > 0 {
                parts.push(format!("{n} {key}"));
            }
        }
        parts.join(", ")
    }
}

/// Whether two output paths are the same file (case-insensitively on
/// Windows and macOS, whose file systems usually are).
fn same_file(a: &Path, b: &Path) -> bool {
    let norm = |p: &Path| {
        let p = crate::edit_file::normalize(p).display().to_string();
        if cfg!(any(windows, target_os = "macos")) {
            p.to_lowercase()
        } else {
            p
        }
    };
    norm(a) == norm(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn job(output: &str) -> ExportJob {
        use reco_core::calibration::{CameraParams, MatchCalibration, PlaneLayout};
        let cam = CameraParams {
            width: 3840,
            height: 2160,
            fx: 2000.0,
            fy: 2000.0,
            cx: 1920.0,
            cy: 1080.0,
            d: [0.0; 4],
        };
        let cal = MatchCalibration {
            left: cam.clone(),
            right: cam,
            layout: PlaneLayout {
                camera_axis_offset: 0.35,
                intersect: 0.6,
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
            blend_width: 0.15,
            rig: None,
        };
        ExportJob {
            left: reco_io::stitch_job::InputPath::Single(PathBuf::from("games/REC-0012.MP4")),
            right: reco_io::stitch_job::InputPath::Single(PathBuf::from("games/REC-0012R.MP4")),
            cal,
            output: PathBuf::from(output),
            replay_enabled: false,
            events_path: None,
            width: 1920,
            height: 1080,
            codec_str: "H.264".into(),
            quality_str: "balanced".into(),
            blend: 0.1,
            seam_match: None,
            image_adjust: reco_core::render::image_adjust::ImageAdjust::NEUTRAL,
            vertical_scale: 1.0,
            scoreboard: None,
            start_secs: 30.0,
            end_secs: 3725.0,
            keep_segments: Some(vec![(30.0, 1500.0), (1800.0, 3725.0)]),
            autocam: crate::export::AutocamUiConfig::test_default(),
            fast_decode: false,
        }
    }

    #[test]
    fn the_same_output_file_is_refused_until_the_first_finishes() {
        let mut q = ExportQueue::default();
        let a = q.push(job("out/a.mp4"), None).unwrap();
        assert!(q.push(job("out/a.mp4"), None).is_err());
        q.get_mut(a).unwrap().status = JobStatus::Done { frames: 9 };
        assert!(q.push(job("out/a.mp4"), None).is_ok());
    }

    #[test]
    fn jobs_run_in_order_and_a_running_one_stays() {
        let mut q = ExportQueue::default();
        let a = q.push(job("a.mp4"), None).unwrap();
        let b = q.push(job("b.mp4"), None).unwrap();
        assert_eq!(q.next_waiting().unwrap().id, a);
        q.get_mut(a).unwrap().status = JobStatus::Running;
        assert_eq!(q.next_waiting().unwrap().id, b);
        assert!(!q.remove(a), "a running export can't be removed");
        assert!(q.remove(b));
        assert_eq!(q.waiting(), 0);
        assert_eq!(q.position(a), (1, 1));
    }

    #[test]
    fn a_saved_queue_reloads_with_the_running_export_waiting() {
        let mut q = ExportQueue::default();
        let a = q.push(job("a.mp4"), None).unwrap();
        let b = q.push(job("b.mp4"), None).unwrap();
        q.get_mut(a).unwrap().status = JobStatus::Failed {
            reason: "no GPU".into(),
        };
        q.get_mut(b).unwrap().status = JobStatus::Running;
        let text = serde_json::to_string(&q).unwrap();
        let mut back: ExportQueue = serde_json::from_str(&text).unwrap();
        back.reset_running();
        assert_eq!(back.jobs.len(), 2);
        assert_eq!(back.jobs[1].status, JobStatus::Waiting);
        assert_eq!(back.jobs[1].job.keep_segments, q.jobs[1].job.keep_segments);
        // New ids carry on after the saved ones.
        let c = back.push(job("c.mp4"), None).unwrap();
        assert!(c > b);
        assert_eq!(back.summary(), "0 done, 1 failed");
    }

    #[test]
    fn the_list_describes_each_export() {
        let mut q = ExportQueue::default();
        q.push(job("out/REC-0012_stitched.mp4"), None).unwrap();
        let j = &q.jobs[0];
        assert_eq!(j.game(), "REC-0012");
        assert_eq!(
            j.detail(),
            "0:30-1:02:05, 1 cut, no AI camera, 1920x1080 H.264, -> REC-0012_stitched.mp4"
        );
        assert_eq!(j.status_text(), "Waiting");
    }
}
