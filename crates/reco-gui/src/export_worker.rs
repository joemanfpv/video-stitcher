//! Export worker process.
//!
//! An export can run in a child process: `reco-gui --export-worker
//! <job.json>` runs the saved [`ExportJob`] with no window and writes one
//! JSON [`WorkerMsg`] per line to its standard output. The GUI reads them
//! into the export panel ([`run_in_worker`]). A crash in the worker (Intel
//! Quick Sync decode can take the process down with it) then ends only the
//! worker: the GUI sees no outcome and can export again with standard
//! decode.
//!
//! Cancelling: the GUI writes `cancel` to the worker's standard input. The
//! worker also cancels when its input closes (the GUI went away), so it
//! never renders on unattended.

use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::export::{ExportJob, ExportOutcome, ExportReport, TelemetryView};

/// The command-line switch that runs `reco-gui` as an export worker.
pub const WORKER_ARG: &str = "--export-worker";

/// Makes the worker abort once it has rendered this many frames: a test
/// hook for the GUI's crash fallback.
const CRASH_AT_FRAME_ENV: &str = "RECO_WORKER_CRASH_AT_FRAME";

/// What the worker tells the GUI, one per line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorkerMsg {
    /// A status line.
    Status {
        /// The text.
        text: String,
    },
    /// How many frames the export will render.
    Total {
        /// Frame count.
        frames: u64,
    },
    /// Frames rendered so far.
    Progress {
        /// Frames rendered.
        frames: u64,
        /// Average rate, frames per second.
        fps: f64,
        /// Two-pass stage prefix.
        stage: String,
    },
    /// The pipeline's latest timings.
    Telemetry {
        /// The timings.
        view: TelemetryView,
    },
    /// How the export ended: always the last message.
    Outcome {
        /// The outcome.
        outcome: ExportOutcome,
    },
}

impl WorkerMsg {
    /// The message as one line of JSON (no newline).
    pub fn to_line(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// Parse one line, `None` when it isn't a message (e.g. a library
    /// printing to standard output).
    pub fn from_line(line: &str) -> Option<Self> {
        serde_json::from_str(line.trim()).ok()
    }
}

/// How a worker run ended.
#[derive(Debug)]
pub enum WorkerEnd {
    /// The worker reported an outcome.
    Finished(ExportOutcome),
    /// The worker could not start, or exited without an outcome (it
    /// crashed): why, for the log.
    Crashed(String),
}

// -- Worker side --

/// Writes the export's report to standard output.
struct StdoutReport {
    out: Mutex<std::io::Stdout>,
    crash_at_frame: Option<u64>,
}

impl StdoutReport {
    fn send(&self, msg: &WorkerMsg) {
        let mut out = self.out.lock().unwrap();
        // The GUI is gone if this fails: the closed input cancels us.
        let _ = writeln!(out, "{}", msg.to_line());
        let _ = out.flush();
    }
}

impl ExportReport for StdoutReport {
    fn status(&self, text: String) {
        self.send(&WorkerMsg::Status { text });
    }

    fn total(&self, frames: u64) {
        self.send(&WorkerMsg::Total { frames });
    }

    fn progress(&self, frames: u64, fps: f64, stage: &str) {
        if self.crash_at_frame.is_some_and(|n| frames >= n) {
            log::warn!("Export worker: aborting at frame {frames} ({CRASH_AT_FRAME_ENV} is set)");
            std::process::abort();
        }
        self.send(&WorkerMsg::Progress {
            frames,
            fps,
            stage: stage.to_string(),
        });
    }

    fn telemetry(&self, view: TelemetryView) {
        self.send(&WorkerMsg::Telemetry { view });
    }
}

/// Run the export saved in `job_path`, reporting on standard output.
/// Returns the process exit code: 0 once an outcome was reported (the
/// export may still have failed or been cancelled), 2 when the job can't
/// be read.
pub fn run_worker(job_path: &Path) -> i32 {
    let report = Arc::new(StdoutReport {
        out: Mutex::new(std::io::stdout()),
        crash_at_frame: std::env::var(CRASH_AT_FRAME_ENV)
            .ok()
            .and_then(|v| v.parse().ok()),
    });
    let job: ExportJob = match std::fs::read_to_string(job_path)
        .map_err(|e| e.to_string())
        .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
    {
        Ok(job) => job,
        Err(e) => {
            log::error!("Export worker: can't read {}: {e}", job_path.display());
            report.send(&WorkerMsg::Outcome {
                outcome: ExportOutcome::Failed(
                    reco_io::stitch_job::StitchError::Other(format!(
                        "export worker can't read its job: {e}"
                    ))
                    .into(),
                ),
            });
            return 2;
        }
    };
    log::info!(
        "Export worker: {} (fast decode {})",
        job.output.display(),
        if job.fast_decode { "on" } else { "off" }
    );

    // Cancel on "cancel", or when the GUI closes our input.
    let interrupted = Arc::new(AtomicBool::new(false));
    {
        let interrupted = Arc::clone(&interrupted);
        std::thread::Builder::new()
            .name("worker_cancel".into())
            .spawn(move || {
                let stdin = std::io::stdin();
                for line in stdin.lock().lines() {
                    match line {
                        Ok(l) if l.trim() == "cancel" => break,
                        Ok(_) => {}
                        Err(_) => break,
                    }
                }
                log::info!("Export worker: cancelling");
                interrupted.store(true, Ordering::Relaxed);
            })
            .expect("spawn worker cancel thread");
    }

    let outcome = crate::export::run_export(
        job,
        Arc::clone(&report) as Arc<dyn ExportReport>,
        &interrupted,
        Arc::new(Mutex::new(None)),
    );
    log::info!("Export worker: done ({outcome:?})");
    report.send(&WorkerMsg::Outcome { outcome });
    0
}

// -- GUI side --

/// Run `job` in a worker process, passing its reports to `report` and
/// cancelling it when `interrupted` is set. Blocks until the worker exits.
pub fn run_in_worker(
    job: &ExportJob,
    report: Arc<dyn ExportReport>,
    interrupted: &AtomicBool,
    last_progress_at: Arc<Mutex<Option<Instant>>>,
) -> WorkerEnd {
    use std::process::{Command, Stdio};

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let job_path = std::env::temp_dir().join(format!(
        "reco_export_job_{}_{}.json",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let written = serde_json::to_string(job)
        .map_err(|e| e.to_string())
        .and_then(|text| std::fs::write(&job_path, text).map_err(|e| e.to_string()));
    if let Err(e) = written {
        return WorkerEnd::Crashed(format!("can't save the job to {}: {e}", job_path.display()));
    }
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => return WorkerEnd::Crashed(format!("can't find reco-gui: {e}")),
    };

    let mut command = Command::new(exe);
    command
        .arg(WORKER_ARG)
        .arg(&job_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => {
            let _ = std::fs::remove_file(&job_path);
            return WorkerEnd::Crashed(format!("can't start the export worker: {e}"));
        }
    };
    log::info!("Export worker started (pid {})", child.id());

    let done = Arc::new(AtomicBool::new(false));
    let end = std::thread::scope(|scope| {
        // Pass a cancel on. The input stays open until the worker exits:
        // closing it would cancel too.
        let stdin = child.stdin.take();
        let done_flag = Arc::clone(&done);
        scope.spawn(move || {
            let mut stdin = stdin;
            let mut sent = false;
            while !done_flag.load(Ordering::Relaxed) {
                if !sent && interrupted.load(Ordering::Relaxed) {
                    if let Some(input) = stdin.as_mut() {
                        let _ = writeln!(input, "cancel").and_then(|_| input.flush());
                    }
                    sent = true;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });

        let mut outcome = None;
        if let Some(stdout) = child.stdout.take() {
            for line in std::io::BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                match WorkerMsg::from_line(&line) {
                    Some(WorkerMsg::Status { text }) => report.status(text),
                    Some(WorkerMsg::Total { frames }) => report.total(frames),
                    Some(WorkerMsg::Progress { frames, fps, stage }) => {
                        *last_progress_at.lock().unwrap() = Some(Instant::now());
                        report.progress(frames, fps, &stage);
                    }
                    Some(WorkerMsg::Telemetry { view }) => report.telemetry(view),
                    Some(WorkerMsg::Outcome { outcome: o }) => outcome = Some(o),
                    None => log::debug!("Export worker: {line}"),
                }
            }
        }
        let status = child.wait();
        done.store(true, Ordering::Relaxed);
        match (outcome, status) {
            (Some(o), _) => WorkerEnd::Finished(o),
            (None, Ok(status)) => WorkerEnd::Crashed(match status.code() {
                Some(code) => format!("the export worker exited with code {code:#x}"),
                None => format!("the export worker ended: {status}"),
            }),
            (None, Err(e)) => WorkerEnd::Crashed(format!("lost the export worker: {e}")),
        }
    });
    let _ = std::fs::remove_file(&job_path);
    match &end {
        WorkerEnd::Finished(o) => log::info!("Export worker finished: {o:?}"),
        WorkerEnd::Crashed(why) => log::warn!("Export worker crashed: {why}"),
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::ExportFailure;

    #[test]
    fn messages_round_trip_one_per_line() {
        let msgs = [
            WorkerMsg::Status {
                text: "Opening encoder and decoders...".into(),
            },
            WorkerMsg::Total { frames: 1800 },
            WorkerMsg::Progress {
                frames: 120,
                fps: 82.5,
                stage: "Pass 2 of 2 (rendering): ".into(),
            },
            WorkerMsg::Telemetry {
                view: TelemetryView {
                    fps_avg: 80.0,
                    gpu_name: "MX450".into(),
                    ..Default::default()
                },
            },
            WorkerMsg::Outcome {
                outcome: ExportOutcome::Ok(1800, "D:/out.mp4".into()),
            },
            WorkerMsg::Outcome {
                outcome: ExportOutcome::Failed(ExportFailure {
                    title: "GPU error".into(),
                    body: "lost\ndevice".into(),
                    detail: "GPU: lost device".into(),
                }),
            },
        ];
        for msg in msgs {
            let line = msg.to_line();
            assert!(!line.contains('\n'), "{line}");
            let back = WorkerMsg::from_line(&line).unwrap();
            assert_eq!(back.to_line(), line);
        }
    }

    #[test]
    fn other_output_is_not_a_message() {
        assert!(WorkerMsg::from_line("[h264_qsv @ 0x1] something").is_none());
        assert!(WorkerMsg::from_line("").is_none());
        assert_eq!(
            WorkerMsg::from_line("  {\"kind\":\"total\",\"frames\":5}\r"),
            Some(WorkerMsg::Total { frames: 5 })
        );
    }

    #[test]
    fn a_missing_job_is_reported_as_a_failure() {
        let missing = std::env::temp_dir().join("reco_no_such_export_job.json");
        assert_eq!(run_worker(&missing), 2);
    }
}
