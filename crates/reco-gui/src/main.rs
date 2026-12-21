#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Reco GUI - Slint-based panoramic video stitcher.
//!
//! Opens a Material dark themed window with file pickers for left/right
//! video files and calibration JSON, a GPU-rendered preview panel, and
//! play/pause/seek controls.
//!
//! ## Architecture
//!
//! Slint and reco-core share a single wgpu 28 device. `main()` selects
//! the wgpu 28 backend via `BackendSelector::require_wgpu_28()`, and a
//! `set_rendering_notifier` callback captures Slint's device/queue on
//! `RenderingSetup`. Those handles feed `GpuContext::from_device_queue`,
//! so reco-core renders stitched frames directly into Slint-owned
//! textures with no CPU readback.

mod calibration_check;
mod cuts;
#[cfg(feature = "autocam")]
mod detections;
mod edit_file;
mod export;
mod export_queue;
mod export_worker;
mod field_masks;
mod game_log;
mod mask_edit;
mod playback;
mod preview;
mod profiles;
mod recording_sync;
#[cfg(feature = "autocam")]
mod review;
mod scoreboard;
mod settings;
mod telemetry_client;
mod toast;
#[cfg(feature = "autocam")]
mod training_frames;

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use reco_calibrate::{LensProfileInfo, ProfileSource};
use reco_control::pose_control::{PoseControl, PoseControlConfig};
use reco_control::{ControlIntent, IntentTranslator, PoseIntent};
use reco_core::calibration::MatchCalibration;
use reco_core::detect::director::ViewportPosition;
use reco_core::wgpu;

use crate::playback::{PlayState, Playback};
use crate::preview::PreviewBridge;
use crate::toast::{Severity, ToastManager};
use reco_core::render::image_adjust::ImageAdjust;
use reco_core::render::seam_match::SeamMatchConfig;

/// wgpu handles captured from Slint's rendering notifier. Populated once
/// on `RenderingSetup`; used to build `PreviewBridge` when files load.
#[derive(Clone)]
struct SharedGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
}

slint::include_modules!();

/// Default preview viewport dimensions (used before the first
/// adaptive resize reads the actual preview container size from Slint).
const PREVIEW_WIDTH_DEFAULT: u32 = 1920;
const PREVIEW_HEIGHT_DEFAULT: u32 = 1080;

/// Tick interval for the playback timer (ms).
///
/// Needs to be much smaller than one frame (33ms at 30fps) so the
/// drift-free scheduler in `Playback::tick` can catch up promptly when
/// a scheduled frame boundary is crossed mid-tick. 2ms gives sub-1%
/// timing error at 30fps and is cheap since the tick is a no-op when
/// no frame advance is due.
const TICK_INTERVAL_MS: i64 = 2;

/// FOV clamp range (degrees), matching CLI preview.
const FOV_MIN: f32 = 20.0;
const FOV_MAX: f32 = 150.0;
const FOV_DEFAULT: f32 = 75.0;

/// Mouse drag sensitivity passed to `PoseControlConfig`. `0.287`
/// deg/px = 0.005 rad/px - matches the pre-migration GUI constant
/// (`MOUSE_SENSITIVITY = 0.005`) and the CLI preview's
/// `drag_deg_per_pixel`.
const DRAG_DEG_PER_PIXEL: f32 = 0.287;

/// Exponential smoothing factor passed to `PoseControlConfig`. `0.25`
/// gives a time constant of ~3-4 ticks at 60Hz render rate - fast
/// enough to track input, soft enough to hide per-pixel jitter.
/// Matches the pre-migration GUI constant `CAMERA_SMOOTHING`.
const POSE_SMOOTHING: f32 = 0.25;

/// How long the seek-slider fraction must stay stable before we
/// actually execute the seek. Debouncing is required because every
/// pixel of drag emits a `changed` event, and each seek forces a
/// NVDEC codec reinit that costs ~50ms. Without debouncing, a drag
/// saturates the GPU with hundreds of pending reinits.
const SEEK_DEBOUNCE_MS: u64 = 120;

/// Save the edit file once trim/cut edits have been idle this long, so a
/// handle drag writes once when it ends instead of on every move.
const EDIT_SAVE_DEBOUNCE: Duration = Duration::from_millis(500);

/// Calibration payload sent from the background worker: the computed
/// match calibration plus the lens profile info each side resolved to,
/// so the GUI can tell the user "we auto-detected GoPro HERO10 Linear 4K"
/// without re-running detection.
struct CalibrationOutput {
    calibration: MatchCalibration,
    confidence: f64,
    total_matches: usize,
    left_lens_profile: Option<LensProfileInfo>,
    right_lens_profile: Option<LensProfileInfo>,
    /// Camera-rig method only: why its held-out checks did not confirm the
    /// fit (`None` when confirmed, and always for the feature method).
    review_note: Option<String>,
    /// Camera-rig method only: the fit could not level the rig, so tilt and
    /// roll were carried over or left at 0 and the user should check them.
    needs_leveling: bool,
}

/// Frame pairs the camera-rig method extracts: one fits, the rest check
/// the fit. 8 confirmed most of our test recordings in 10-20 s.
const DIRECT_CAL_FRAMES: usize = 8;

/// Result sent from the calibration background thread. The error is
/// the typed [`reco_calibrate::video::CalibrateVideosError`] now that
/// it is `Clone + Send + Sync` (plan step 7), so the UI thread can
/// pattern-match specific failure modes (`Cancelled`, `NoFrames`,
/// `Io(...)`, etc.) instead of parsing a stringified message.
type CalibrationResult = Result<CalibrationOutput, reco_calibrate::video::CalibrateVideosError>;

/// Headless dev/test preload hook. When `RECO_AUTOLOAD` is set the GUI loads
/// the given left/right videos and calibration on startup (and optionally
/// starts an export via `RECO_AUTOEXPORT`), so the app can be driven under
/// Xvfb for screenshots and CI smoke tests. Inert when the env var is unset.
#[cfg(feature = "automation")]
struct AutoloadSpec {
    left: Vec<PathBuf>,
    /// Empty for a left-only spec, which loads the rest of the session
    /// from the left video's edit file (as the reload prompt would).
    right: Vec<PathBuf>,
    cal: Option<PathBuf>,
    export: Option<AutoExportSpec>,
}

/// Optional auto-export for [`AutoloadSpec`], from `RECO_AUTOEXPORT`.
#[cfg(feature = "automation")]
struct AutoExportSpec {
    output: PathBuf,
    model: Option<PathBuf>,
    /// Dedicated player model, from `RECO_AUTOEXPORT_PLAYER_MODEL`.
    player_model: Option<PathBuf>,
    /// Small ball model for crop tracking, from `RECO_AUTOEXPORT_CROP_MODEL`.
    crop_model: Option<PathBuf>,
    lookahead_secs: f32,
    /// Total number of exports to run back-to-back in one session, from
    /// `RECO_AUTOEXPORT_REPEAT` (default 1). Used to surface cross-export GPU
    /// resource leaks: VRAM is logged between runs, so a leak shows up as a
    /// figure that never returns to baseline. The output path gets a `_N`
    /// suffix per run so runs don't clobber each other.
    repeats: u32,
}

#[cfg(feature = "automation")]
impl AutoloadSpec {
    /// Parse `RECO_AUTOLOAD="left[;left2,...],right[;right2,...],cal.json"`
    /// (segments within a side separated by `;`), or just `left[;left2]`
    /// to load the rest from its edit file. Returns `None` when unset or
    /// malformed.
    fn from_env() -> Option<Self> {
        let raw = std::env::var("RECO_AUTOLOAD").ok()?;
        let parts: Vec<&str> = raw.split(',').collect();
        if parts.len() != 3 && parts.len() != 1 {
            log::warn!(
                "RECO_AUTOLOAD ignored: expected 'left[;left2],right[;right2],cal.json', got {raw:?}"
            );
            return None;
        }
        let to_paths =
            |s: &str| -> Vec<PathBuf> { s.split(';').map(|p| PathBuf::from(p.trim())).collect() };
        let left = to_paths(parts[0]);
        let (right, cal) = if parts.len() == 3 {
            (to_paths(parts[1]), Some(PathBuf::from(parts[2].trim())))
        } else {
            (Vec::new(), None)
        };
        if left
            .iter()
            .chain(right.iter())
            .any(|p| p.as_os_str().is_empty())
        {
            log::warn!("RECO_AUTOLOAD ignored: empty path component");
            return None;
        }
        let export = std::env::var("RECO_AUTOEXPORT")
            .ok()
            .map(|out| AutoExportSpec {
                output: PathBuf::from(out),
                model: std::env::var("RECO_AUTOEXPORT_MODEL")
                    .ok()
                    .map(PathBuf::from),
                player_model: std::env::var("RECO_AUTOEXPORT_PLAYER_MODEL")
                    .ok()
                    .map(PathBuf::from),
                crop_model: std::env::var("RECO_AUTOEXPORT_CROP_MODEL")
                    .ok()
                    .map(PathBuf::from),
                lookahead_secs: std::env::var("RECO_AUTOEXPORT_LOOKAHEAD")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0.0),
                repeats: std::env::var("RECO_AUTOEXPORT_REPEAT")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(1),
            });
        Some(Self {
            left,
            right,
            cal,
            export,
        })
    }
}

/// Application state shared between Slint callbacks.
struct AppState {
    left_path: Option<PathBuf>,
    right_path: Option<PathBuf>,
    left_input: Option<reco_io::stitch_job::InputPath>,
    right_input: Option<reco_io::stitch_job::InputPath>,
    calibration_path: Option<PathBuf>,
    calibration: Option<MatchCalibration>,
    playback: Playback,
    bridge: Option<PreviewBridge>,
    recording_tx: Option<std::sync::mpsc::SyncSender<RecordingFrame>>,
    recording_thread: Option<std::thread::JoinHandle<()>>,
    recording_path: Option<PathBuf>,
    recording_frames: u64,
    /// Receives calibration results from the background thread.
    cal_rx: Option<std::sync::mpsc::Receiver<CalibrationResult>>,
    /// wgpu handles captured from Slint's rendering notifier. `None`
    /// until the window has completed its first rendering setup.
    shared_gpu: Option<SharedGpu>,
    /// Headless preload/auto-export hook (RECO_AUTOLOAD); `None` in normal use.
    #[cfg(feature = "automation")]
    autoload: Option<AutoloadSpec>,
    /// Repeat-export driver state (RECO_AUTOEXPORT_REPEAT). When `mode` is set,
    /// the export-completion handler re-triggers another export until `done`
    /// reaches `total`, then quits the event loop. Inert otherwise.
    #[cfg(feature = "automation")]
    auto_export_mode: bool,
    /// Total exports to run back-to-back this session.
    #[cfg(feature = "automation")]
    auto_export_total: u32,
    /// Exports completed so far (the next run is `done + 1`).
    #[cfg(feature = "automation")]
    auto_export_done: u32,
    /// Base output path for repeat exports; each run appends `_N` before the
    /// extension so successive runs do not overwrite each other.
    #[cfg(feature = "automation")]
    auto_export_base: Option<PathBuf>,
    /// Unified pose state machine (target + current + smoothing +
    /// coverage clamping). Replaces the earlier hand-rolled
    /// `yaw/pitch/target_*` fields; all input events (drag, wheel,
    /// slider, reset) feed `PoseControl` and the render loop reads
    /// `pose.current_pose()`.
    pose: PoseControl,
    /// Pending debounced seek: (fraction, time the request was made).
    /// The timer tick executes the seek once the fraction has stopped
    /// changing for `SEEK_DEBOUNCE_MS`.
    pending_seek: Option<(f32, Instant)>,
    /// Parts of the clip cut out of the export. Shared with the Slint
    /// cut callbacks through its own `Rc<RefCell>` so the timeline's
    /// hit-test (evaluated during rendering) never contends with a
    /// borrow of the whole `AppState`.
    cuts: Rc<RefCell<cuts::CutList>>,
    /// Frame index seen on the previous playback tick, so playback can
    /// tell it ran into a cut (and jump past it) from a scrub into one.
    last_play_frame: Option<u64>,
    /// The per-match edit file (`<left>_edit.json`) for the loaded inputs.
    edit: EditState,
    /// Last time we pushed a rendered frame to Slint. Used to cap the
    /// smoothing-driven render rate.
    last_render_at: Option<Instant>,
    /// Set by control changes (blend width, rig tilt) that don't go
    /// through the camera-smoothing path but still need a re-render.
    /// Cleared by the timer after it renders.
    preview_dirty: bool,
    /// Interrupt flag for a running export. Set to true when the user
    /// clicks Cancel; StitchJob checks it between frames and aborts.
    export_interrupted: Arc<AtomicBool>,
    /// Timestamp of the last time `run_export`'s progress callback
    /// fired. Used by the playback timer to detect when the encoder is
    /// in its post-last-frame finalization phase (av_write_trailer +
    /// index flush can take ~10 seconds) so we can display "Finalizing
    /// output file…" instead of a stale frame count. Shared via Arc so
    /// the worker thread can stamp it without going through
    /// `invoke_from_event_loop`.
    export_last_progress_at: Arc<Mutex<Option<Instant>>>,
    /// Join handle for the export worker. Held so the timer can see
    /// when the export finishes (via try_recv on export_rx).
    export_thread: Option<std::thread::JoinHandle<()>>,
    /// Receives export completion notifications from the worker.
    export_rx: Option<std::sync::mpsc::Receiver<(ExportOutcome, Option<String>)>>,
    /// Exports queued to run later (saved with the GUI settings).
    export_queue: crate::export_queue::ExportQueue,
    /// The queue is running: each finished export starts the next.
    queue_running: bool,
    /// The queued export running now.
    queue_current: Option<u64>,
    /// Stop the queue once the running export ends.
    queue_stop: bool,
    /// Original PlaneLayout values — what auto-calibrate produced. Live
    /// calibration sliders edit relative to this so Reset restores.
    cal_baseline_layout: Option<reco_core::calibration::PlaneLayout>,
    /// Persisted user preferences (recent files, default export
    /// settings, AI model path). Loaded at startup from the reco-io
    /// settings namespace and saved on any change via the convenience
    /// `push_*` methods.
    user_settings: crate::settings::GuiSettings,
    /// Last window size we persisted. Used to debounce resize saves -
    /// we only write to disk when the current size actually differs
    /// from the stored value.
    last_persisted_window_size: Option<(u32, u32)>,
    /// Last time we wrote window-size settings. Combined with the
    /// debounce threshold below to avoid thrashing disk during a
    /// drag-resize (Slint reports a new size every pixel).
    last_window_size_save_at: Option<Instant>,
    /// Baseline camera intrinsics from the last successful calibration.
    /// The Lens fine-tune sliders in the Controls panel edit these; the
    /// Reset Lens button restores them. `None` until auto-calibrate or a
    /// manual match.json load populates them.
    cal_baseline_left_params: Option<reco_core::calibration::CameraParams>,
    cal_baseline_right_params: Option<reco_core::calibration::CameraParams>,
    /// When true, `clamp_targets` pins yaw/pitch to the coverage boundary
    /// via `CoverageBoundary::safe_clamp` so the viewport never shows
    /// black margins. When false, pan/zoom is unrestricted - useful for
    /// calibration debug where the user wants to see beyond the stitched
    /// region. Bound to the Slint `use-constrained-look` checkbox.
    use_constrained_look: bool,
    /// While choosing the export framing: the widest view the export can
    /// show (the planned camera holds one widest zoom that fits the
    /// panorama everywhere), so the preview never frames wider.
    framing_fov_cap: Option<f32>,
    /// While framing with the tilt locked: the held tilt, degrees against
    /// the horizon (as the planned camera holds it).
    framing_tilt_deg: Option<f32>,
    /// When true, the preview shows a single camera through orthographic
    /// projection instead of the stitched panorama.
    lens_preview_active: bool,
    /// Which camera to show in lens preview mode ("left" or "right").
    lens_preview_side: String,
    /// Lens correction amount for the preview (0.0 = raw, 1.0 = full).
    lens_correction_amount: f32,
    /// Session reload offered in the reload dialog, awaiting an answer.
    pending_reload: Option<PendingReload>,
    /// Field masks for the loaded match, sorted by start time; saved in
    /// the edit file. Empty: the calibration's `field_roi` applies.
    field_masks: Vec<reco_core::calibration::FieldRoiChange>,
    /// Ball detections marked "not the ball" in this match (saved in its
    /// edit file).
    not_ball: Vec<edit_file::NotBallEntry>,
    /// Camera review moments checked and found right in this match
    /// (saved in its edit file).
    checked_moments: Vec<edit_file::CheckedMoment>,
    /// The planned camera's framing for the loaded match (saved in the
    /// edit file), set with the preview's "use this view as" buttons.
    camera_framing: edit_file::CameraFraming,
    /// Brightness, contrast and saturation for the loaded match (saved
    /// in the edit file).
    image_adjust: ImageAdjust,
    /// Camera sync per recording for the loaded match (saved in the edit
    /// file); empty: the calibration's sync offset for the whole match.
    recording_sync: Vec<edit_file::RecordingSync>,
    /// Auto sync running in the background: its result and cancel flag.
    sync_job: Option<recording_sync::SyncJob>,
    /// The game log imported from the phone app (saved in the edit file).
    game_log: Option<game_log::GameLogEntry>,
    /// Tone search for a game log being imported.
    game_log_job: Option<game_log::ScanJob>,
    /// What the preview's scoreboard image shows (to redraw only on change).
    sb_preview_key: Option<String>,
    /// The user chose what to do with unsaved calibration changes; the
    /// next export start goes ahead without asking.
    cal_export_ok: bool,
    /// The chosen export profile as saved, to show "(modified)" when the
    /// panel differs from it.
    profile_base: Option<profiles::ExportProfile>,
    /// The export panel was filled from the saved settings this session;
    /// later opens keep it as the user left it.
    export_panel_seeded: bool,
    /// The field mask being edited in the mask editor.
    mask_editor: Option<MaskEditor>,
    /// Frames for the mask editor, being decoded.
    mask_frames_rx: Option<std::sync::mpsc::Receiver<MaskFrames>>,
    /// Index of the mask the preview overlay shows, to redraw it only
    /// when playback crosses a mask change.
    shown_mask: Option<usize>,
    toasts: ToastManager,
    telemetry: Option<telemetry_client::TelemetryClient>,
    /// Render (yaw, pitch) of the last preview frame, for overlays.
    last_render_pose: Option<(f32, f32)>,
    /// The AI camera review, while open.
    #[cfg(feature = "autocam")]
    review: Option<review::ReviewData>,
    /// The review being built in the background.
    #[cfg(feature = "autocam")]
    review_pending: ReviewSlot,
    /// When to re-plan the open review after a setting changes.
    #[cfg(feature = "autocam")]
    review_watch: review::RebuildWatch,
    /// When the review's settings were last compared.
    #[cfg(feature = "autocam")]
    review_watch_at: Option<Instant>,
    /// The review's boxes as last drawn, for hover tips.
    #[cfg(feature = "autocam")]
    review_boxes: Vec<review::OverlayBox>,
    /// The ball picked in the review, to mark "not the ball" or unmark.
    #[cfg(feature = "autocam")]
    review_selected: Option<review::BallPick>,
    /// The review shows the planned camera's view.
    review_camera_view: bool,
    /// What the review changed, to restore on closing: the pose and the
    /// constrained look.
    review_restore: Option<(ViewportPosition, bool)>,
    /// Frames flagged as training images (saved with the match).
    training_flags: Vec<edit_file::TrainingFlag>,
    /// Where the mouse is over the review picture (0..1), for flagging
    /// the ball under it.
    review_hover: Option<(f32, f32)>,
    /// Set to stop the running training-frame export.
    training_export_cancel: Option<Arc<AtomicBool>>,
    /// The detection cache and model files the last review was built
    /// with, for the training-frame export.
    #[cfg(feature = "autocam")]
    review_source: Option<(Option<PathBuf>, Vec<training_frames::ModelFile>)>,
}

/// A review built on a worker thread, waiting for the UI to take it.
#[cfg(feature = "autocam")]
type ReviewSlot = std::sync::Arc<std::sync::Mutex<Option<Result<review::ReviewData, String>>>>;

/// Runtime AI capability summary.
///
/// Calls `reco_detect::probe_execution_providers()` to discover which
/// ONNX Runtime execution providers actually load on this machine,
/// not just which were compiled in. Replaces the old compile-time
/// `cfg!()` summary that lied when a feature was baked in but the
/// runtime libraries were missing.
///
/// Returns `(status_text, any_detector_available)`.
fn ai_capability_summary() -> (String, bool) {
    #[cfg(not(feature = "autocam"))]
    return ("AI: disabled (build without autocam feature)".into(), false);

    #[cfg(feature = "autocam")]
    {
        let probe = reco_detect::probe_execution_providers();
        if !probe.is_available() {
            return (
                format!(
                    "AI: unavailable ({})",
                    probe
                        .errors
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "no execution providers loaded".into())
                ),
                false,
            );
        }
        if probe.can_run_on_gpu_frames {
            (
                format!(
                    "AI: {} (hardware decode + inference)",
                    probe.providers.join(", ")
                ),
                true,
            )
        } else {
            (
                format!(
                    "AI: {} (CPU path - works for file export, not live GPU decode)",
                    probe.best_provider()
                ),
                true,
            )
        }
    }
}

use crate::export::ExportOutcome;

fn build_bug_report(state: &AppState, app_weak: &slint::Weak<RecoApp>) -> String {
    let gpu = state
        .bridge
        .as_ref()
        .map(|b| {
            let g = b.renderer().gpu();
            format!("{} ({:?})", g.gpu_name(), g.backend_name())
        })
        .unwrap_or_else(|| "no GPU context".into());

    let version = format!(
        "v{}{}",
        env!("CARGO_PKG_VERSION"),
        option_env!("GIT_HASH")
            .filter(|h| !h.is_empty())
            .map(|h| format!(" ({h})"))
            .unwrap_or_default()
    );

    let os = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
    let (ai_status, _) = ai_capability_summary();

    let mut report = format!(
        "## Environment\n\
         - Reco {version}\n\
         - OS: {os}\n\
         - GPU: {gpu}\n\
         - {ai_status}\n"
    );

    // Telemetry snapshot if available
    if let Some(app) = app_weak.upgrade() {
        let fps_avg = app.get_telem_fps_avg();
        let fps_recent = app.get_telem_fps_recent();
        let total_ms = app.get_telem_total_ms();
        let bottleneck = app.get_telem_bottleneck().to_string();
        if fps_avg > 0.0 || total_ms > 0.0 {
            report.push_str(&format!(
                "\n## Performance\n\
                 - FPS: {fps_avg:.0} avg / {fps_recent:.0} recent\n\
                 - Frame time: {total_ms:.1} ms\n"
            ));
            if !bottleneck.is_empty() {
                report.push_str(&format!("- Bottleneck: {bottleneck}\n"));
            }
        }

        let cal_confidence = app.get_telem_cal_confidence();
        let cal_matches = app.get_telem_cal_matches();
        if cal_matches > 0 {
            let reproj = app.get_telem_cal_reproj_err();
            report.push_str(&format!(
                "\n## Calibration\n\
                 - Confidence: {:.0}%\n\
                 - Matches: {cal_matches}\n\
                 - Reprojection error: {reproj:.4}\n",
                cal_confidence * 100.0
            ));
        }
    }

    // Redact file paths
    if let Some(cal) = &state.calibration_path {
        let name = cal.file_name().unwrap_or_default().to_string_lossy();
        report.push_str(&format!("\n## Files\n- Calibration: {name}\n"));
    }

    if let Some(log_path) = log_file_path()
        && let Ok(contents) = std::fs::read_to_string(&log_path)
    {
        let lines: Vec<&str> = contents.lines().collect();
        let tail = if lines.len() > 200 {
            &lines[lines.len() - 200..]
        } else {
            &lines
        };
        report.push_str("\n## Log (last 200 lines)\n```\n");
        for line in tail {
            report.push_str(line);
            report.push('\n');
        }
        report.push_str("```\n");
    }

    report
}

struct RecordingFrame {
    data: Vec<u8>,
    width: u32,
    height: u32,
    pts_us: i64,
}

impl AppState {
    fn new() -> Self {
        Self {
            left_path: None,
            right_path: None,
            left_input: None,
            right_input: None,
            calibration_path: None,
            calibration: None,
            playback: Playback::new(),
            bridge: None,
            recording_tx: None,
            recording_thread: None,
            recording_path: None,
            recording_frames: 0,
            cal_rx: None,
            shared_gpu: None,
            #[cfg(feature = "automation")]
            autoload: AutoloadSpec::from_env(),
            #[cfg(feature = "automation")]
            auto_export_mode: false,
            #[cfg(feature = "automation")]
            auto_export_total: 0,
            #[cfg(feature = "automation")]
            auto_export_done: 0,
            #[cfg(feature = "automation")]
            auto_export_base: None,
            pose: PoseControl::new(PoseControlConfig {
                drag_deg_per_pixel: DRAG_DEG_PER_PIXEL,
                smoothing: POSE_SMOOTHING,
                fov_min_degrees: FOV_MIN,
                fov_max_degrees: FOV_MAX,
                // Pre-migration GUI: drag-right -> target_yaw +=,
                // i.e. PTZ-head convention. `invert_drag_x = true`
                // keeps that exact feel.
                invert_drag_x: true,
                rest_pose: ViewportPosition {
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_degrees: Some(FOV_DEFAULT),
                },
                ..PoseControlConfig::default()
            }),
            pending_seek: None,
            cuts: Rc::new(RefCell::new(cuts::CutList::default())),
            last_play_frame: None,
            edit: EditState::default(),
            last_render_at: None,
            preview_dirty: false,
            export_interrupted: Arc::new(AtomicBool::new(false)),
            export_last_progress_at: Arc::new(Mutex::new(None)),
            export_thread: None,
            export_rx: None,
            export_queue: crate::export_queue::ExportQueue::load(),
            queue_running: false,
            queue_current: None,
            queue_stop: false,
            cal_baseline_layout: None,
            user_settings: {
                let mut s = crate::settings::GuiSettings::load();
                if s.telemetry_client_id.is_none() {
                    s.telemetry_client_id = Some(uuid::Uuid::new_v4().to_string());
                    s.save();
                }
                s
            },
            last_persisted_window_size: None,
            last_window_size_save_at: None,
            cal_baseline_left_params: None,
            cal_baseline_right_params: None,
            use_constrained_look: true,
            framing_fov_cap: None,
            framing_tilt_deg: None,
            lens_preview_active: false,
            lens_preview_side: "left".into(),
            lens_correction_amount: 1.0,
            pending_reload: None,
            field_masks: Vec::new(),
            not_ball: Vec::new(),
            checked_moments: Vec::new(),
            camera_framing: edit_file::CameraFraming::default(),
            image_adjust: ImageAdjust::NEUTRAL,
            recording_sync: Vec::new(),
            sync_job: None,
            game_log: None,
            game_log_job: None,
            sb_preview_key: None,
            cal_export_ok: false,
            profile_base: None,
            export_panel_seeded: false,
            mask_editor: None,
            mask_frames_rx: None,
            shown_mask: None,
            toasts: ToastManager::default(),
            telemetry: None,
            last_render_pose: None,
            #[cfg(feature = "autocam")]
            review: None,
            #[cfg(feature = "autocam")]
            review_pending: ReviewSlot::default(),
            #[cfg(feature = "autocam")]
            review_watch: review::RebuildWatch::default(),
            #[cfg(feature = "autocam")]
            review_watch_at: None,
            #[cfg(feature = "autocam")]
            review_boxes: Vec::new(),
            #[cfg(feature = "autocam")]
            review_selected: None,
            review_camera_view: false,
            review_restore: None,
            training_flags: Vec::new(),
            review_hover: None,
            training_export_cancel: None,
            #[cfg(feature = "autocam")]
            review_source: None,
        }
    }

    fn is_exporting(&self) -> bool {
        self.export_thread.is_some()
    }

    fn reset_pipeline(&mut self) {
        self.bridge = None;
        self.playback = Playback::new();
        self.pose = PoseControl::new(PoseControlConfig {
            drag_deg_per_pixel: DRAG_DEG_PER_PIXEL,
            smoothing: POSE_SMOOTHING,
            fov_min_degrees: FOV_MIN,
            fov_max_degrees: FOV_MAX,
            invert_drag_x: true,
            rest_pose: ViewportPosition {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: Some(FOV_DEFAULT),
            },
            ..PoseControlConfig::default()
        });
        self.pending_seek = None;
        self.last_render_at = None;
        self.preview_dirty = false;
    }

    /// Build a PreviewBridge using the captured Slint GPU handles. Fails
    /// if the rendering notifier hasn't populated `shared_gpu` yet.
    fn build_bridge(
        &mut self,
        cal: &MatchCalibration,
        input_w: u32,
        input_h: u32,
    ) -> Result<PreviewBridge, String> {
        let gpu = self
            .shared_gpu
            .as_ref()
            .ok_or("GPU not ready yet (Slint rendering not initialized)")?
            .clone();
        // Save baseline layout so Reset Calibration can restore it.
        self.cal_baseline_layout = Some(cal.layout.clone());
        let mut bridge = PreviewBridge::new(
            gpu.device,
            gpu.queue,
            gpu.adapter_info,
            cal.clone(),
            input_w,
            input_h,
            PREVIEW_WIDTH_DEFAULT,
            PREVIEW_HEIGHT_DEFAULT,
        )
        .map_err(|e| format!("GPU init error: {e}"))?;
        bridge
            .renderer_mut()
            .pipeline_mut()
            .set_seam_match(self.seam_match_config())?;
        bridge
            .renderer_mut()
            .pipeline_mut()
            .set_image_adjust(self.image_adjust())?;
        bridge
            .renderer_mut()
            .pipeline_mut()
            .set_vertical_scale(self.vertical_scale())?;
        Ok(bridge)
    }

    /// Seam color match settings from the user's choice (`None` = off).
    fn seam_match_config(&self) -> Option<SeamMatchConfig> {
        let s = &self.user_settings;
        s.seam_match_enabled.then_some(SeamMatchConfig {
            reach_degrees: s.seam_match_reach,
        })
    }

    /// Turn seam color matching on or off, or change its reach, in the
    /// live preview; saved as the user's setting.
    fn set_seam_match(&mut self, enabled: bool, reach_degrees: f32) {
        self.user_settings.seam_match_enabled = enabled;
        self.user_settings.seam_match_reach = reach_degrees.clamp(1.0, 90.0);
        let config = self.seam_match_config();
        if let Some(bridge) = self.bridge.as_mut()
            && let Err(e) = bridge.renderer_mut().pipeline_mut().set_seam_match(config)
        {
            log::warn!("Seam color match: {e}");
        }
        self.preview_dirty = true;
        self.user_settings.save();
    }

    /// The saved picture height (1 = unchanged), or 1 if the settings
    /// file holds an invalid value.
    fn vertical_scale(&self) -> f32 {
        let scale = self.user_settings.vertical_scale;
        if reco_core::render::renderer::validate_vertical_scale(scale).is_ok() {
            scale
        } else {
            1.0
        }
    }

    /// Change the picture height in the live preview; saved as the
    /// user's setting (applies to every match).
    fn set_vertical_scale(&mut self, scale: f32) {
        let scale = if reco_core::render::renderer::validate_vertical_scale(scale).is_ok() {
            scale
        } else {
            1.0
        };
        self.user_settings.vertical_scale = scale;
        if let Some(bridge) = self.bridge.as_mut()
            && let Err(e) = bridge
                .renderer_mut()
                .pipeline_mut()
                .set_vertical_scale(scale)
        {
            log::warn!("Vertical scale: {e}");
        }
        self.preview_dirty = true;
        self.user_settings.save();
    }

    /// Overall brightness, contrast and saturation from the user's
    /// setting (stored in percent).
    fn image_adjust(&self) -> ImageAdjust {
        self.image_adjust
    }

    /// Set this match's brightness, contrast and saturation in the live
    /// preview (out-of-range values: unchanged). The edit file saves it
    /// when the caller marks the edit dirty.
    fn set_image_adjust(&mut self, adjust: ImageAdjust) {
        let adjust = if adjust.validate().is_ok() {
            adjust
        } else {
            ImageAdjust::NEUTRAL
        };
        self.image_adjust = adjust;
        if let Some(bridge) = self.bridge.as_mut()
            && let Err(e) = bridge
                .renderer_mut()
                .pipeline_mut()
                .set_image_adjust(adjust)
        {
            log::warn!("Image adjustment: {e}");
        }
        self.preview_dirty = true;
    }

    /// Seek playback to `fraction` of the clip. The seam color match
    /// starts afresh there instead of easing from the old scene.
    fn seek_playback(&mut self, fraction: f32) -> Result<(), reco_core::source::SourceError> {
        self.playback.seek(fraction)?;
        if let Some(bridge) = self.bridge.as_ref() {
            bridge.renderer().pipeline().restart_seam_match();
        }
        Ok(())
    }

    /// Apply an edited PlaneLayout to the renderer. `preview_dirty`
    /// triggers a re-render on the next timer tick.
    fn apply_layout(&mut self, layout: reco_core::calibration::PlaneLayout) {
        if let Some(cal) = self.calibration.as_mut() {
            cal.layout = layout.clone();
        }
        if let Some(bridge) = self.bridge.as_mut() {
            bridge.renderer_mut().update_layout(layout);
            self.preview_dirty = true;
        }
        self.clamp_targets();
    }

    /// Write the current (edited) calibration back to disk.
    fn save_calibration(&self) -> Result<(), String> {
        let Some(path) = self.calibration_path.clone() else {
            return Err("No calibration or path to save".into());
        };
        self.save_calibration_to(&path)
    }

    /// Write the current (edited) calibration to `path`.
    fn save_calibration_to(&self, path: &Path) -> Result<(), String> {
        let out = self
            .effective_calibration()
            .ok_or("No calibration to save")?;
        let json = serde_json::to_string_pretty(&out).map_err(|e| format!("serialize: {e}"))?;
        std::fs::write(path, json).map_err(|e| format!("write {}: {e}", path.display()))?;
        log::info!("Saved calibration to {}", path.display());
        Ok(())
    }

    /// The calibration as the preview shows it: what Save writes and what
    /// an export uses.
    fn effective_calibration(&self) -> Option<MatchCalibration> {
        let cal = self.calibration.as_ref()?;
        // `self.calibration` already tracks layout, rig tilt/roll and sync.
        // The per-camera lens intrinsics, seam blend, and lens-correction
        // strength live on the live renderer/AppState (kept off the struct so
        // slider ticks stay cheap), so fold them in before writing - otherwise
        // hand-tuned lens and seam values are silently lost on reload.
        let mut out = cal.clone();
        out.lens_correction_amount = self.lens_correction_amount;
        if let Some(bridge) = self.bridge.as_ref() {
            let pipeline = bridge.renderer().pipeline();
            out.left = pipeline.calibration().left.clone();
            out.right = pipeline.calibration().right.clone();
            out.blend_width = pipeline.viewport().blend_width;
        }
        Some(out)
    }

    /// What differs between the calibration in use and its file, in
    /// words (empty when they match, or there is no file to compare).
    /// Numbers are compared to 6 significant digits: sliders round-trip
    /// values through `f32`.
    fn calibration_changes(&self) -> Vec<String> {
        let (Some(now), Some(path)) = (self.effective_calibration(), &self.calibration_path) else {
            return Vec::new();
        };
        let Ok(saved) = MatchCalibration::from_file(path) else {
            return Vec::new();
        };
        calibration_check::differences(&saved, &now)
    }

    /// Restore PlaneLayout to the values loaded at init (or after auto-cal).
    fn reset_calibration(&mut self) {
        if let Some(layout) = self.cal_baseline_layout.clone() {
            self.apply_layout(layout);
        }
    }

    /// Check if all three files are selected and try to initialize.
    fn try_init(&mut self) -> Result<bool, String> {
        // Open playback from the full InputPath (all concat segments) so the
        // timeline duration spans every file, not just the first. left_path/
        // right_path stay single (first segment) for lens/calibration.
        let (left, right, cal_path) =
            match (&self.left_input, &self.right_input, &self.calibration_path) {
                (Some(l), Some(r), Some(c)) => (l.clone(), r.clone(), c.clone()),
                _ => return Ok(false),
            };

        // Load calibration.
        let cal = MatchCalibration::from_file(&cal_path)
            .map_err(|e| format!("Calibration load error: {e}"))?;

        // Open video source.
        let sync = recording_sync::plan(cal.sync_offset, &self.recording_sync);
        self.playback
            .open(&left, &right, sync)
            .map_err(|e| format!("Video open error: {e}"))?;

        let (input_w, input_h) = self
            .playback
            .input_dimensions()
            .ok_or("No input dimensions")?;

        let bridge = self.build_bridge(&cal, input_w, input_h)?;

        self.calibration = Some(cal);
        self.bridge = Some(bridge);
        Ok(true)
    }

    /// Initialize preview from a calibration result (no file needed).
    fn init_with_calibration(&mut self, cal: MatchCalibration) -> Result<bool, String> {
        let (left, right) = match (&self.left_input, &self.right_input) {
            (Some(l), Some(r)) => (l.clone(), r.clone()),
            _ => return Err("Both video inputs required".into()),
        };

        let sync = recording_sync::plan(cal.sync_offset, &self.recording_sync);
        self.playback
            .open(&left, &right, sync)
            .map_err(|e| format!("Video open error: {e}"))?;

        let (input_w, input_h) = self
            .playback
            .input_dimensions()
            .ok_or("No input dimensions")?;

        let bridge = self.build_bridge(&cal, input_w, input_h)?;

        self.calibration = Some(cal);
        self.bridge = Some(bridge);
        Ok(true)
    }

    /// Tear down the live pipeline so the preview stops rendering the
    /// stale source after a calibration failure or an in-place file
    /// swap. Keeps the user-picked paths on `AppState` so the user can
    /// fix and retry, but drops the bridge + playback + calibration.
    fn unload_pipeline(&mut self) {
        self.stop_recording();
        self.reset_pipeline();
        self.cal_baseline_layout = None;
        self.cal_baseline_left_params = None;
        self.cal_baseline_right_params = None;
    }

    fn start_recording(&mut self, codec: &str, quality: &str) -> Result<PathBuf, String> {
        let bridge = self.bridge.as_ref().ok_or("No pipeline")?;
        let (w, h) = bridge.viewport_size();
        let rec_w = w & !3;
        let rec_h = h & !1;
        let fps_r = self.playback.fps_rational();

        let epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let folder = self
            .user_settings
            .recording_folder
            .as_ref()
            .filter(|p| p.is_dir())
            .cloned()
            .or_else(|| {
                self.left_path
                    .as_ref()
                    .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            })
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let folder = std::fs::canonicalize(&folder).unwrap_or(folder);
        let path = folder.join(format!("reco_recording_{epoch}.mp4"));

        let (encoder, enc_name) = reco_io::adapters::create_encoder(
            &path, rec_w, rec_h, fps_r, codec, quality, None, None, None,
        )
        .map_err(|e| format!("Failed to start recording: {e}"))?;

        log::info!(
            "Recording started: {} ({enc_name}, {codec}/{quality})",
            path.display()
        );

        // Spawn encoder thread with bounded channel (4 frames deep).
        // The UI thread sends NV12 data without blocking on FFmpeg.
        let (tx, rx) = std::sync::mpsc::sync_channel::<RecordingFrame>(4);
        let handle = std::thread::spawn(move || {
            let mut encoder: Box<dyn reco_core::encoder::Encoder + Send> = Box::new(encoder);
            while let Ok(frame) = rx.recv() {
                let _ = encoder.submit(reco_core::encoder::OutputFrame {
                    data: &frame.data,
                    width: frame.width,
                    height: frame.height,
                    format: reco_core::encoder::PixelFormat::Nv12,
                    pts_us: frame.pts_us,
                });
            }
            let _ = encoder.finish();
        });

        self.recording_tx = Some(tx);
        self.recording_thread = Some(handle);
        self.recording_path = Some(path.clone());
        self.recording_frames = 0;
        Ok(path)
    }

    fn stop_recording(&mut self) -> Option<(PathBuf, u64)> {
        // Drop the sender to signal the encoder thread to finish.
        self.recording_tx = None;
        if let Some(handle) = self.recording_thread.take() {
            let _ = handle.join();
        }
        let path = self.recording_path.take()?;
        let frames = self.recording_frames;
        self.recording_frames = 0;
        log::info!("Recording stopped: {frames} frames to {}", path.display());
        Some((path, frames))
    }

    fn is_recording(&self) -> bool {
        self.recording_tx.is_some()
    }

    /// Render the current frame. With zero-copy texture sharing, the
    /// same path works for both playback ticks and seek/step — no more
    /// sync vs async distinction.
    fn render_current(&mut self) -> Option<slint::Image> {
        let frame = self.playback.current_frame()?;
        let bridge = self.bridge.as_ref()?;

        let left = frame.left.as_planes();
        let right = frame.right.as_planes();

        // Lens preview mode: render single camera flat
        if self.lens_preview_active {
            let bridge = self.bridge.as_mut()?;
            let cal = bridge.renderer().pipeline().calibration();
            let (planes, params) = if self.lens_preview_side == "right" {
                (&right, cal.right.clone())
            } else {
                (&left, cal.left.clone())
            };
            return match bridge.render_lens_preview(planes, &params, self.lens_correction_amount) {
                Ok(img) => Some(img),
                Err(e) => {
                    log::error!("Lens preview error: {e}");
                    None
                }
            };
        }

        let rig_tilt = bridge.renderer().pipeline().viewport().rig_tilt;
        let mut pose = self.pose.render_pose(rig_tilt);
        // Reviewing through the planned camera: render what the export
        // rendered (its pose and zoom) at the playhead.
        #[cfg(feature = "autocam")]
        if let Some(cam) = self.review_camera_pose() {
            let bridge = self.bridge.as_mut()?;
            let (yaw, pitch) = bridge
                .renderer()
                .pipeline()
                .render_pose_for(cam.yaw, cam.pitch);
            if let Some(fov) = cam.fov_degrees {
                bridge.renderer_mut().pipeline_mut().set_fov(fov);
            }
            pose.yaw = yaw;
            pose.pitch = pitch;
        }
        self.last_render_pose = Some((pose.yaw, pose.pitch));
        let bridge = self.bridge.as_ref()?;

        let recording = self.is_recording();
        if recording {
            let bridge = self.bridge.as_mut().unwrap();
            let (w, h) = bridge.viewport_size();
            let (num, den) = self.playback.fps_rational();
            let fps = f64::from(num) / f64::from(den.max(1));

            // NV12 readback for the encoder on every frame. This is the
            // only stitch render per frame - no separate display render.
            match bridge
                .renderer_mut()
                .render_and_readback_nv12(&left, &right, pose.yaw, pose.pitch)
            {
                Ok(Some(nv12)) => {
                    if let Some(tx) = self.recording_tx.as_ref() {
                        let pts = (self.recording_frames as f64 / fps * 1_000_000.0) as i64;
                        let _ = tx.try_send(RecordingFrame {
                            data: nv12.to_vec(),
                            width: w & !3,
                            height: h & !1,
                            pts_us: pts,
                        });
                    }
                    self.recording_frames += 1;
                }
                Ok(None) => {
                    self.recording_frames += 1;
                }
                Err(e) => log::error!("NV12 readback error: {e}"),
            }

            // Display preview at reduced rate (every 5th frame).
            // The display render is cheap compared to the NV12 readback
            // but we skip most frames to keep encoding smooth.
            if self.recording_frames.is_multiple_of(5) {
                let bridge = self.bridge.as_ref().unwrap();
                match bridge.render_frame(&left, &right, pose.yaw, pose.pitch) {
                    Ok(img) => return Some(img),
                    Err(e) => log::error!("Preview render error: {e}"),
                }
            }
            None
        } else {
            match bridge.render_frame(&left, &right, pose.yaw, pose.pitch) {
                Ok(img) => Some(img),
                Err(e) => {
                    log::error!("Render error: {e}");
                    None
                }
            }
        }
    }

    /// Apply a pixel-space pan delta. Feeds `PoseControl::apply_drag`
    /// then runs the coverage clamp so the resulting target stays
    /// inside the no-black region.
    fn apply_pan(&mut self, dx_px: f32, dy_px: f32) {
        self.pose.apply_drag(dx_px, dy_px);
        self.clamp_targets();
        // Flag dirty so the playback timer requests redraws until the
        // smoothing lerp settles. Without this, when paused, the lerp
        // after the mouse is released is never run (timer sees nothing
        // to do and stops nudging Slint), so pan motion snaps/stalls.
        self.preview_dirty = true;
    }

    /// Apply a FOV delta (degrees). Clamps the target; tick handles smoothing.
    fn apply_zoom(&mut self, delta_deg: f32) {
        IntentTranslator::new(&mut self.pose)
            .dispatch(ControlIntent::Pose(PoseIntent::DeltaFovDeg(delta_deg)));
        self.clamp_targets();
        self.preview_dirty = true;
    }

    /// Set FOV absolute (from the slider). Updates target; tick applies it.
    fn set_fov(&mut self, fov_deg: f32) {
        IntentTranslator::new(&mut self.pose)
            .dispatch(ControlIntent::Pose(PoseIntent::SetFovDeg(fov_deg)));
        self.clamp_targets();
        self.preview_dirty = true;
    }

    /// Advance the PoseControl one smoothing step and push the
    /// resulting FOV back to the renderer pipeline. Returns `true`
    /// when the pose changed measurably (caller uses this to decide
    /// whether to re-render).
    fn smooth_camera(&mut self) -> bool {
        let before = self.pose.current_pose();
        self.pose.tick();
        if self.use_constrained_look
            && let Some(bridge) = self.bridge.as_ref()
        {
            let renderer = bridge.renderer();
            let (vw, vh) = bridge.viewport_size();
            let aspect = renderer.pipeline().view_aspect(vw as f32 / vh as f32);
            let rig_tilt = renderer.pipeline().viewport().rig_tilt;
            self.pose
                .clamp_via_coverage(renderer.coverage(), aspect, rig_tilt);
        }
        let after = self.pose.current_pose();

        let yaw_changed = (before.yaw - after.yaw).abs() > f32::EPSILON;
        let pitch_changed = (before.pitch - after.pitch).abs() > f32::EPSILON;
        let fov_changed = before.fov_degrees != after.fov_degrees;

        if fov_changed
            && let Some(fov) = after.fov_degrees
            && let Some(bridge) = self.bridge.as_mut()
        {
            bridge.renderer_mut().pipeline_mut().set_fov(fov);
        }

        yaw_changed || pitch_changed || fov_changed
    }

    /// Set seam blend width. Reasonable range is 0.0 to 0.3.
    fn set_blend_width(&mut self, w: f32) {
        if let Some(bridge) = self.bridge.as_mut() {
            bridge.renderer_mut().set_blend_width(w.clamp(0.0, 0.5));
            self.preview_dirty = true;
        }
    }

    fn set_rig_tilt(&mut self, deg: f32) {
        if let Some(cal) = self.calibration.as_mut() {
            cal.rig_tilt = (deg as f64).to_radians();
        }
        if let Some(bridge) = self.bridge.as_mut() {
            bridge.renderer_mut().set_rig_tilt(deg.to_radians());
            self.preview_dirty = true;
        }
        self.clamp_targets();
    }

    fn set_sync_offset(&mut self, frames: i32) {
        let offset = frames as i64;
        let total = self.playback.total_frames().unwrap_or(u64::MAX) as i64;
        if offset.unsigned_abs() as i64 >= total {
            log::warn!("Sync offset {offset} exceeds video length ({total} frames), ignoring");
            return;
        }
        if let Some(cal) = self.calibration.as_mut() {
            cal.sync_offset = offset;
        }
        if let (Some(left), Some(right)) = (&self.left_input, &self.right_input) {
            let left = left.clone();
            let right = right.clone();
            let sync = recording_sync::plan(offset, &self.recording_sync);
            if let Err(e) = self.playback.open(&left, &right, sync) {
                log::error!("Failed to reopen playback with sync offset {offset}: {e}");
                return;
            }
            log::info!("Sync offset changed to {offset} frames");
            self.preview_dirty = true;
        }
    }

    /// Re-open the playback source from the current chained inputs without
    /// rebuilding the GPU pipeline. Used after a segment reorder: the
    /// calibration and bridge are unchanged, only the decode order differs,
    /// so the next render picks up the new order from the start.
    fn reopen_source(&mut self) {
        // Nothing consumes the source until a preview pipeline exists (e.g.
        // before calibration), so skip the costly decoder open. try_init opens
        // it in the current order once calibration is loaded.
        if self.bridge.is_none() {
            return;
        }
        let offset = self
            .calibration
            .as_ref()
            .map(|c| c.sync_offset)
            .unwrap_or(0);
        if let (Some(left), Some(right)) = (&self.left_input, &self.right_input) {
            let left = left.clone();
            let right = right.clone();
            let sync = recording_sync::plan(offset, &self.recording_sync);
            if let Err(e) = self.playback.open(&left, &right, sync) {
                log::error!("Failed to reopen playback after reorder: {e}");
                return;
            }
            self.preview_dirty = true;
        }
    }

    /// Reopen the preview's source with the current camera sync (after
    /// Auto sync or an edit), keeping the playhead where it was.
    fn apply_recording_sync(&mut self) {
        if self.bridge.is_none() {
            return;
        }
        let frame = self.playback.frame_index();
        let total = self.playback.total_frames().unwrap_or(0);
        self.reopen_source();
        if total > 0
            && frame > 0
            && let Err(e) = self.seek_playback(frame as f32 / total as f32)
        {
            log::warn!("Couldn't return to frame {frame} after a sync change: {e}");
        }
        self.preview_dirty = true;
    }

    fn set_rig_roll(&mut self, deg: f32) {
        if let Some(cal) = self.calibration.as_mut() {
            cal.rig_roll = (deg as f64).to_radians();
        }
        if let Some(bridge) = self.bridge.as_mut() {
            bridge.renderer_mut().set_rig_roll(deg.to_radians());
            self.preview_dirty = true;
        }
        self.clamp_targets();
    }

    /// Reset yaw/pitch/fov targets to the rest pose. Routes through
    /// the translator so the same intent path works for both Slint
    /// callbacks and future remote transports.
    fn reset_view(&mut self) {
        IntentTranslator::new(&mut self.pose).dispatch(ControlIntent::Pose(PoseIntent::Reset));
    }

    /// Clamp the pose through the coverage boundary so pan input
    /// cannot set an unreachable goal. Delegates to
    /// `PoseControl::clamp_via_coverage`.
    /// While framing, the export's zoom limit applies even with the
    /// constrained look off (the export doesn't read that switch).
    fn clamp_targets(&mut self) {
        // Locked tilt: the pitch that renders at that tilt for the yaw
        // (inverse of rig_correction::render_pitch).
        if let Some(tilt) = self.framing_tilt_deg {
            let rig_tilt = self
                .bridge
                .as_ref()
                .map_or(0.0, |b| b.renderer().pipeline().viewport().rig_tilt);
            let yaw = self.pose.target_pose().yaw;
            let pitch = tilt.to_radians() + (yaw.cos() * rig_tilt.tan()).atan();
            IntentTranslator::new(&mut self.pose)
                .dispatch(ControlIntent::Pose(PoseIntent::SetPitchRad(pitch)));
        }
        if self.use_constrained_look
            && let Some(bridge) = self.bridge.as_ref()
        {
            let renderer = bridge.renderer();
            let (vw, vh) = bridge.viewport_size();
            let aspect = renderer.pipeline().view_aspect(vw as f32 / vh as f32);
            let rig_tilt = renderer.pipeline().viewport().rig_tilt;
            self.pose
                .clamp_via_coverage(renderer.coverage(), aspect, rig_tilt);
        }
        if let Some(cap) = self.framing_fov_cap
            && self.pose.target_pose().fov_degrees.is_some_and(|f| f > cap)
        {
            IntentTranslator::new(&mut self.pose)
                .dispatch(ControlIntent::Pose(PoseIntent::SetFovDeg(cap)));
        }
    }

    /// The user's constrained-look choice: the camera review turns the
    /// constrained look off while open and restores this on closing.
    fn constrained_look_choice(&self) -> bool {
        self.review_restore
            .map_or(self.use_constrained_look, |(_, constrained)| constrained)
    }

    /// The widest view the export can show: the planned camera's zoom
    /// cap, the narrowest vertical coverage across the panorama.
    fn export_fov_cap(&self) -> Option<f32> {
        self.bridge
            .as_ref()
            .map(|b| b.renderer().coverage().max_fov_degrees())
    }

    /// The planned camera's pose at the playhead while the review shows
    /// the camera's view: world yaw, pitch and FOV.
    #[cfg(feature = "autocam")]
    fn review_camera_pose(&self) -> Option<ViewportPosition> {
        if !self.review_camera_view {
            return None;
        }
        self.review.as_ref()?.review.camera_at(playhead_secs(self))
    }

    /// Seek by a relative number of seconds (positive = forward).
    fn seek_relative(&mut self, secs: f32) -> Result<(), String> {
        let fps = self.playback.fps();
        let total = self.playback.total_frames().unwrap_or(0).max(1);
        if fps <= 0.0 || total == 0 {
            return Ok(());
        }
        let current = self.playback.frame_index() as i64;
        let delta_frames = (secs as f64 * fps) as i64;
        let target = (current + delta_frames).clamp(0, total as i64 - 1) as u64;
        let fraction = target as f32 / total as f32;
        self.seek_playback(fraction).map_err(|e| format!("{e}"))
    }
}

/// Extract just the filename from a path for display.
/// Seed the Slint lens-tune sliders and their display ranges from a
/// pair of baseline `CameraParams`. Called after auto-calibrate completes
/// and on Reset Lens. Ranges are chosen wide enough for meaningful
/// manual tuning (fx/fy: +/-15%, cx/cy: +/-10% of image dim) but tight
/// enough that the slider granularity is useful.
fn set_lens_sliders(
    app: &RecoApp,
    left: &reco_core::calibration::CameraParams,
    right: &reco_core::calibration::CameraParams,
) {
    // Ranges are computed from the left camera's baseline. In stereo
    // rigs the two lenses are typically matched models, so a single
    // range keeps the UI simpler. If the cameras ever differ materially
    // this can be revisited.
    let f_baseline = left.fx.max(left.fy);
    let fx_span = (f_baseline * 0.15).max(5.0);
    let w = left.width.max(1) as f64;
    let h = left.height.max(1) as f64;
    let cx_span = (w * 0.10).max(5.0);
    let cy_span = (h * 0.10).max(5.0);

    app.set_lens_fx_min((left.fx - fx_span) as f32);
    app.set_lens_fx_max((left.fx + fx_span) as f32);
    app.set_lens_fy_min((left.fy - fx_span) as f32);
    app.set_lens_fy_max((left.fy + fx_span) as f32);
    app.set_lens_cx_min((left.cx - cx_span) as f32);
    app.set_lens_cx_max((left.cx + cx_span) as f32);
    app.set_lens_cy_min((left.cy - cy_span) as f32);
    app.set_lens_cy_max((left.cy + cy_span) as f32);
    app.set_lens_k_range(0.3);

    app.set_lens_left_fx(left.fx as f32);
    app.set_lens_left_fy(left.fy as f32);
    app.set_lens_left_cx(left.cx as f32);
    app.set_lens_left_cy(left.cy as f32);
    app.set_lens_left_k1(left.d[0] as f32);
    app.set_lens_left_k2(left.d[1] as f32);
    app.set_lens_left_k3(left.d[2] as f32);
    app.set_lens_left_k4(left.d[3] as f32);

    app.set_lens_right_fx(right.fx as f32);
    app.set_lens_right_fy(right.fy as f32);
    app.set_lens_right_cx(right.cx as f32);
    app.set_lens_right_cy(right.cy as f32);
    app.set_lens_right_k1(right.d[0] as f32);
    app.set_lens_right_k2(right.d[1] as f32);
    app.set_lens_right_k3(right.d[2] as f32);
    app.set_lens_right_k4(right.d[3] as f32);
}

/// Human-readable description of how a lens profile was resolved.
fn profile_source_label(info: &LensProfileInfo) -> &'static str {
    match info.source {
        ProfileSource::AutoDetected => "Auto-detected",
        ProfileSource::Database => "Database match",
        ProfileSource::File(_) => "File",
        ProfileSource::Fallback => "Fallback",
    }
}

/// Populate the Slint lens-profile properties from calibration output.
///
/// Stamps the detected camera/lens/source for left and right, plus the
/// count of alternate profiles in the embedded database that match the
/// current video resolution (`in_w` x `in_h`). The candidate count lets
/// the user tell at a glance whether they could reasonably override the
/// auto-detected profile - zero means the picker has nothing new to offer.
fn set_lens_profile_props(
    app: &RecoApp,
    left: Option<LensProfileInfo>,
    right: Option<LensProfileInfo>,
    in_w: u32,
    in_h: u32,
) {
    if let Some(info) = &left {
        app.set_lens_left_camera(info.camera.clone().into());
        app.set_lens_left_lens(info.lens.clone().into());
        app.set_lens_left_source(profile_source_label(info).into());
    } else {
        app.set_lens_left_camera("Unknown".into());
        app.set_lens_left_lens("".into());
        app.set_lens_left_source("Not detected".into());
    }
    if let Some(info) = &right {
        app.set_lens_right_camera(info.camera.clone().into());
        app.set_lens_right_lens(info.lens.clone().into());
        app.set_lens_right_source(profile_source_label(info).into());
    } else {
        app.set_lens_right_camera("Unknown".into());
        app.set_lens_right_lens("".into());
        app.set_lens_right_source("Not detected".into());
    }

    // Count candidate profiles for the current resolution so the user
    // sees whether alternates exist. Loading the embedded database is
    // O(1) after the first call (static OnceCell inside reco-calibrate).
    let candidates = if in_w > 0 && in_h > 0 {
        let db = reco_calibrate::lens_database::LensDatabase::load_embedded();
        db.candidates(in_w, in_h).len() as i32
    } else {
        0
    };
    app.set_lens_candidates_count(candidates);
    app.set_lens_info_available(left.is_some() || right.is_some());
}

fn format_time(frame: u64, fps: f64) -> String {
    if fps <= 0.0 {
        return "0:00".into();
    }
    let total_secs = (frame as f64 / fps) as u64;
    let m = total_secs / 60;
    let s = total_secs % 60;
    format!("{m}:{s:02}")
}

fn sync_frame_display(app: &RecoApp, frame: u64, total: u64, fps: f64) {
    app.set_current_frame(frame as i32);
    app.set_total_frames(total as i32);
    app.set_current_time_text(format_time(frame, fps).into());
    app.set_total_time_text(format_time(total, fps).into());
}

fn display_name(path: &std::path::Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

/// Push the current MRU lists into the Slint properties that back the
/// Recent-files dialog. Called at startup and after every file pick.
fn sync_recent_paths(settings: &settings::GuiSettings, app: &RecoApp) {
    fn to_model(paths: &[std::path::PathBuf]) -> slint::ModelRc<RecentFile> {
        let v: Vec<RecentFile> = paths
            .iter()
            .map(|p| RecentFile {
                name: p
                    .file_name()
                    .map_or_else(|| p.to_string_lossy(), |n| n.to_string_lossy())
                    .as_ref()
                    .into(),
                folder: p
                    .parent()
                    .map(|d| d.to_string_lossy().into_owned())
                    .unwrap_or_default()
                    .into(),
                path: p.to_string_lossy().as_ref().into(),
            })
            .collect();
        slint::ModelRc::new(slint::VecModel::from(v))
    }
    app.set_recent_left_paths(to_model(settings.recent_left.entries()));
    app.set_recent_right_paths(to_model(settings.recent_right.entries()));
    app.set_recent_calibration_paths(to_model(settings.recent_calibration.entries()));
}

/// Push the per-side segment filenames into the Slint left/right-segments
/// models so the Files panel shows what was imported.
fn sync_segments(state: &AppState, app: &RecoApp) {
    fn input_to_names(input: &Option<reco_io::stitch_job::InputPath>) -> Vec<slint::SharedString> {
        match input {
            Some(reco_io::stitch_job::InputPath::Single(p)) => {
                vec![display_name(p).into()]
            }
            Some(reco_io::stitch_job::InputPath::Chained(ps)) => {
                ps.iter().map(|p| display_name(p).into()).collect()
            }
            None => vec![],
        }
    }
    app.set_left_segments(slint::ModelRc::new(slint::VecModel::from(input_to_names(
        &state.left_input,
    ))));
    app.set_right_segments(slint::ModelRc::new(slint::VecModel::from(input_to_names(
        &state.right_input,
    ))));
}

/// `m:ss` / `h:mm:ss` for a time in seconds.
fn format_clock(secs: f64) -> String {
    let t = secs.max(0.0) as u64;
    if t >= 3600 {
        format!("{}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60)
    } else {
        format!("{}:{:02}", t / 60, t % 60)
    }
}

/// Clip time of the playhead, seconds.
fn playhead_secs(state: &AppState) -> f64 {
    let fps = state.playback.fps();
    if fps > 0.0 {
        state.playback.frame_index() as f64 / fps
    } else {
        0.0
    }
}

/// The field mask in effect at `secs`: the match's masks when it has
/// any (with the mask's index), else the calibration's.
fn effective_roi(
    state: &AppState,
    secs: f64,
) -> Option<(Option<usize>, &reco_core::calibration::FieldRoi)> {
    if let Some((i, roi)) = reco_core::calibration::active_field_roi(&state.field_masks, secs) {
        return Some((Some(i), roi));
    }
    state
        .calibration
        .as_ref()
        .and_then(|c| c.field_roi.as_ref())
        .map(|roi| (None, roi))
}

/// A mask being edited in the mask editor (see [`mask_edit`]).
struct MaskEditor {
    /// Clip time it applies from: the frame it was opened on.
    start_secs: f64,
    /// The mask in effect when the editor opened, if any.
    opened_with: Option<reco_core::calibration::FieldRoi>,
    draft: mask_edit::MaskDraft,
    /// Image width / height, left and right.
    aspect: [f64; 2],
    /// The outline points shown, left and right; updated row by row so
    /// a point being dragged keeps its touch area.
    points: [Rc<slint::VecModel<MaskPoint>>; 2],
    /// Floor corners marked for leveling, in the order clicked (at most 4).
    corners: Vec<(reco_core::calibration::MarkCamera, [f64; 2])>,
    /// The corners shown, left and right (as `points`).
    corner_models: [Rc<slint::VecModel<MaskCorner>>; 2],
}

/// Most floor corners leveling uses.
const LEVEL_CORNERS: usize = 4;

/// The `i`-th corner on one camera's image, as an index into
/// [`MaskEditor::corners`].
fn corner_index(
    ed: &MaskEditor,
    cam: reco_core::calibration::MarkCamera,
    i: usize,
) -> Option<usize> {
    ed.corners
        .iter()
        .enumerate()
        .filter(|(_, (c, _))| *c == cam)
        .nth(i)
        .map(|(k, _)| k)
}

/// The two cameras' frames for the mask editor, decoded off the UI
/// thread: RGB and its size, or why it failed.
type MaskFrames = [Result<slint::SharedPixelBuffer<slint::Rgb8Pixel>, String>; 2];

fn mask_camera(left: bool) -> reco_core::calibration::MarkCamera {
    if left {
        reco_core::calibration::MarkCamera::Left
    } else {
        reco_core::calibration::MarkCamera::Right
    }
}

/// Decode one camera's frame as RGB for the mask editor.
fn mask_frame(
    located: Option<(PathBuf, u64)>,
) -> Result<slint::SharedPixelBuffer<slint::Rgb8Pixel>, String> {
    let (video, idx) = located.ok_or("can't find the frame at the playhead")?;
    let frames = reco_io::ffmpeg::calibration_io::extract_frames(&video, &[idx])
        .map_err(|e| format!("{}: {e}", video.display()))?;
    let yuv = frames
        .first()
        .ok_or_else(|| format!("no frame decoded from {}", video.display()))?;
    let (w, h) = (yuv.width as usize, yuv.height as usize);
    let uv_w = w / 2;
    let mut buf = slint::SharedPixelBuffer::<slint::Rgb8Pixel>::new(yuv.width, yuv.height);
    let px = buf.make_mut_slice();
    for row in 0..h {
        for col in 0..w {
            let yi = row * w + col;
            let uvi = (row / 2) * uv_w + (col / 2);
            let y = f32::from(yuv.y[yi]);
            let u = f32::from(yuv.u[uvi]) - 128.0;
            let v = f32::from(yuv.v[uvi]) - 128.0;
            px[yi] = slint::Rgb8Pixel {
                r: (y + 1.402 * v).clamp(0.0, 255.0) as u8,
                g: (y - 0.344 * u - 0.714 * v).clamp(0.0, 255.0) as u8,
                b: (y + 1.772 * u).clamp(0.0, 255.0) as u8,
            };
        }
    }
    Ok(buf)
}

/// The frames are decoded: open the editor on them.
fn show_mask_editor(s: &mut AppState, app: &RecoApp, frames: MaskFrames) {
    app.set_mask_loading(false);
    if s.mask_editor.is_none() {
        return;
    }
    let errors: Vec<&String> = frames.iter().filter_map(|f| f.as_ref().err()).collect();
    if errors.len() == 2 {
        log::warn!("Mask editor: no frames ({errors:?})");
        s.mask_editor = None;
        s.toasts.push(
            Severity::Error,
            "Can't open the mask editor",
            format!(
                "The frames at the playhead could not be read: {}",
                errors[0]
            ),
        );
        crate::toast::sync_to_ui(&s.toasts, app);
        return;
    }
    for e in &errors {
        log::warn!("Mask editor: {e}");
    }
    let [left, right] = frames;
    let image = |f: Result<slint::SharedPixelBuffer<slint::Rgb8Pixel>, String>| match f {
        Ok(buf) => {
            let aspect = f64::from(buf.width()) / f64::from(buf.height().max(1));
            (slint::Image::from_rgb8(buf), aspect)
        }
        Err(_) => (slint::Image::default(), 16.0 / 9.0),
    };
    let (li, la) = image(left);
    let (ri, ra) = image(right);
    let Some(ed) = s.mask_editor.as_mut() else {
        return;
    };
    ed.aspect = [la, ra];
    app.set_mask_left_image(li);
    app.set_mask_right_image(ri);
    app.set_mask_left_aspect(la as f32);
    app.set_mask_right_aspect(ra as f32);
    app.set_mask_left_points(ed.points[0].clone().into());
    app.set_mask_right_points(ed.points[1].clone().into());
    app.set_mask_left_corners(ed.corner_models[0].clone().into());
    app.set_mask_right_corners(ed.corner_models[1].clone().into());
    app.set_mask_level_mode(false);
    app.set_mask_level_text("".into());
    app.set_mask_level_available(s.calibration.as_ref().is_some_and(|c| c.rig.is_some()));
    app.set_mask_hoop_mode(false);
    app.set_mask_title(format!("Field mask from {}", format_clock(ed.start_secs)).into());
    sync_mask_editor(ed, app);
    app.set_mask_editor_open(true);
}

/// Show the mask being edited.
fn sync_mask_editor(ed: &MaskEditor, app: &RecoApp) {
    use slint::Model;
    for (i, left) in [(0usize, true), (1, false)] {
        let cam = mask_camera(left);
        let pts: Vec<MaskPoint> = ed
            .draft
            .points(cam)
            .iter()
            .map(|p| MaskPoint {
                x: p[0] as f32,
                y: p[1] as f32,
            })
            .collect();
        let model = &ed.points[i];
        if model.row_count() == pts.len() {
            for (r, p) in pts.into_iter().enumerate() {
                if model.row_data(r) != Some(p.clone()) {
                    model.set_row_data(r, p);
                }
            }
        } else {
            model.set_vec(pts);
        }
        let outline: slint::SharedString =
            mask_edit::path_commands(ed.draft.points(cam), ed.aspect[i]).into();
        let hoop = ed
            .draft
            .hoop(cam)
            .map_or(MaskHoop::default(), |h| MaskHoop {
                on: true,
                x: h[0] as f32,
                y: h[1] as f32,
            });
        if left {
            app.set_mask_left_outline(outline);
            app.set_mask_left_hoop(hoop);
        } else {
            app.set_mask_right_outline(outline);
            app.set_mask_right_hoop(hoop);
        }
    }
    for (i, left) in [(0usize, true), (1, false)] {
        let cam = mask_camera(left);
        let corners: Vec<MaskCorner> = ed
            .corners
            .iter()
            .enumerate()
            .filter(|(_, (c, _))| *c == cam)
            .map(|(n, (_, p))| MaskCorner {
                x: p[0] as f32,
                y: p[1] as f32,
                n: n as i32 + 1,
            })
            .collect();
        let model = &ed.corner_models[i];
        if model.row_count() == corners.len() {
            for (r, c) in corners.into_iter().enumerate() {
                if model.row_data(r) != Some(c.clone()) {
                    model.set_row_data(r, c);
                }
            }
        } else {
            model.set_vec(corners);
        }
    }
    app.set_mask_can_undo(ed.draft.can_undo());
    app.set_mask_problem(ed.draft.problem().unwrap_or_default().into());
}

fn close_mask_editor(s: &mut AppState, app: &RecoApp) {
    s.mask_editor = None;
    s.mask_frames_rx = None;
    app.set_mask_loading(false);
    app.set_mask_editor_open(false);
    app.set_mask_left_image(slint::Image::default());
    app.set_mask_right_image(slint::Image::default());
}

/// Use `roi` as the match's field mask from `start` on.
fn apply_field_mask(
    s: &mut AppState,
    app: &RecoApp,
    roi: reco_core::calibration::FieldRoi,
    start: f64,
) {
    let point_count = roi.left.len() + roi.right.len();
    let goal_count = roi.goals.len();
    let default = s.calibration.as_ref().and_then(|c| c.field_roi.clone());
    // The first mask also becomes the calibration's default, for later
    // matches with this rig (and the CLI without --field-masks).
    if default.is_none()
        && let Some(cal) = s.calibration.as_mut()
    {
        cal.field_roi = Some(roi.clone());
        if let Err(e) = s.save_calibration() {
            log::error!("Failed to save calibration with ROI: {e}");
        }
    }
    let index = field_masks::set_mask(&mut s.field_masks, start, roi, default.as_ref());
    let count = s.field_masks.len();
    let start_secs = s.field_masks[index].start_secs;
    log::info!(
        "Field mask {} of {count} set from {start_secs:.2}s ({point_count} points, {goal_count} goals marked)",
        index + 1
    );
    s.edit.dirty_since.set(Some(Instant::now()));
    sync_field_masks(s, app);
    let goals = match goal_count {
        0 => "No hoops marked: the AI camera frames the court's far corners.".to_string(),
        1 => "1 hoop marked.".to_string(),
        n => format!("{n} hoops marked."),
    };
    let detail = if count > 1 {
        format!(
            "Applies from {} ({count} masks in this match). {goals} Saved with the match's cuts.",
            format_clock(start_secs)
        )
    } else {
        format!("{point_count} points. {goals} Saved with the match's cuts.")
    };
    s.toasts.push(Severity::Info, "Field mask set", detail);
    crate::toast::sync_to_ui(&s.toasts, app);
}

/// The mask editor's callbacks.
fn mask_editor_callbacks(app: &RecoApp, state: &Rc<RefCell<AppState>>) {
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_mask_edit_open(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        if s.mask_frames_rx.is_some() {
            return;
        }
        let (Some(left), Some(right)) = (s.left_input.clone(), s.right_input.clone()) else {
            s.toasts.push(
                Severity::Error,
                "Can't edit the mask",
                "Load the left and right videos first.",
            );
            crate::toast::sync_to_ui(&s.toasts, &app);
            return;
        };
        // The frame under the playhead, from the right file of a split
        // recording and shifted by the sync, as the preview shows it.
        let frame_index = s.playback.frame_index();
        let secs = playhead_secs(&s);
        let sync = recording_sync::plan(
            s.calibration.as_ref().map(|c| c.sync_offset).unwrap_or(0),
            &s.recording_sync,
        );
        let opened_with = effective_roi(&s, secs).map(|(_, roi)| roi.clone());
        s.mask_editor = Some(MaskEditor {
            start_secs: secs,
            draft: mask_edit::MaskDraft::new(opened_with.clone().unwrap_or_default()),
            opened_with,
            aspect: [16.0 / 9.0; 2],
            points: [
                Rc::new(slint::VecModel::default()),
                Rc::new(slint::VecModel::default()),
            ],
            corners: Vec::new(),
            corner_models: [
                Rc::new(slint::VecModel::default()),
                Rc::new(slint::VecModel::default()),
            ],
        });
        let (tx, rx) = std::sync::mpsc::channel();
        s.mask_frames_rx = Some(rx);
        app.set_mask_loading(true);
        log::info!("Mask editor: opening at {secs:.2}s (frame {frame_index})");
        std::thread::spawn(move || {
            let frames_in = |p: &Path| {
                reco_io::ffmpeg::calibration_io::probe_video(p)
                    .ok()
                    .map(|v| v.total_frames)
            };
            let frame = |input: &reco_io::stitch_job::InputPath, left: bool| {
                mask_frame(field_masks::locate_frame(
                    input,
                    field_masks::camera_frame(frame_index, &sync, left),
                    frames_in,
                ))
            };
            let _ = tx.send([frame(&left, true), frame(&right, false)]);
        });
    });

    // Every edit: change the draft, then show it.
    let edit = {
        let app_weak = app.as_weak();
        let state_ref = Rc::clone(state);
        move |f: &dyn Fn(&mut MaskEditor, &RecoApp)| {
            let (Some(app), Ok(mut s)) = (app_weak.upgrade(), state_ref.try_borrow_mut()) else {
                return;
            };
            if let Some(ed) = s.mask_editor.as_mut() {
                f(ed, &app);
                sync_mask_editor(ed, &app);
            }
        }
    };
    let index = |i: i32| usize::try_from(i).unwrap_or(usize::MAX);
    app.on_mask_add({
        let edit = edit.clone();
        move |left, x, y| {
            edit(&|ed, app| {
                let (cam, x, y) = (mask_camera(left), f64::from(x), f64::from(y));
                if app.get_mask_level_mode() {
                    if ed.corners.len() < LEVEL_CORNERS {
                        ed.corners.push((cam, [x, y]));
                        app.set_mask_level_text("".into());
                    }
                } else if app.get_mask_hoop_mode() {
                    ed.draft.checkpoint();
                    ed.draft.set_hoop(cam, x, y);
                } else {
                    let aspect = ed.aspect[usize::from(!left)];
                    ed.draft.add_point(cam, x, y, aspect);
                }
            })
        }
    });
    app.on_mask_begin({
        let edit = edit.clone();
        move || edit(&|ed, _| ed.draft.checkpoint())
    });
    app.on_mask_move_point({
        let edit = edit.clone();
        move |left, i, x, y| {
            edit(&|ed, _| {
                ed.draft
                    .move_point(mask_camera(left), index(i), f64::from(x), f64::from(y));
            })
        }
    });
    app.on_mask_remove_point({
        let edit = edit.clone();
        move |left, i| {
            edit(&|ed, _| {
                ed.draft.remove_point(mask_camera(left), index(i));
            })
        }
    });
    app.on_mask_move_hoop({
        let edit = edit.clone();
        move |left, x, y| {
            edit(&|ed, _| {
                ed.draft
                    .set_hoop(mask_camera(left), f64::from(x), f64::from(y))
            })
        }
    });
    app.on_mask_remove_hoop({
        let edit = edit.clone();
        move |left| {
            edit(&|ed, _| {
                ed.draft.remove_hoop(mask_camera(left));
            })
        }
    });
    app.on_mask_move_corner({
        let edit = edit.clone();
        move |left, i, x, y| {
            edit(&|ed, app| {
                if let Some(k) = corner_index(ed, mask_camera(left), index(i)) {
                    ed.corners[k].1 = [f64::from(x).clamp(0.0, 1.0), f64::from(y).clamp(0.0, 1.0)];
                    app.set_mask_level_text("".into());
                }
            })
        }
    });
    app.on_mask_remove_corner({
        let edit = edit.clone();
        move |left, i| {
            edit(&|ed, app| {
                if let Some(k) = corner_index(ed, mask_camera(left), index(i)) {
                    ed.corners.remove(k);
                    app.set_mask_level_text("".into());
                }
            })
        }
    });
    app.on_mask_clear({
        let edit = edit.clone();
        move |left| edit(&|ed, _| ed.draft.clear_outline(mask_camera(left)))
    });
    app.on_mask_undo(move || {
        edit(&|ed, _| {
            ed.draft.undo();
        })
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_mask_level_apply(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let (Some(ed), Some(cal)) = (s.mask_editor.as_ref(), s.calibration.as_ref()) else {
            return;
        };
        let Ok(corners) = <[_; LEVEL_CORNERS]>::try_from(ed.corners.clone()) else {
            app.set_mask_level_text("Mark four corners first.".into());
            return;
        };
        match reco_calibrate::direct::level_from_corners(cal, &corners) {
            Ok(level) => {
                let (tilt, roll) = (level.tilt.to_degrees(), level.roll.to_degrees());
                log::info!(
                    "Leveled from corners {corners:?}: tilt {tilt:.2} deg, roll {roll:.2} deg, \
                     rectangle off by {:.2} deg",
                    level.squareness_error_deg
                );
                s.set_rig_tilt(tilt as f32);
                s.set_rig_roll(roll as f32);
                app.set_rig_tilt(tilt as f32);
                app.set_rig_roll(roll as f32);
                app.set_cal_dirty(true);
                let check = if level.squareness_error_deg > 5.0 {
                    format!(
                        " The corners are {:.0} degrees off a rectangle, so one may be misplaced: check them and level again.",
                        level.squareness_error_deg
                    )
                } else {
                    String::new()
                };
                app.set_mask_level_text(
                    format!(
                        "Leveled: rig tilt {tilt:.1} degrees, roll {roll:.1} degrees.{check} \
                         Close the editor and save the calibration to keep it."
                    )
                    .into(),
                );
            }
            Err(e) => {
                log::warn!("Leveling from corners {corners:?} failed: {e}");
                app.set_mask_level_text(
                    format!("Can't level from these corners: {e}. Mark four corners of one rectangle on the floor.")
                        .into(),
                );
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_mask_save(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(ed) = s.mask_editor.take() else {
            return;
        };
        if ed.draft.problem().is_some() {
            s.mask_editor = Some(ed);
            return;
        }
        close_mask_editor(&mut s, &app);
        // Unchanged: no new mask (it would also make the AI run again).
        if ed.opened_with.as_ref() == Some(&ed.draft.roi) {
            log::info!("Mask editor: saved without changes");
            return;
        }
        apply_field_mask(&mut s, &app, ed.draft.roi, ed.start_secs);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_mask_cancel(move || {
        if let Some(app) = app_weak.upgrade() {
            close_mask_editor(&mut state_ref.borrow_mut(), &app);
        }
    });
}

/// Push the mask list to the timeline markers and the ROI panel.
fn sync_field_masks(state: &mut AppState, app: &RecoApp) {
    let times: Vec<f32> = state
        .field_masks
        .iter()
        .map(|m| m.start_secs as f32)
        .collect();
    app.set_field_mask_times(slint::ModelRc::new(slint::VecModel::from(times)));
    let has = state
        .field_masks
        .iter()
        .any(|m| !m.roi.left.is_empty() || !m.roi.right.is_empty())
        || state
            .calibration
            .as_ref()
            .and_then(|c| c.field_roi.as_ref())
            .is_some_and(|r| !r.left.is_empty() || !r.right.is_empty());
    app.set_has_roi(has);
    app.set_field_mask_count(state.field_masks.len() as i32);
    sync_roi_points(state, app);
}

/// Redraw the ROI overlay when playback crosses a mask change.
fn sync_active_mask(state: &mut AppState, app: &RecoApp) {
    if state.field_masks.len() < 2 {
        return;
    }
    let idx = reco_core::calibration::active_field_roi(&state.field_masks, playhead_secs(state))
        .map(|(i, _)| i);
    if idx != state.shown_mask {
        sync_roi_points(state, app);
    }
}

fn sync_roi_points(state: &mut AppState, app: &RecoApp) {
    let secs = playhead_secs(state);
    let active = effective_roi(state, secs);
    let shown = active.and_then(|(i, _)| i);
    app.set_active_field_mask(shown.map_or(-1, |i| i as i32));
    let (xs, ys) = if let Some((_, roi)) = active {
        let side = if state.lens_preview_side == "right" {
            &roi.right
        } else {
            &roi.left
        };
        let xs: Vec<f32> = side.iter().map(|p| p[0] as f32).collect();
        let ys: Vec<f32> = side.iter().map(|p| p[1] as f32).collect();
        (xs, ys)
    } else {
        (vec![], vec![])
    };
    app.set_roi_points_x(slint::ModelRc::new(slint::VecModel::from(xs)));
    app.set_roi_points_y(slint::ModelRc::new(slint::VecModel::from(ys)));
    state.shown_mask = shown;
}

/// Install the standard tracing subscriber + log bridge.
///
/// Replaces the previous `env_logger::init()`. Bridges `log::*` calls
/// from reco-core / reco-io / reco-calibrate into tracing so user bug
/// reports arrive as one structured event stream instead of two
/// loggers writing to the same stderr.
///
/// M2 migration (deep-review-2026-04-18 decision 11).
fn init_tracing() {
    use tracing_subscriber::{EnvFilter, fmt, prelude::*};

    let _ = tracing_log::LogTracer::init();
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,ort::logging=warn"));

    // In release builds, write logs to a file so bug reports have context.
    // Debug builds just use stderr.
    #[cfg(not(debug_assertions))]
    if let Some(log_path) = log_file_path() {
        if let Some(parent) = log_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        // Truncate if over 2 MB to prevent unbounded growth, otherwise append
        // so crash logs survive a restart.
        if log_path
            .metadata()
            .map(|m| m.len() > 2_000_000)
            .unwrap_or(false)
        {
            let _ = std::fs::remove_file(&log_path);
        }
        let file_result = std::fs::File::options()
            .create(true)
            .append(true)
            .open(&log_path);
        if let Err(ref e) = file_result {
            eprintln!(
                "Warning: could not open log file {}: {e}",
                log_path.display()
            );
        }
        if let Ok(file) = file_result {
            // Windows: file only (stderr is detached by windows_subsystem="windows").
            // Mac/Linux: file + stderr (user may launch from terminal).
            #[cfg(target_os = "windows")]
            {
                let _ = tracing_subscriber::registry()
                    .with(filter)
                    .with(
                        fmt::layer()
                            .with_target(true)
                            .with_level(true)
                            .with_ansi(false)
                            .with_writer(file),
                    )
                    .try_init();
                eprintln!("Log file: {}", log_path.display());
                return;
            }
            #[cfg(not(target_os = "windows"))]
            {
                let file = std::sync::Mutex::new(file);
                let _ = tracing_subscriber::registry()
                    .with(filter)
                    .with(
                        fmt::layer()
                            .with_target(true)
                            .with_level(true)
                            .with_ansi(false)
                            .with_writer(file),
                    )
                    .with(
                        fmt::layer()
                            .with_target(true)
                            .with_level(true)
                            .with_writer(std::io::stderr),
                    )
                    .try_init();
                eprintln!("Log file: {}", log_path.display());
                return;
            }
        }
    }

    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(fmt::layer().with_target(true).with_level(true))
        .try_init();
}

/// Logging for an export worker: always to `reco-export-worker.log` next
/// to the GUI's log (the worker has no console), started fresh each run.
fn init_worker_tracing() {
    use tracing_subscriber::{EnvFilter, fmt, prelude::*};

    let _ = tracing_log::LogTracer::init();
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,ort::logging=warn"));
    let Some(path) = log_file_path().map(|p| p.with_file_name("reco-export-worker.log")) else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(file) = std::fs::File::create(&path) {
        let _ = tracing_subscriber::registry()
            .with(filter)
            .with(
                fmt::layer()
                    .with_target(true)
                    .with_level(true)
                    .with_ansi(false)
                    .with_writer(std::sync::Mutex::new(file)),
            )
            .try_init();
    }
}

/// Platform-appropriate log file path.
///
/// - Windows: next to executable (`reco-gui.log`)
/// - macOS: `~/Library/Logs/reco-gui.log`
/// - Linux: `~/.local/state/reco/reco-gui.log` (XDG_STATE_HOME)
fn log_file_path() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("reco-gui.log")))
    }
    #[cfg(target_os = "macos")]
    {
        std::env::var("HOME")
            .ok()
            .map(|h| std::path::PathBuf::from(h).join("Library/Logs/reco-gui.log"))
    }
    #[cfg(target_os = "linux")]
    {
        std::env::var("XDG_STATE_HOME")
            .ok()
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .map(|h| std::path::PathBuf::from(h).join(".local/state"))
            })
            .map(|d| d.join("reco/reco-gui.log"))
    }
}

/// Panic hook: emit panic location + payload as a `tracing::error!`
/// before the default hook runs, so a user-reported log file contains
/// the panic context alongside surrounding events.
fn install_panic_hook() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown>".into());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic payload>".into()
        };
        tracing::error!(
            target: "panic",
            location = %location,
            payload = %payload,
            "panic caught by tracing panic hook"
        );
        default_hook(info);
    }));
}

/// Show a plane layout in the Calibration panel sliders.
///
/// Rotations are stored in radians and shown in degrees.
fn sync_cal_layout_ui(app: &RecoApp, layout: &reco_core::calibration::PlaneLayout, rig: bool) {
    app.set_cal_rig_model(rig);
    app.set_cal_intersect(layout.intersect as f32);
    app.set_cal_camera_axis_offset(layout.camera_axis_offset as f32);
    app.set_cal_x_ty(layout.x_ty as f32);
    app.set_cal_left_roll(layout.z_rx.to_degrees() as f32);
    app.set_cal_right_roll(layout.x_rz.to_degrees() as f32);
    app.set_cal_left_tilt(layout.z_rz.to_degrees() as f32);
    app.set_cal_right_tilt(layout.x_rx.to_degrees() as f32);
}

fn main() -> anyhow::Result<()> {
    // `reco-gui --export-worker <job.json>`: run one export, no window.
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if args.get(1).is_some_and(|a| a == export_worker::WORKER_ARG) {
        let Some(job) = args.get(2) else {
            anyhow::bail!("{} needs a job file", export_worker::WORKER_ARG);
        };
        init_worker_tracing();
        install_panic_hook();
        reco_io::init();
        std::process::exit(export_worker::run_worker(std::path::Path::new(job)));
    }
    init_tracing();
    install_panic_hook();
    reco_io::init();

    // Select wgpu 28 as Slint's rendering backend. This MUST happen
    // before creating any window. femtovg-wgpu renders UI through
    // wgpu (DX12/Vulkan) instead of OpenGL, so it works on GPUs
    // that lack an OpenGL driver. downlevel_defaults() ensures iGPUs
    // and older hardware can satisfy the device limits.
    slint::BackendSelector::new()
        .require_wgpu_28({
            let mut config = slint::wgpu_28::WGPUConfiguration::default();
            if let slint::wgpu_28::WGPUConfiguration::Automatic(ref mut settings) = config {
                settings.device_required_limits = reco_core::wgpu::Limits::downlevel_defaults();
                settings.backends = reco_core::gpu::GpuContext::select_backends();
            }
            config
        })
        .select()?;

    let app = RecoApp::new()?;
    let state = Rc::new(RefCell::new(AppState::new()));
    // The planned camera's views as last used (they belong to the export
    // settings, like a profile; the tilt belongs to each match).
    {
        let mut s = state.borrow_mut();
        if let Some(views) = s.user_settings.last_export.as_ref().map(|p| p.views) {
            views.set_in(&mut s.camera_framing);
        }
    }

    // Initialize opt-in telemetry if the user enabled it.
    {
        let mut s = state.borrow_mut();
        if s.user_settings.telemetry_enabled {
            let cid = s
                .user_settings
                .telemetry_client_id
                .clone()
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            log::info!("Telemetry enabled (client_id={}).", &cid[..8]);
            let client = telemetry_client::TelemetryClient::new(cid);
            client.app_open();
            s.telemetry = Some(client);
        } else {
            log::info!("Telemetry disabled (opt-in via Preferences).");
        }
    }

    let (ai_status, ai_available) = ai_capability_summary();
    log::info!("{ai_status}");
    app.set_ai_status(ai_status.clone().into());
    app.set_ai_available(ai_available);

    // Send context telemetry after AI probe.
    {
        let s = state.borrow();
        if let Some(ref t) = s.telemetry {
            let os = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
            t.context("(pending GPU init)", &os, &ai_status);
        }
    }

    let version = format!(
        "v{}{}",
        env!("CARGO_PKG_VERSION"),
        option_env!("GIT_HASH")
            .filter(|h| !h.is_empty())
            .map(|h| format!(" ({h})"))
            .unwrap_or_default()
    );
    log::info!("Reco GUI {version}");
    app.set_version(version.into());

    {
        let s = state.borrow();
        app.set_dark_mode(s.user_settings.dark_mode);
    }

    // Check for updates in the background.
    // Stores result in an Arc<Mutex> that the timer tick reads once.
    let update_result: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    {
        let result = Arc::clone(&update_result);
        std::thread::spawn(move || {
            let current = env!("CARGO_PKG_VERSION");
            let resp = ureq::get(
                "https://api.github.com/repos/reco-project/video-stitcher/releases/latest",
            )
            .header("User-Agent", "reco-gui")
            .call();
            if let Ok(mut resp) = resp
                && let Ok(body) = resp.body_mut().read_to_string()
                && let Ok(json) = serde_json::from_str::<serde_json::Value>(&body)
                && let Some(tag) = json["tag_name"].as_str()
            {
                let latest = tag.trim_start_matches('v');
                let parse_ver = |s: &str| -> Option<Vec<u64>> {
                    s.split(&['.', '-'][..])
                        .take(3)
                        .map(|p| p.parse().ok())
                        .collect()
                };
                let is_newer = parse_ver(latest)
                    .zip(parse_ver(current))
                    .is_some_and(|(l, c)| l > c);
                if is_newer {
                    log::info!("Update available: {current} -> {latest}");
                    *result.lock().unwrap() = Some(tag.to_string());
                }
            }
        });
    }

    let mut codecs: Vec<slint::SharedString> = Vec::new();
    for (label, codec) in [
        ("h264", reco_io::ffmpeg::encoder::VideoCodec::H264),
        ("hevc", reco_io::ffmpeg::encoder::VideoCodec::Hevc),
        ("av1", reco_io::ffmpeg::encoder::VideoCodec::Av1),
    ] {
        if !reco_io::ffmpeg::encoder::available_encoders(codec).is_empty() {
            codecs.push(label.into());
        }
    }
    if codecs.is_empty() {
        log::warn!("No video encoders available - export will fail");
        codecs.push("h264".into());
    } else {
        log::info!(
            "Available codecs: {}",
            codecs
                .iter()
                .map(|c| c.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    app.set_available_codecs(slint::ModelRc::new(slint::VecModel::from(codecs)));

    // Seed recording and preview settings from persisted preferences.
    {
        let s = state.borrow();
        app.set_recording_codec(s.user_settings.recording_codec.clone().into());
        app.set_recording_quality(s.user_settings.recording_quality.clone().into());
        app.set_recording_folder(
            s.user_settings
                .recording_folder
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
                .into(),
        );
        app.set_preview_aspect(s.user_settings.preview_aspect.clone().into());
    }

    // Seed the Recent-files dialog with the persisted MRU lists. If
    // the user never loaded anything before, these are empty and the
    // Recent button in the file bar stays disabled.
    sync_recent_paths(&state.borrow().user_settings, &app);
    {
        let s = state.borrow();
        app.set_seam_match_enabled(s.user_settings.seam_match_enabled);
        app.set_seam_match_reach(s.user_settings.seam_match_reach);
        app.set_vertical_scale(s.vertical_scale() * 100.0);
        sync_scoreboard_style(&s, &app);
        app.set_left_panel_width(s.user_settings.left_panel_width.clamp(180.0, 900.0));
        let sections = s.user_settings.panel_sections;
        app.set_section_calibration_open(sections.calibration);
        app.set_section_sync_open(sections.sync);
        app.set_section_stitching_open(sections.stitching);
        app.set_section_image_open(sections.image);
        app.set_section_game_log_open(sections.game_log);
        app.set_section_mask_open(sections.field_mask);
    }

    // Restore last window size if the user resized before. Slint's
    // `set_size` takes a `PhysicalSize`; we stored logical dimensions
    // in settings but using them as physical is close enough at 1.0
    // scale (the common case) - if the user moves to a HiDPI display
    // the next resize will correct.
    // Window size restore disabled - Slint's preferred size (1280x820)
    // is a safe default across all displays. Users can maximize manually.

    // Capture Slint's wgpu device and queue on RenderingSetup. These
    // are reused by PreviewBridge so reco-core's stitch output lands
    // directly in Slint-owned textures with zero copies.
    let state_for_notifier = Rc::clone(&state);
    let app_weak_notifier = app.as_weak();
    app.window()
        .set_rendering_notifier(move |rendering_state, graphics_api| {
            match rendering_state {
                slint::RenderingState::RenderingSetup => {
                    let slint::GraphicsAPI::WGPU28 {
                        instance: _,
                        device,
                        queue,
                        ..
                    } = graphics_api
                    else {
                        log::warn!(
                            "Expected WGPU28 GraphicsAPI in rendering notifier, got something else"
                        );
                        return;
                    };

                    // Reconstruct adapter info by enumerating the instance. The
                    // notifier doesn't expose the adapter directly, but any adapter
                    // matching the device's backend will have the correct GPU name
                    // for logging — the device and queue are what actually matter
                    // for correctness.
                    let adapter_info = wgpu::AdapterInfo {
                        name: "Slint-shared wgpu 28 device".into(),
                        vendor: 0,
                        device: 0,
                        device_pci_bus_id: String::new(),
                        device_type: wgpu::DeviceType::Other,
                        driver: String::new(),
                        driver_info: String::new(),
                        backend: wgpu::Backend::Vulkan,
                        subgroup_min_size: 0,
                        subgroup_max_size: 0,
                        transient_saves_memory: false,
                    };

                    state_for_notifier.borrow_mut().shared_gpu = Some(SharedGpu {
                        device: device.clone(),
                        queue: queue.clone(),
                        adapter_info,
                    });
                    log::info!("Captured Slint wgpu 28 device/queue for zero-copy preview");

                    // If files were picked before the renderer was ready, the init
                    // path would have failed early. Retry now that we have the GPU.
                    if let Some(app) = app_weak_notifier.upgrade() {
                        try_init_and_update(&state_for_notifier, &app.as_weak());
                    }
                }
                slint::RenderingState::BeforeRendering => {
                    // Vsync-locked playback tick. Previously this ran off a
                    // 2 ms free-running timer, which put set_preview_frame
                    // calls at random phases relative to Slint's 60 Hz
                    // compositor. Small (~1 ms) submission jitter around
                    // the 33 ms video interval crossed vsync boundaries
                    // unpredictably, so individual frames displayed for
                    // 1, 2, or 3 vsync slots at random, producing visible
                    // judder perceived as ~25 fps. Driving from here
                    // phase-locks everything to the compositor.
                    vsync_render_tick(&state_for_notifier, &app_weak_notifier);
                }
                _ => {}
            }
        })?;

    // ── File picker callbacks ──

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_left_video(move || {
        let dialog = rfd::FileDialog::new()
            .set_title("Select left camera video(s)")
            .add_filter(
                "Video",
                &["mp4", "MP4", "mov", "MOV", "avi", "AVI", "mkv", "MKV"],
            );
        let mut paths = dialog.pick_files().unwrap_or_default();
        if paths.is_empty() {
            return;
        }
        paths.sort();
        let input = {
            let s = state_ref.borrow();
            match &s.left_input {
                Some(existing) => {
                    let mut all = match existing {
                        reco_io::stitch_job::InputPath::Single(p) => vec![p.clone()],
                        reco_io::stitch_job::InputPath::Chained(ps) => ps.clone(),
                    };
                    all.extend(paths);
                    log::info!("Left: appended to {} total segments", all.len());
                    reco_io::stitch_job::InputPath::Chained(all)
                }
                None => {
                    if paths.len() == 1 {
                        reco_io::stitch_job::InputPath::Single(paths.into_iter().next().unwrap())
                    } else {
                        log::info!(
                            "Left: {} segments selected, chaining via concat demuxer",
                            paths.len()
                        );
                        reco_io::stitch_job::InputPath::Chained(paths)
                    }
                }
            }
        };
        let first = match &input {
            reco_io::stitch_job::InputPath::Single(p) => p.clone(),
            reco_io::stitch_job::InputPath::Chained(ps) => ps[0].clone(),
        };
        {
            let mut s = state_ref.borrow_mut();
            let changed = s.left_path.as_ref() != Some(&first);
            if changed && s.bridge.is_some() {
                s.unload_pipeline();
                if let Some(app) = app_weak.upgrade() {
                    app.set_files_loaded(false);
                    app.set_status_text("File changed - re-calibrate or load calibration".into());
                }
            }
            if let Some(app) = app_weak.upgrade() {
                let label = match &input {
                    reco_io::stitch_job::InputPath::Single(p) => display_name(p),
                    reco_io::stitch_job::InputPath::Chained(ps) => {
                        format!("{} ({} segments)", display_name(&ps[0]), ps.len())
                    }
                };
                app.set_left_path(label.into());
            }
            s.user_settings.push_left(first.clone());
            if let Some(app) = app_weak.upgrade() {
                sync_recent_paths(&s.user_settings, &app);
            }
            s.left_input = Some(input);
            s.left_path = Some(first);
            drop(s);
            if !offer_session_reload(&state_ref, &app_weak, true) {
                try_init_and_update(&state_ref, &app_weak);
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_right_video(move || {
        let dialog = rfd::FileDialog::new()
            .set_title("Select right camera video(s)")
            .add_filter(
                "Video",
                &["mp4", "MP4", "mov", "MOV", "avi", "AVI", "mkv", "MKV"],
            );
        let mut paths = dialog.pick_files().unwrap_or_default();
        if paths.is_empty() {
            return;
        }
        paths.sort();
        let input = {
            let s = state_ref.borrow();
            match &s.right_input {
                Some(existing) => {
                    let mut all = match existing {
                        reco_io::stitch_job::InputPath::Single(p) => vec![p.clone()],
                        reco_io::stitch_job::InputPath::Chained(ps) => ps.clone(),
                    };
                    all.extend(paths);
                    log::info!("Right: appended to {} total segments", all.len());
                    reco_io::stitch_job::InputPath::Chained(all)
                }
                None => {
                    if paths.len() == 1 {
                        reco_io::stitch_job::InputPath::Single(paths.into_iter().next().unwrap())
                    } else {
                        log::info!(
                            "Right: {} segments selected, chaining via concat demuxer",
                            paths.len()
                        );
                        reco_io::stitch_job::InputPath::Chained(paths)
                    }
                }
            }
        };
        let first = match &input {
            reco_io::stitch_job::InputPath::Single(p) => p.clone(),
            reco_io::stitch_job::InputPath::Chained(ps) => ps[0].clone(),
        };
        {
            let mut s = state_ref.borrow_mut();
            let changed = s.right_path.as_ref() != Some(&first);
            if changed && s.bridge.is_some() {
                s.unload_pipeline();
                if let Some(app) = app_weak.upgrade() {
                    app.set_files_loaded(false);
                    app.set_status_text("File changed - re-calibrate or load calibration".into());
                }
            }
            if let Some(app) = app_weak.upgrade() {
                let label = match &input {
                    reco_io::stitch_job::InputPath::Single(p) => display_name(p),
                    reco_io::stitch_job::InputPath::Chained(ps) => {
                        format!("{} ({} segments)", display_name(&ps[0]), ps.len())
                    }
                };
                app.set_right_path(label.into());
            }
            s.user_settings.push_right(first.clone());
            if let Some(app) = app_weak.upgrade() {
                sync_recent_paths(&s.user_settings, &app);
            }
            s.right_input = Some(input);
            s.right_path = Some(first);
            drop(s);
            try_init_and_update(&state_ref, &app_weak);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_calibration(move || {
        let dialog = rfd::FileDialog::new()
            .set_title("Select calibration JSON")
            .add_filter("JSON", &["json", "JSON"]);
        if let Some(path) = dialog.pick_file() {
            let mut s = state_ref.borrow_mut();
            let changed = s.calibration_path.as_ref() != Some(&path);
            if changed && s.bridge.is_some() {
                s.unload_pipeline();
                if let Some(app) = app_weak.upgrade() {
                    app.set_files_loaded(false);
                    app.set_status_text("Calibration changed — reloading".into());
                }
            }
            if let Some(app) = app_weak.upgrade() {
                app.set_calibration_path(display_name(&path).into());
            }
            s.user_settings.push_calibration(path.clone());
            if let Some(app) = app_weak.upgrade() {
                sync_recent_paths(&s.user_settings, &app);
            }
            s.calibration_path = Some(path);
            drop(s);
            try_init_and_update(&state_ref, &app_weak);
        }
    });

    // ── Recent-files dialog callbacks ──
    //
    // Clicking an entry in the dialog is functionally equivalent to
    // picking that file via the native dialog: update the MRU (so it
    // moves to front), push to the Slint label property, and try to
    // initialize if all three slots are now filled.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_load_recent_left(move |entry| {
        let path = PathBuf::from(entry.as_str());
        let mut s = state_ref.borrow_mut();
        let changed = s.left_path.as_ref() != Some(&path);
        if changed && s.bridge.is_some() {
            s.unload_pipeline();
            if let Some(app) = app_weak.upgrade() {
                app.set_files_loaded(false);
                app.set_status_text("File changed — re-calibrate or load calibration".into());
            }
        }
        if let Some(app) = app_weak.upgrade() {
            app.set_left_path(display_name(&path).into());
        }
        s.user_settings.push_left(path.clone());
        if let Some(app) = app_weak.upgrade() {
            sync_recent_paths(&s.user_settings, &app);
        }
        // try_init and the segment list read left_input, not left_path -
        // without it a recent pick never loads and the UI keeps saying
        // "No video selected" (#328).
        s.left_input = Some(reco_io::stitch_job::InputPath::Single(path.clone()));
        s.left_path = Some(path);
        drop(s);
        if !offer_session_reload(&state_ref, &app_weak, true) {
            try_init_and_update(&state_ref, &app_weak);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_load_recent_right(move |entry| {
        let path = PathBuf::from(entry.as_str());
        let mut s = state_ref.borrow_mut();
        let changed = s.right_path.as_ref() != Some(&path);
        if changed && s.bridge.is_some() {
            s.unload_pipeline();
            if let Some(app) = app_weak.upgrade() {
                app.set_files_loaded(false);
                app.set_status_text("File changed — re-calibrate or load calibration".into());
            }
        }
        if let Some(app) = app_weak.upgrade() {
            app.set_right_path(display_name(&path).into());
        }
        s.user_settings.push_right(path.clone());
        if let Some(app) = app_weak.upgrade() {
            sync_recent_paths(&s.user_settings, &app);
        }
        s.right_input = Some(reco_io::stitch_job::InputPath::Single(path.clone()));
        s.right_path = Some(path);
        drop(s);
        try_init_and_update(&state_ref, &app_weak);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_load_recent_calibration(move |entry| {
        let path = PathBuf::from(entry.as_str());
        let mut s = state_ref.borrow_mut();
        let changed = s.calibration_path.as_ref() != Some(&path);
        if changed && s.bridge.is_some() {
            s.unload_pipeline();
            if let Some(app) = app_weak.upgrade() {
                app.set_files_loaded(false);
                app.set_status_text("Calibration changed — reloading".into());
            }
        }
        if let Some(app) = app_weak.upgrade() {
            app.set_calibration_path(display_name(&path).into());
        }
        s.user_settings.push_calibration(path.clone());
        if let Some(app) = app_weak.upgrade() {
            sync_recent_paths(&s.user_settings, &app);
        }
        s.calibration_path = Some(path);
        drop(s);
        try_init_and_update(&state_ref, &app_weak);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_clear_recent_files(move || {
        let mut s = state_ref.borrow_mut();
        s.user_settings.recent_left.clear();
        s.user_settings.recent_right.clear();
        s.user_settings.recent_calibration.clear();
        s.user_settings.save();
        if let Some(app) = app_weak.upgrade() {
            sync_recent_paths(&s.user_settings, &app);
        }
    });

    // ── File management callbacks (left panel) ──

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_clear_left(move || {
        let mut s = state_ref.borrow_mut();
        if s.bridge.is_some() {
            s.unload_pipeline();
        }
        s.left_path = None;
        s.left_input = None;
        if let Some(app) = app_weak.upgrade() {
            app.set_left_path("".into());
            app.set_files_loaded(false);
            app.set_status_text("Left video cleared. Calibration preserved.".into());
            sync_segments(&s, &app);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_clear_right(move || {
        let mut s = state_ref.borrow_mut();
        if s.bridge.is_some() {
            s.unload_pipeline();
        }
        s.right_path = None;
        s.right_input = None;
        if let Some(app) = app_weak.upgrade() {
            app.set_right_path("".into());
            app.set_files_loaded(false);
            app.set_status_text("Right video cleared. Calibration preserved.".into());
            sync_segments(&s, &app);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_clear_calibration(move || {
        let mut s = state_ref.borrow_mut();
        if s.bridge.is_some() {
            s.unload_pipeline();
        }
        s.calibration_path = None;
        s.calibration = None;
        if let Some(app) = app_weak.upgrade() {
            app.set_calibration_path("".into());
            app.set_files_loaded(false);
            app.set_status_text("Calibration cleared".into());
        }
    });

    mask_editor_callbacks(&app, &state);

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_remove_left_segment(move |idx| {
        let mut s = state_ref.borrow_mut();
        let removed = match s.left_input {
            Some(reco_io::stitch_job::InputPath::Single(_)) if idx == 0 => {
                s.left_input = None;
                s.left_path = None;
                true
            }
            Some(reco_io::stitch_job::InputPath::Chained(ref mut paths)) => {
                let idx = idx as usize;
                if idx < paths.len() {
                    paths.remove(idx);
                    if paths.is_empty() {
                        s.left_input = None;
                        s.left_path = None;
                    } else if paths.len() == 1 {
                        let p = paths[0].clone();
                        s.left_path = Some(p.clone());
                        s.left_input = Some(reco_io::stitch_job::InputPath::Single(p));
                    } else {
                        s.left_path = Some(paths[0].clone());
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        if removed {
            if s.bridge.is_some() {
                s.unload_pipeline();
            }
            if let Some(app) = app_weak.upgrade() {
                let label = s
                    .left_input
                    .as_ref()
                    .map(|i| match i {
                        reco_io::stitch_job::InputPath::Single(p) => display_name(p),
                        reco_io::stitch_job::InputPath::Chained(ps) => {
                            format!("{} ({} segments)", display_name(&ps[0]), ps.len())
                        }
                    })
                    .unwrap_or_default();
                app.set_left_path(label.into());
                app.set_files_loaded(false);
                sync_segments(&s, &app);
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_remove_right_segment(move |idx| {
        let mut s = state_ref.borrow_mut();
        let removed = match s.right_input {
            Some(reco_io::stitch_job::InputPath::Single(_)) if idx == 0 => {
                s.right_input = None;
                s.right_path = None;
                true
            }
            Some(reco_io::stitch_job::InputPath::Chained(ref mut paths)) => {
                let idx = idx as usize;
                if idx < paths.len() {
                    paths.remove(idx);
                    if paths.is_empty() {
                        s.right_input = None;
                        s.right_path = None;
                    } else if paths.len() == 1 {
                        let p = paths[0].clone();
                        s.right_path = Some(p.clone());
                        s.right_input = Some(reco_io::stitch_job::InputPath::Single(p));
                    } else {
                        s.right_path = Some(paths[0].clone());
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        if removed {
            if s.bridge.is_some() {
                s.unload_pipeline();
            }
            if let Some(app) = app_weak.upgrade() {
                let label = s
                    .right_input
                    .as_ref()
                    .map(|i| match i {
                        reco_io::stitch_job::InputPath::Single(p) => display_name(p),
                        reco_io::stitch_job::InputPath::Chained(ps) => {
                            format!("{} ({} segments)", display_name(&ps[0]), ps.len())
                        }
                    })
                    .unwrap_or_default();
                app.set_right_path(label.into());
                app.set_files_loaded(false);
                sync_segments(&s, &app);
            }
        }
    });

    // Drag-to-reorder within a side. The segments are the same cameras in a
    // new temporal order, so the calibration still applies: reorder the
    // chained paths and rebuild the preview. The frame total is unchanged,
    // so the export trim is deliberately left as-is.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_reorder_left_segment(move |from, to| {
        let mut s = state_ref.borrow_mut();
        let (from, to) = (from as usize, to as usize);
        let new_first = match s.left_input {
            Some(reco_io::stitch_job::InputPath::Chained(ref mut paths)) => {
                if from < paths.len() && to < paths.len() && from != to {
                    let p = paths.remove(from);
                    paths.insert(to, p);
                    Some(paths[0].clone())
                } else {
                    None
                }
            }
            _ => None,
        };
        let Some(first) = new_first else {
            return;
        };
        log::info!("Left: reordered segment {from} -> {to}");
        s.left_path = Some(first);
        if let Some(app) = app_weak.upgrade() {
            if let Some(reco_io::stitch_job::InputPath::Chained(ps)) = s.left_input.as_ref() {
                app.set_left_path(
                    format!("{} ({} segments)", display_name(&ps[0]), ps.len()).into(),
                );
            }
            sync_segments(&s, &app);
        }
        drop(s);
        // Re-open the preview source off the drop handler: the list reorders
        // and repaints immediately, then the (slow) 4K concat re-probe runs on
        // the next tick instead of freezing the UI on every drop.
        let reopen = Rc::clone(&state_ref);
        slint::Timer::single_shot(std::time::Duration::from_millis(40), move || {
            reopen.borrow_mut().reopen_source();
        });
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_reorder_right_segment(move |from, to| {
        let mut s = state_ref.borrow_mut();
        let (from, to) = (from as usize, to as usize);
        let new_first = match s.right_input {
            Some(reco_io::stitch_job::InputPath::Chained(ref mut paths)) => {
                if from < paths.len() && to < paths.len() && from != to {
                    let p = paths.remove(from);
                    paths.insert(to, p);
                    Some(paths[0].clone())
                } else {
                    None
                }
            }
            _ => None,
        };
        let Some(first) = new_first else {
            return;
        };
        log::info!("Right: reordered segment {from} -> {to}");
        s.right_path = Some(first);
        if let Some(app) = app_weak.upgrade() {
            if let Some(reco_io::stitch_job::InputPath::Chained(ps)) = s.right_input.as_ref() {
                app.set_right_path(
                    format!("{} ({} segments)", display_name(&ps[0]), ps.len()).into(),
                );
            }
            sync_segments(&s, &app);
        }
        drop(s);
        // Re-open the preview source off the drop handler (see left handler).
        let reopen = Rc::clone(&state_ref);
        slint::Timer::single_shot(std::time::Duration::from_millis(40), move || {
            reopen.borrow_mut().reopen_source();
        });
    });

    // ── Preferences dialog callbacks ──
    //
    // Open prefills the prefs-* properties from user_settings; Save
    // reads them back and persists. Cancel just closes - no state
    // change needed because the Slint properties are scratch space
    // that gets re-seeded on next open.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_open_prefs_dialog(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let s = state_ref.borrow();
        app.set_prefs_default_codec(s.user_settings.default_codec.clone().into());
        app.set_prefs_default_quality(s.user_settings.default_quality.clone().into());
        app.set_prefs_default_blend_width(s.user_settings.default_blend_width);
        app.set_prefs_ai_model_path(
            s.user_settings
                .ai_model_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
                .into(),
        );
        app.set_recording_codec(s.user_settings.recording_codec.clone().into());
        app.set_recording_quality(s.user_settings.recording_quality.clone().into());
        app.set_recording_folder(
            s.user_settings
                .recording_folder
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
                .into(),
        );
        app.set_prefs_telemetry_enabled(s.user_settings.telemetry_enabled);
        app.set_prefs_dark_mode(s.user_settings.dark_mode);
        app.set_prefs_dialog_open(true);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_save_prefs(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        s.user_settings.default_codec = app.get_prefs_default_codec().to_string();
        s.user_settings.default_quality = app.get_prefs_default_quality().to_string();
        s.user_settings.default_blend_width = app.get_prefs_default_blend_width();
        let model_path = app.get_prefs_ai_model_path().to_string();
        s.user_settings.ai_model_path = if model_path.is_empty() {
            None
        } else {
            Some(PathBuf::from(model_path))
        };
        s.user_settings.recording_codec = app.get_recording_codec().to_string();
        s.user_settings.recording_quality = app.get_recording_quality().to_string();
        let rec_folder = app.get_recording_folder().to_string();
        s.user_settings.recording_folder = if rec_folder.is_empty() {
            None
        } else {
            Some(PathBuf::from(rec_folder))
        };
        let dark = app.get_prefs_dark_mode();
        s.user_settings.dark_mode = dark;
        app.set_dark_mode(dark);

        let telemetry_wanted = app.get_prefs_telemetry_enabled();
        s.user_settings.telemetry_enabled = telemetry_wanted;
        if telemetry_wanted && s.telemetry.is_none() {
            let cid = s
                .user_settings
                .telemetry_client_id
                .clone()
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            log::info!("Telemetry enabled by user (client_id={}).", &cid[..8]);
            let client = telemetry_client::TelemetryClient::new(cid);
            client.app_open();
            s.telemetry = Some(client);
        } else if !telemetry_wanted {
            if s.telemetry.is_some() {
                log::info!("Telemetry disabled by user.");
            }
            s.telemetry = None;
        }
        s.user_settings.save();
    });

    app.on_open_website(|| {
        let _ = open::that("https://github.com/reco-project/video-stitcher");
    });

    app.on_open_forum(|| {
        let _ = open::that("https://forum.reco-project.org/");
    });

    let app_weak = app.as_weak();
    app.on_pick_prefs_model(move || {
        let dialog = rfd::FileDialog::new()
            .set_title("Select YOLO ONNX model")
            .add_filter("ONNX", &["onnx"]);
        if let Some(path) = dialog.pick_file()
            && let Some(app) = app_weak.upgrade()
        {
            app.set_prefs_ai_model_path(path.to_string_lossy().to_string().into());
        }
    });

    let app_weak = app.as_weak();
    app.on_pick_recording_folder(move || {
        let dialog = rfd::FileDialog::new().set_title("Select default recording folder");
        if let Some(folder) = dialog.pick_folder()
            && let Some(app) = app_weak.upgrade()
        {
            app.set_recording_folder(folder.to_string_lossy().to_string().into());
        }
    });

    let state_ref = Rc::clone(&state);
    app.on_changed_preview_aspect(move |aspect| {
        let mut s = state_ref.borrow_mut();
        s.user_settings.preview_aspect = aspect.to_string();
        s.user_settings.save();
    });

    // ── Auto-calibration callback ──

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_auto_calibrate(move || {
        let s = state_ref.borrow();
        let (left, right) = match (&s.left_path, &s.right_path) {
            (Some(l), Some(r)) => (l.clone(), r.clone()),
            _ => return,
        };
        // Capture current playback position as calibration start time
        let current_time_secs = if s.playback.fps() > 0.0 {
            s.playback.frame_index() as f64 / s.playback.fps()
        } else {
            0.0
        };
        drop(s);

        let (use_imu_seeds, cal_frames, akaze_threshold, detect_y_min, detect_y_max, skip_end) =
            app_weak
                .upgrade()
                .map(|a| {
                    (
                        a.get_use_imu_seeds(),
                        a.get_calibration_frames().max(2) as usize,
                        a.get_cal_akaze_threshold() as f64,
                        a.get_cal_detect_y_min() as f64,
                        a.get_cal_detect_y_max() as f64,
                        a.get_cal_skip_end_secs() as f64,
                    )
                })
                .unwrap_or((false, 4, 0.0001, 0.05, 0.95, 0.0));
        let rig_method = app_weak
            .upgrade()
            .is_some_and(|a| a.get_cal_method_rig());

        if let Some(app) = app_weak.upgrade() {
            app.set_calibrating(true);
            app.set_calibration_step("Starting...".into());
            app.set_status_text("Auto-calibrating...".into());
        }

        let interrupted = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();

        // Preserve the user's current lens (a picked profile or slider edits)
        // across recalibration. `self.calibration` is the source of truth -
        // the lens picker and sliders write it - so the optimizer is handed
        // the lens the user is actually looking at, not a stale fallback that
        // only `self.calibration` retained before the picker wrote it.
        let (existing_left_params, existing_right_params) = {
            let s = state_ref.borrow();
            match s.calibration.as_ref() {
                Some(cal) => {
                    log::info!(
                        "Re-calibrate: preserving current lens (left fx={:.1} cx={:.1}, \
                         right fx={:.1} cx={:.1})",
                        cal.left.fx,
                        cal.left.cx,
                        cal.right.fx,
                        cal.right.cx
                    );
                    (Some(cal.left.clone()), Some(cal.right.clone()))
                }
                None => (
                    s.cal_baseline_left_params.clone(),
                    s.cal_baseline_right_params.clone(),
                ),
            }
        };

        {
            let mut s = state_ref.borrow_mut();
            s.cal_rx = Some(rx);
        }

        if rig_method {
            // The rig fit cannot level the picture without IMU data. Keep the
            // current tilt and roll when the loaded calibration is already a
            // rig calibration of these cameras (same model, same meaning);
            // otherwise start level-at-0 and ask the user to set them.
            let carried_level = state_ref
                .borrow()
                .calibration
                .as_ref()
                .filter(|c| c.rig.is_some())
                .map(|c| (c.rig_tilt, c.rig_roll));
            let app_weak_bg = app_weak.clone();
            std::thread::spawn(move || {
                log::info!(
                    "Auto-calibrate (camera rig): {DIRECT_CAL_FRAMES} frames, \
                     skip=[{current_time_secs:.1}s, -{skip_end:.0}s]"
                );
                let started = std::time::Instant::now();
                let result = reco_calibrate::video::calibrate_videos_direct(
                    &left,
                    &right,
                    reco_calibrate::video::DirectVideosOptions {
                        num_frames: DIRECT_CAL_FRAMES,
                        skip_start_secs: current_time_secs,
                        skip_end_secs: skip_end,
                        sync_offset: None,
                    },
                    &mut |progress| {
                        let detail = progress.detail.clone();
                        let step_name = format!("{:?}", progress.step);
                        let weak = app_weak_bg.clone();
                        slint::invoke_from_event_loop(move || {
                            if let Some(app) = weak.upgrade() {
                                app.set_calibration_step(step_name.into());
                                app.set_status_text(format!("Calibrating: {detail}").into());
                            }
                        })
                        .ok();
                    },
                    &interrupted,
                );
                let cal_result: CalibrationResult = result.map(|r| {
                    let total_matches = r.checks.iter().map(|c| c.matches).sum();
                    log::info!(
                        "Camera-rig calibration in {:.1}s: {} fit pair(s), checks {:?}, {}",
                        started.elapsed().as_secs_f64(),
                        r.frames_used,
                        r.checks,
                        r.needs_review.as_deref().unwrap_or("confirmed"),
                    );
                    let mut calibration = r.calibration;
                    let leveled = calibration.rig_tilt != 0.0 || calibration.rig_roll != 0.0;
                    let needs_leveling = !leveled && carried_level.is_none();
                    if !leveled && let Some((tilt, roll)) = carried_level {
                        calibration.rig_tilt = tilt;
                        calibration.rig_roll = roll;
                    }
                    CalibrationOutput {
                        calibration,
                        // The rig fit has no match-count confidence; its
                        // verdict is `review_note`.
                        confidence: 1.0,
                        total_matches,
                        left_lens_profile: None,
                        right_lens_profile: None,
                        review_note: r.needs_review,
                        needs_leveling,
                    }
                });
                tx.send(cal_result).ok();
            });
            return;
        }

        // Run calibration on a background thread. Only Send types
        // (PathBuf, channel, AtomicBool, Weak) cross the boundary.
        let app_weak_bg = app_weak.clone();
        std::thread::spawn(move || {
            let app_weak_progress = app_weak_bg.clone();
            // Bump frame-pair count above the reco-core default of 2.
            // More frames give the bundle adjustment more constraints
            // to settle on, which especially helps at 4K where AKAZE
            // feature matches are noisier per frame.
            log::info!(
                "Auto-calibrate: {cal_frames} frames, skip=[{current_time_secs:.1}s, -{skip_end:.0}s], \
                 imu_seeds={use_imu_seeds}, akaze={akaze_threshold}, \
                 detect_y=[{detect_y_min:.2}, {detect_y_max:.2}]"
            );
            let mut config = reco_calibrate::CalibrationConfig {
                num_frames: cal_frames,
                skip_start_secs: current_time_secs,
                skip_end_secs: skip_end,
                use_imu_rotation_seeds: use_imu_seeds,
                ..Default::default()
            };
            config.akaze.threshold = akaze_threshold;
            config.akaze.detect_y_min = detect_y_min;
            config.akaze.detect_y_max = detect_y_max;
            if existing_left_params.is_some() {
                log::info!("Re-calibrating with user-picked lens profiles");
            }
            let result = reco_calibrate::video::calibrate_videos(
                &left,
                &right,
                reco_calibrate::video::CalibrateVideosOptions {
                    config: Some(config),
                    left_params: existing_left_params,
                    right_params: existing_right_params,
                    ..Default::default()
                },
                &mut |progress| {
                    let step_name = format!("{:?}", progress.step);
                    let detail = progress.detail.clone();
                    let weak = app_weak_progress.clone();
                    slint::invoke_from_event_loop(move || {
                        if let Some(app) = weak.upgrade() {
                            app.set_calibration_step(step_name.into());
                            app.set_status_text(format!("Calibrating: {detail}").into());
                        }
                    })
                    .ok();
                },
                &interrupted,
            );

            let cal_result: CalibrationResult = match result {
                Ok(r) => {
                    log::info!("Auto-calibration complete: {} matches", r.total_matches,);
                    Ok(CalibrationOutput {
                        calibration: r.calibration,
                        confidence: r.confidence,
                        total_matches: r.total_matches,
                        left_lens_profile: r.left_lens_profile,
                        right_lens_profile: r.right_lens_profile,
                        review_note: None,
                        needs_leveling: false,
                    })
                }
                Err(e) => Err(e),
            };
            tx.send(cal_result).ok();
        });
    });

    // ── Playback callbacks ──

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_toggle_playback(move || {
        let mut s = state_ref.borrow_mut();
        if s.is_exporting() {
            log::info!("Playback toggle ignored: export in progress");
            return;
        }
        let new_state = s.playback.toggle();
        if let Some(app) = app_weak.upgrade() {
            app.set_playing(new_state == PlayState::Playing);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_step_forward(move || {
        let mut s = state_ref.borrow_mut();
        if s.is_exporting() {
            return;
        }
        if s.playback.state() == PlayState::Playing {
            s.playback.toggle();
        }
        match s.playback.step_forward() {
            Ok(true) => {
                let img = s.render_current();
                if let (Some(app), Some(img)) = (app_weak.upgrade(), img) {
                    app.set_preview_frame(img);
                    let fps = s.playback.fps();
                    let total = s.playback.total_frames().unwrap_or(0);
                    sync_frame_display(&app, s.playback.frame_index(), total, fps);
                }
            }
            Ok(false) => {}
            Err(e) => log::error!("Step forward error: {e}"),
        }
        if let Some(app) = app_weak.upgrade() {
            app.set_playing(false);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_step_backward(move || {
        let mut s = state_ref.borrow_mut();
        if s.is_exporting() {
            return;
        }
        if s.playback.state() == PlayState::Playing {
            s.playback.toggle();
        }
        // Step back = seek to current - 1.
        let target = s.playback.frame_index().saturating_sub(2);
        let total = s.playback.total_frames().unwrap_or(1).max(1);
        let fraction = target as f32 / total as f32;
        match s.seek_playback(fraction) {
            Ok(()) => {
                let img = s.render_current();
                if let (Some(app), Some(img)) = (app_weak.upgrade(), img) {
                    app.set_preview_frame(img);
                    let fps = s.playback.fps();
                    let total = s.playback.total_frames().unwrap_or(0);
                    sync_frame_display(&app, s.playback.frame_index(), total, fps);
                }
            }
            Err(e) => log::error!("Step backward error: {e}"),
        }
        if let Some(app) = app_weak.upgrade() {
            app.set_playing(false);
        }
    });

    let cuts_rc = Rc::clone(&state.borrow().cuts);
    let edit_dirty = Rc::clone(&state.borrow().edit.dirty_since);
    register_cut_callbacks(&app, &cuts_rc, &edit_dirty);
    register_scoreboard_callbacks(&app, &state);
    register_queue_callbacks(&app, &state);
    #[cfg(feature = "autocam")]
    register_review_callbacks(&app, &state);
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_framing_tilt_changed(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        s.framing_tilt_deg =
            (app.get_framing_mode() && app.get_framing_tilt_lock()).then(|| app.get_framing_tilt());
        s.clamp_targets();
        s.preview_dirty = true;
    });
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_framing_mode_changed(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let cap = s.export_fov_cap().filter(|_| s.constrained_look_choice());
        let on = app.get_framing_mode();
        s.framing_fov_cap = if on { cap } else { None };
        app.set_framing_fov_cap(cap.unwrap_or(0.0));
        // Start from the saved tilt, else the view's.
        if on {
            let rig_tilt = s
                .bridge
                .as_ref()
                .map_or(0.0, |b| b.renderer().pipeline().viewport().rig_tilt);
            let tilt = s
                .camera_framing
                .pitch_deg
                .map(|p| p as f32)
                .unwrap_or_else(|| s.pose.render_pose(rig_tilt).pitch.to_degrees());
            let tilt = (tilt * 2.0).round() / 2.0;
            app.set_framing_tilt(tilt.clamp(-45.0, 20.0));
        }
        s.framing_tilt_deg = (on && app.get_framing_tilt_lock()).then(|| app.get_framing_tilt());
        s.clamp_targets();
        s.preview_dirty = true;
        sync_framing(&s, &app);
    });
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_left_panel_resized(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        s.user_settings.left_panel_width = app.get_left_panel_width();
        s.user_settings.save();
    });

    let state_ref = Rc::clone(&state);
    app.on_seek(move |fraction| {
        let mut s = state_ref.borrow_mut();
        // Two problems the seek slider creates, both solved by debouncing:
        //
        // 1. Every Rust-driven frame advance sets `current-frame`,
        //    which updates the slider's bound `value`, which fires
        //    `changed(val)`, which calls us. A value delta of 0 is
        //    the echo — we drop it.
        //
        // 2. A user drag emits `changed` on every mouse pixel movement.
        //    Each seek reinits NVDEC (~50ms), and hundreds per second
        //    saturate the GPU. We defer the seek until the fraction
        //    has been stable for `SEEK_DEBOUNCE_MS`, which the timer
        //    tick monitors.
        let total = match s.playback.total_frames() {
            Some(t) if t > 0 => t,
            _ => return,
        };
        let target = ((fraction as f64) * total as f64) as u64;
        if target.abs_diff(s.playback.frame_index()) < 2 {
            // Echo from our own set_current_frame — ignore.
            return;
        }
        s.pending_seek = Some((fraction, Instant::now()));
    });

    // ── Camera / view control callbacks ──
    //
    // These handlers NEVER render synchronously. They only mutate
    // targets (or cheap per-renderer params like blend/rig tilt). The
    // 2ms timer tick reads targets, lerps current toward them, and
    // renders at a capped ~60Hz. This eliminates two problems at once:
    //   1. Per-pixel drag events no longer each trigger a GPU render,
    //      so the UI thread stays responsive to input
    //   2. Pan motion is visually continuous rather than the discrete
    //      jumps from raw input events

    let state_ref = Rc::clone(&state);
    app.on_pan(move |dx_px, dy_px| {
        state_ref.borrow_mut().apply_pan(dx_px, dy_px);
    });

    let state_ref = Rc::clone(&state);
    app.on_zoom(move |delta_deg| {
        state_ref.borrow_mut().apply_zoom(delta_deg);
    });

    let state_ref = Rc::clone(&state);
    app.on_reset_view(move || {
        state_ref.borrow_mut().reset_view();
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_blend_width(move |w| {
        state_ref.borrow_mut().set_blend_width(w);
        // Seam blend is persisted with the calibration, so a change is
        // unsaved work - surface the Save Calibration button.
        if let Some(app) = app_weak.upgrade() {
            app.set_cal_dirty(true);
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_seam_match(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        state_ref
            .borrow_mut()
            .set_seam_match(app.get_seam_match_enabled(), app.get_seam_match_reach());
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_vertical_scale(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        state_ref
            .borrow_mut()
            .set_vertical_scale(app.get_vertical_scale() / 100.0);
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_section_toggled(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        s.user_settings.panel_sections = settings::PanelSections {
            calibration: app.get_section_calibration_open(),
            sync: app.get_section_sync_open(),
            stitching: app.get_section_stitching_open(),
            image: app.get_section_image_open(),
            game_log: app.get_section_game_log_open(),
            field_mask: app.get_section_mask_open(),
        };
        s.user_settings.save();
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_image_adjust(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        s.set_image_adjust(ImageAdjust {
            brightness: app.get_adjust_brightness() / 100.0,
            contrast: app.get_adjust_contrast() / 100.0,
            saturation: app.get_adjust_saturation() / 100.0,
        });
        s.edit.dirty_since.set(Some(Instant::now()));
        sync_image_ui(&s, &app);
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_rig_tilt(move |deg| {
        state_ref.borrow_mut().set_rig_tilt(deg);
        if let Some(app) = app_weak.upgrade() {
            app.set_cal_dirty(true);
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_rig_roll(move |deg| {
        state_ref.borrow_mut().set_rig_roll(deg);
        if let Some(app) = app_weak.upgrade() {
            app.set_cal_dirty(true);
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_sync_offset(move |frames| {
        state_ref.borrow_mut().set_sync_offset(frames);
        if let Some(app) = app_weak.upgrade() {
            app.set_cal_dirty(true);
        }
    });

    let state_ref = Rc::clone(&state);
    app.on_changed_fov(move |deg| {
        state_ref.borrow_mut().set_fov(deg);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_seek_relative(move |secs| {
        let mut s = state_ref.borrow_mut();
        if let Err(e) = s.seek_relative(secs) {
            log::error!("Seek relative error: {e}");
            return;
        }
        let img = s.render_current();
        if let (Some(app), Some(img)) = (app_weak.upgrade(), img) {
            app.set_preview_frame(img);
            let fps = s.playback.fps();
            let total = s.playback.total_frames().unwrap_or(0);
            sync_frame_display(&app, s.playback.frame_index(), total, fps);
        }
    });

    // ── Live calibration editing callbacks ──
    //
    // Each slider writes the corresponding field on the PlaneLayout,
    // pushes the edited layout into the renderer, and flips cal-dirty
    // so the Save button becomes enabled.

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_cal_intersect(move |v| {
        let mut s = state_ref.borrow_mut();
        let Some(mut layout) = s.calibration.as_ref().map(|c| c.layout.clone()) else {
            return;
        };
        layout.intersect = v as f64;
        s.apply_layout(layout);
        if let Some(app) = app_weak.upgrade() {
            app.set_cal_dirty(true);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_cal_camera_axis_offset(move |v| {
        let mut s = state_ref.borrow_mut();
        let Some(mut layout) = s.calibration.as_ref().map(|c| c.layout.clone()) else {
            return;
        };
        layout.camera_axis_offset = v as f64;
        s.apply_layout(layout);
        if let Some(app) = app_weak.upgrade() {
            app.set_cal_dirty(true);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_cal_x_ty(move |v| {
        let mut s = state_ref.borrow_mut();
        let Some(mut layout) = s.calibration.as_ref().map(|c| c.layout.clone()) else {
            return;
        };
        layout.x_ty = v as f64;
        s.apply_layout(layout);
        if let Some(app) = app_weak.upgrade() {
            app.set_cal_dirty(true);
        }
    });

    // One callback for all four rotation sliders: read every slider
    // (degrees) and write the radians the layout stores.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_cal_rotation(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(mut layout) = s.calibration.as_ref().map(|c| c.layout.clone()) else {
            return;
        };
        layout.z_rx = f64::from(app.get_cal_left_roll()).to_radians();
        layout.x_rz = f64::from(app.get_cal_right_roll()).to_radians();
        layout.z_rz = f64::from(app.get_cal_left_tilt()).to_radians();
        layout.x_rx = f64::from(app.get_cal_right_tilt()).to_radians();
        s.apply_layout(layout);
        app.set_cal_dirty(true);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_save_calibration(move || {
        let save_result = state_ref.borrow().save_calibration();
        match save_result {
            Err(e) => {
                log::error!("Save calibration: {e}");
                let mut s = state_ref.borrow_mut();
                if let Some(app) = app_weak.upgrade() {
                    app.set_status_text("Save failed".into());
                    s.toasts.push(Severity::Error, "Save failed", e);
                    crate::toast::sync_to_ui(&s.toasts, &app);
                }
            }
            Ok(()) => {
                let mut s = state_ref.borrow_mut();
                if let Some(app) = app_weak.upgrade() {
                    app.set_status_text("Calibration saved".into());
                    // Clear BOTH dirty flags: the Save button is shown on
                    // `cal-dirty || lens-dirty`, so leaving lens-dirty set
                    // kept the button visible after a successful save.
                    app.set_cal_dirty(false);
                    app.set_lens_dirty(false);
                    s.toasts.push(Severity::Info, "Calibration saved", "");
                    crate::toast::sync_to_ui(&s.toasts, &app);
                }
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_reset_calibration(move || {
        let mut s = state_ref.borrow_mut();
        s.reset_calibration();
        if let (Some(app), Some(layout)) = (app_weak.upgrade(), s.cal_baseline_layout.as_ref()) {
            let rig = s.calibration.as_ref().is_some_and(|c| c.rig.is_some());
            sync_cal_layout_ui(&app, layout, rig);
            app.set_cal_dirty(false);
        }
    });

    // ── Live lens tuning callbacks ──
    //
    // Each slider emits `changed-lens-param` which asks Rust to read
    // the current fx/fy/cx/cy/k1-k4 from the UI properties for the
    // selected camera, build a `CameraParams`, and push it through
    // `update_camera_params`. Cheap per reco-core Batch F.

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_lens_param(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let selected = app.get_lens_selected_camera();
        // Width/height come from the stored calibration (resolution the
        // lens profile was modelled at) and are never user-editable.
        let (left_wh, right_wh) = s
            .bridge
            .as_ref()
            .map(|b| {
                let c = b.renderer().pipeline().calibration();
                (
                    (c.left.width, c.left.height),
                    (c.right.width, c.right.height),
                )
            })
            .unwrap_or(((0, 0), (0, 0)));

        let (left_params, right_params) = match selected.as_str() {
            "right" => {
                let p = reco_core::calibration::CameraParams {
                    fx: app.get_lens_right_fx() as f64,
                    fy: app.get_lens_right_fy() as f64,
                    cx: app.get_lens_right_cx() as f64,
                    cy: app.get_lens_right_cy() as f64,
                    d: [
                        app.get_lens_right_k1() as f64,
                        app.get_lens_right_k2() as f64,
                        app.get_lens_right_k3() as f64,
                        app.get_lens_right_k4() as f64,
                    ],
                    width: right_wh.0,
                    height: right_wh.1,
                };
                (None, Some(p))
            }
            "both" => {
                // Mirror the Left sliders to both cameras. The Both tab
                // only shows the left sliders in the UI; the user's
                // intent is "apply these values to both lenses in
                // lockstep". We also push the mirrored values back into
                // the right-* Slint properties so when the user toggles
                // to Right later the sliders show what got applied.
                app.set_lens_right_fx(app.get_lens_left_fx());
                app.set_lens_right_fy(app.get_lens_left_fy());
                app.set_lens_right_cx(app.get_lens_left_cx());
                app.set_lens_right_cy(app.get_lens_left_cy());
                app.set_lens_right_k1(app.get_lens_left_k1());
                app.set_lens_right_k2(app.get_lens_left_k2());
                app.set_lens_right_k3(app.get_lens_left_k3());
                app.set_lens_right_k4(app.get_lens_left_k4());
                let left = reco_core::calibration::CameraParams {
                    fx: app.get_lens_left_fx() as f64,
                    fy: app.get_lens_left_fy() as f64,
                    cx: app.get_lens_left_cx() as f64,
                    cy: app.get_lens_left_cy() as f64,
                    d: [
                        app.get_lens_left_k1() as f64,
                        app.get_lens_left_k2() as f64,
                        app.get_lens_left_k3() as f64,
                        app.get_lens_left_k4() as f64,
                    ],
                    width: left_wh.0,
                    height: left_wh.1,
                };
                let right = reco_core::calibration::CameraParams {
                    width: right_wh.0,
                    height: right_wh.1,
                    ..left.clone()
                };
                (Some(left), Some(right))
            }
            _ => {
                let p = reco_core::calibration::CameraParams {
                    fx: app.get_lens_left_fx() as f64,
                    fy: app.get_lens_left_fy() as f64,
                    cx: app.get_lens_left_cx() as f64,
                    cy: app.get_lens_left_cy() as f64,
                    d: [
                        app.get_lens_left_k1() as f64,
                        app.get_lens_left_k2() as f64,
                        app.get_lens_left_k3() as f64,
                        app.get_lens_left_k4() as f64,
                    ],
                    width: left_wh.0,
                    height: left_wh.1,
                };
                (Some(p), None)
            }
        };
        // Mirror slider edits into the source-of-truth calibration too, so
        // they survive a preview rebuild / recalibration / save (not just the
        // live renderer).
        if let Some(cal) = s.calibration.as_mut() {
            if let Some(l) = &left_params {
                cal.left = l.clone();
            }
            if let Some(r) = &right_params {
                cal.right = r.clone();
            }
        }
        if let Some(bridge) = s.bridge.as_mut() {
            bridge
                .renderer_mut()
                .update_camera_params(left_params, right_params);
        }
        s.preview_dirty = true;
        app.set_lens_dirty(true);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_reset_lens(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        // Baseline lens params live on the calibration we snapshotted
        // when auto-calibrate completed (see cal_baseline_*_params).
        let (left_base, right_base) = (
            s.cal_baseline_left_params.clone(),
            s.cal_baseline_right_params.clone(),
        );
        if let (Some(left), Some(right)) = (left_base.as_ref(), right_base.as_ref()) {
            set_lens_sliders(&app, left, right);
            if let Some(bridge) = s.bridge.as_mut() {
                bridge
                    .renderer_mut()
                    .update_camera_params(Some(left.clone()), Some(right.clone()));
            }
            s.preview_dirty = true;
            app.set_lens_dirty(false);
        }
    });

    // ── Lens picker callbacks ──

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_lens_search_changed(move |query| {
        let s = state_ref.borrow();
        let (in_w, in_h) = s.playback.input_dimensions().unwrap_or((0, 0));
        let db = reco_calibrate::lens_database::LensDatabase::embedded();
        let results = db.search(query.as_str(), in_w, in_h);
        let model: Vec<slint::SharedString> = results
            .iter()
            .map(|r| {
                slint::SharedString::from(format!(
                    "{} - {} - {}x{}",
                    r.camera, r.lens, r.width, r.height
                ))
            })
            .collect();
        if let Some(app) = app_weak.upgrade() {
            app.set_lens_search_results(slint::ModelRc::new(slint::VecModel::from(model)));
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_lens_pick(move |idx, side| {
        let app_ref = app_weak.upgrade();
        let query = app_ref
            .as_ref()
            .map(|a| a.get_lens_search_query().to_string())
            .unwrap_or_default();
        let mut s = state_ref.borrow_mut();
        let (in_w, in_h) = s.playback.input_dimensions().unwrap_or((0, 0));
        let db = reco_calibrate::lens_database::LensDatabase::embedded();
        let results = db.search(&query, in_w, in_h);
        let idx = idx as usize;
        if idx < results.len() {
            let summary = &results[idx];
            if let Some(params) = db.load_by_summary(summary) {
                let side_str = side.as_str();
                log::info!(
                    "Lens picker: applying {} - {} ({}x{}) to {side_str}",
                    summary.camera,
                    summary.lens,
                    summary.width,
                    summary.height
                );
                let scale_w = in_w as f64 / params.width as f64;
                let scale_h = in_h as f64 / params.height as f64;
                let scaled = reco_core::calibration::CameraParams {
                    width: in_w,
                    height: in_h,
                    fx: params.fx * scale_w,
                    fy: params.fy * scale_h,
                    cx: params.cx * scale_w,
                    cy: params.cy * scale_h,
                    d: params.d,
                };
                let (apply_left, apply_right) = match side_str {
                    "left" => (Some(scaled.clone()), None),
                    "right" => (None, Some(scaled.clone())),
                    _ => (Some(scaled.clone()), Some(scaled.clone())),
                };
                // Write the source-of-truth calibration so the pick survives a
                // preview rebuild, recalibration, and save - not just the live
                // renderer (the bug: picker updated only the renderer).
                if let Some(cal) = s.calibration.as_mut() {
                    if side_str != "right" {
                        cal.left = scaled.clone();
                    }
                    if side_str != "left" {
                        cal.right = scaled.clone();
                    }
                }
                if let Some(bridge) = s.bridge.as_mut() {
                    bridge
                        .renderer_mut()
                        .update_camera_params(apply_left, apply_right);
                }
                s.preview_dirty = true;
                if let Some(app) = app_ref.as_ref() {
                    if side_str != "right" {
                        app.set_lens_left_camera(summary.camera.clone().into());
                        app.set_lens_left_source("Picker".into());
                    }
                    if side_str != "left" {
                        app.set_lens_right_camera(summary.camera.clone().into());
                        app.set_lens_right_source("Picker".into());
                    }
                    set_lens_sliders(app, &scaled, &scaled);
                    app.set_lens_dirty(true);
                    app.set_lens_info_available(true);
                }
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_lens_pick_file(move || {
        let dialog = rfd::FileDialog::new()
            .set_title("Load lens profile JSON")
            .add_filter("JSON", &["json"]);
        if let Some(path) = dialog.pick_file() {
            match reco_calibrate::lens_database::load_from_file(&path) {
                Ok(params) => {
                    let mut s = state_ref.borrow_mut();
                    let (in_w, in_h) = s.playback.input_dimensions().unwrap_or((0, 0));
                    let scale_w = if params.width > 0 {
                        in_w as f64 / params.width as f64
                    } else {
                        1.0
                    };
                    let scale_h = if params.height > 0 {
                        in_h as f64 / params.height as f64
                    } else {
                        1.0
                    };
                    let scaled = reco_core::calibration::CameraParams {
                        width: in_w,
                        height: in_h,
                        fx: params.fx * scale_w,
                        fy: params.fy * scale_h,
                        cx: params.cx * scale_w,
                        cy: params.cy * scale_h,
                        d: params.d,
                    };
                    if let Some(cal) = s.calibration.as_mut() {
                        cal.left = scaled.clone();
                        cal.right = scaled.clone();
                    }
                    if let Some(bridge) = s.bridge.as_mut() {
                        bridge
                            .renderer_mut()
                            .update_camera_params(Some(scaled.clone()), Some(scaled.clone()));
                    }
                    s.preview_dirty = true;
                    if let Some(app) = app_weak.upgrade() {
                        set_lens_sliders(&app, &scaled, &scaled);
                        app.set_lens_dirty(true);
                        app.set_lens_picker_open(false);
                        let name = display_name(&path);
                        app.set_lens_left_camera(name.clone().into());
                        app.set_lens_left_source("File".into());
                        app.set_lens_right_camera(name.into());
                        app.set_lens_right_source("File".into());
                        app.set_lens_info_available(true);
                        s.toasts.push(
                            crate::toast::Severity::Info,
                            "Lens profile loaded",
                            path.display().to_string(),
                        );
                        crate::toast::sync_to_ui(&s.toasts, &app);
                    }
                }
                Err(e) => {
                    log::error!("Failed to load lens profile: {e}");
                    let mut s = state_ref.borrow_mut();
                    if let Some(app) = app_weak.upgrade() {
                        s.toasts.push(
                            crate::toast::Severity::Error,
                            "Failed to load lens profile",
                            e.to_string(),
                        );
                        crate::toast::sync_to_ui(&s.toasts, &app);
                    }
                }
            }
        }
    });

    // Slint's <=> binding updates the use-constrained-look property but
    // does not call back into Rust. Without this notify, AppState's
    // use_constrained_look stays at its initial value forever and the
    // UI checkbox is cosmetic.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_constrained_look(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let new_value = app.get_use_constrained_look();
        let mut s = state_ref.borrow_mut();
        s.use_constrained_look = new_value;
        // Saved with the match; it also decides the export's black edges.
        s.camera_framing.constrained_look = (!new_value).then_some(false);
        s.edit.dirty_since.set(Some(Instant::now()));
        if app.get_framing_mode() {
            s.framing_fov_cap = s.export_fov_cap().filter(|_| new_value);
            app.set_framing_fov_cap(s.framing_fov_cap.unwrap_or(0.0));
        }
        sync_framing(&s, &app);
        // When re-enabling, apply the clamp to the current target so
        // the camera snaps back inside coverage instead of waiting for
        // the next pan/zoom input.
        if new_value {
            s.clamp_targets();
        }
        s.preview_dirty = true;
    });

    // ── Lens preview mode callbacks ──

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_lens_preview(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        s.lens_preview_active = app.get_lens_preview_active();
        s.lens_preview_side = app.get_lens_preview_side().to_string();
        sync_roi_points(&mut s, &app);
        s.preview_dirty = true;
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_lens_correction(move |amount| {
        let mut s = state_ref.borrow_mut();
        let clamped = if amount > 0.5 { 1.0 } else { 0.0 };
        s.lens_correction_amount = clamped;
        if !s.lens_preview_active
            && let Some(bridge) = s.bridge.as_mut()
        {
            bridge
                .renderer_mut()
                .pipeline_mut()
                .set_lens_correction_amount(clamped);
        }
        s.preview_dirty = true;
        if let Some(app) = app_weak.upgrade() {
            app.set_lens_correction_amount(clamped);
            // Lens correction is persisted with the calibration.
            app.set_cal_dirty(true);
        }
    });

    // ── Toast dismissal ──
    //
    // Slint's ToastStack fires `toast-dismissed(id)` when the user
    // clicks the × on a card. Rust removes the matching entry and
    // pushes the refreshed list back to Slint.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_toast_dismissed(move |id| {
        let mut s = state_ref.borrow_mut();
        s.toasts.dismiss(id);
        if let Some(app) = app_weak.upgrade() {
            crate::toast::sync_to_ui(&s.toasts, &app);
        }
    });

    // ── Export dialog callbacks ──
    //
    // "Open" populates default values from current state (blend width
    // from preview, output path blank so user must pick one). "Start"
    // spawns a background thread running StitchJob; progress flows
    // back via invoke_from_event_loop so Slint properties stay on the
    // UI thread. "Cancel" flips the AtomicBool the job polls.

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    {
        let app_weak = app.as_weak();
        let state_ref = Rc::clone(&state);
        app.on_refresh_detections_status(move || {
            if let (Some(app), Ok(s)) = (app_weak.upgrade(), state_ref.try_borrow()) {
                refresh_detections_status(&app, &s);
            }
        });
    }
    app.on_open_export_dialog(move || {
        let mut s = state_ref.borrow_mut();
        if let Some(app) = app_weak.upgrade() {
            seed_export_panel(&mut s, &app);
            let clip_secs = if s.playback.fps() > 0.0 {
                s.playback.total_frames().unwrap_or(0) as f32 / s.playback.fps() as f32
            } else {
                0.0
            };
            app.set_clip_duration_secs(clip_secs);
            if app.get_export_end_secs() == 0.0 {
                app.set_export_end_secs(clip_secs);
            }
            refresh_detections_status(&app, &s);
            app.set_export_dialog_open(true);
        }
    });

    let app_weak = app.as_weak();
    app.on_pick_export_output(move || {
        let dialog = rfd::FileDialog::new()
            .set_title("Export stitched video to…")
            .add_filter("MP4", &["mp4"])
            .add_filter("MOV", &["mov"])
            .add_filter("MKV", &["mkv"]);
        if let Some(mut path) = dialog.save_file() {
            // Ensure an extension — ffmpeg picks muxer by extension.
            if path.extension().is_none() {
                path.set_extension("mp4");
            }
            if let Some(app) = app_weak.upgrade() {
                app.set_export_output_path(path.to_string_lossy().to_string().into());
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_export_model(move || {
        let dialog = rfd::FileDialog::new()
            .set_title("Select YOLO ONNX model")
            .add_filter("ONNX", &["onnx"]);
        if let Some(path) = dialog.pick_file()
            && let Some(app) = app_weak.upgrade()
        {
            app.set_export_model_path(path.to_string_lossy().to_string().into());
            // Remember across sessions so the user doesn't re-pick
            // the same ONNX every run. Save is best-effort.
            let mut s = state_ref.borrow_mut();
            s.user_settings.ai_model_path = Some(path);
            s.user_settings.save();
        }
    });

    // Planned camera framing from the preview's current view.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_use_view_as(move |kind| {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut fov = f64::from(s.pose.current_fov_deg());
        if let Some(cap) = s.export_fov_cap()
            && s.constrained_look_choice()
        {
            fov = fov.min(f64::from(cap));
        }
        // The tilt as rendered: the renderer's frame is the level one (see
        // reco_core::lens::rig_correction::RigLevel).
        let rig_tilt = s
            .bridge
            .as_ref()
            .map_or(0.0, |b| b.renderer().pipeline().viewport().rig_tilt);
        let pitch = match s.framing_tilt_deg {
            Some(t) => f64::from(t),
            None => f64::from(s.pose.render_pose(rig_tilt).pitch.to_degrees()),
        };
        let what = match kind.as_str() {
            "tightest" => {
                s.camera_framing.tightest_fov_deg = Some(fov);
                "tightest"
            }
            "widest" => {
                s.camera_framing.widest_fov_deg = Some(fov);
                "widest"
            }
            _ => {
                s.camera_framing.preferred_fov_deg = Some(fov);
                "preferred"
            }
        };
        s.camera_framing.pitch_deg = Some(pitch);
        log::info!("Framing: {what} view {fov:.1} deg, tilt {pitch:+.1} deg");
        s.edit.dirty_since.set(Some(Instant::now()));
        sync_framing(&s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_clear_framing(move || {
        let mut s = state_ref.borrow_mut();
        // The constrained-look choice is not a view: it stays.
        s.camera_framing = edit_file::CameraFraming {
            constrained_look: s.camera_framing.constrained_look,
            ..Default::default()
        };
        s.edit.dirty_since.set(Some(Instant::now()));
        if let Some(app) = app_weak.upgrade() {
            sync_framing(&s, &app);
        }
    });

    // An edit file made for other videos: apply it anyway, or keep it as
    // a backup and start a new edit.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_edit_use_anyway(move || {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let (Some(file), Some(path)) = (s.edit.pending.take(), s.edit.source.clone()) else {
            return;
        };
        apply_edit(&mut s, &app, &file, &path);
        s.edit.writable = true;
        s.edit.backup_first = true;
        // Save it for these videos now (the old file is backed up first).
        s.edit.dirty_since.set(Some(Instant::now()));
        app.set_edit_mismatch_text("".into());
        log::info!("Edit file {} applied to other videos", path.display());
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_edit_start_new(move || {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let Some(path) = s.edit.source.clone() else {
            return;
        };
        match edit_file::backup(&path) {
            Ok(to) => {
                let name = to
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                log::info!("Kept {} as {}", path.display(), to.display());
                s.edit.pending = None;
                s.edit.writable = true;
                app.set_edit_mismatch_text("".into());
                s.toasts.push(
                    Severity::Info,
                    "New edit",
                    format!("The old edit is kept as {name}."),
                );
            }
            Err(e) => {
                s.toasts
                    .push(Severity::Warn, "Could not keep the old edit", e);
            }
        }
        crate::toast::sync_to_ui(&s.toasts, &app);
    });

    // Game log from the phone app: find its sync tones, then cut.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_import_game_log(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let (inputs, dir) = {
            let s = state_ref.borrow();
            if s.game_log_job.is_some() {
                return;
            }
            (
                s.left_input.clone().zip(s.right_input.clone()),
                s.edit
                    .source
                    .as_ref()
                    .and_then(|p| p.parent())
                    .map(Path::to_path_buf),
            )
        };
        let Some((left, right)) = inputs else {
            return;
        };
        let mut dialog = rfd::FileDialog::new()
            .set_title("Import game log")
            .add_filter("Game log", &["json"]);
        if let Some(d) = dir {
            dialog = dialog.set_directory(d);
        }
        let Some(path) = dialog.pick_file() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let parsed = std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|t| game_log::GameLog::parse(&t));
        let log = match parsed {
            Ok(log) => log,
            Err(e) => {
                s.toasts.push(
                    Severity::Warn,
                    "Could not import the game log",
                    format!("{}: {e}", path.display()),
                );
                crate::toast::sync_to_ui(&s.toasts, &app);
                return;
            }
        };
        let file = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        log::info!("Importing game log {}: {}", path.display(), log.summary());
        let weak = app.as_weak();
        s.game_log_job = Some(game_log::start_scan(
            &left,
            &right,
            log,
            file,
            move |text| {
                let weak = weak.clone();
                slint::invoke_from_event_loop(move || {
                    if let Some(app) = weak.upgrade() {
                        app.set_game_log_progress(text.into());
                    }
                })
                .ok();
            },
        ));
        app.set_game_log_running(true);
        app.set_game_log_progress("Starting...".into());
    });

    let state_ref = Rc::clone(&state);
    app.on_cancel_game_log(move || {
        if let Some(job) = state_ref.borrow().game_log_job.as_ref() {
            job.cancel.store(true, Ordering::Relaxed);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_remove_game_log(move || {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let Some(entry) = s.game_log.take() else {
            return;
        };
        let detail = undo_game_log(&s, &app, &entry);
        log::info!("Game log {} removed: {detail}", entry.file);
        s.edit.dirty_since.set(Some(Instant::now()));
        sync_game_log_ui(&s, &app);
        app.set_game_log_note(slint::SharedString::new());
        s.toasts.push(Severity::Info, "Game log removed", detail);
        crate::toast::sync_to_ui(&s.toasts, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_game_log_line_up(move |index| {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let secs = playhead_secs(&s);
        let Some(entry) = s.game_log.as_mut() else {
            return;
        };
        let Some(event) = usize::try_from(index)
            .ok()
            .and_then(|i| entry.log.events.get(i))
        else {
            return;
        };
        let what = entry.log.describe(event);
        let ms = event.ms as f64;
        match game_log::line_up(&mut entry.recordings, secs, ms) {
            Some(i) => {
                // Recordings placed by the camera's clock follow.
                game_log::place(&entry.log, &mut entry.recordings);
                log::info!(
                    "Game log: recording {} lined up ({what} at {secs:.2}s)",
                    i + 1
                );
                apply_game_log(&mut s, &app);
            }
            None => {
                s.toasts.push(
                    Severity::Warn,
                    "Can't line up here",
                    "Move the playhead into the videos first.",
                );
                crate::toast::sync_to_ui(&s.toasts, &app);
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_game_log_apply(move |after, before, min| {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let padding = game_log::Padding {
            after_pause_secs: f64::from(after.max(0.0)),
            before_resume_secs: f64::from(before.max(0.0)),
            min_stoppage_secs: f64::from(min.max(0.0)),
        };
        let Some(entry) = s.game_log.as_mut() else {
            return;
        };
        entry.padding = padding;
        s.user_settings.game_log_padding = Some(padding);
        s.user_settings.save();
        apply_game_log(&mut s, &app);
    });

    // Auto sync: measure the camera sync per recording in the background.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_auto_sync(move || {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let (Some(left), Some(right)) = (s.left_input.clone(), s.right_input.clone()) else {
            return;
        };
        if s.sync_job.is_some() {
            return;
        }
        let base = s.calibration.as_ref().map_or(0, |c| c.sync_offset);
        let roi = s
            .field_masks
            .first()
            .map(|c| c.roi.clone())
            .or_else(|| s.calibration.as_ref().and_then(|c| c.field_roi.clone()));
        let weak = app.as_weak();
        s.sync_job = Some(recording_sync::start(
            &left,
            &right,
            roi,
            base,
            move |text| {
                let weak = weak.clone();
                slint::invoke_from_event_loop(move || {
                    if let Some(app) = weak.upgrade() {
                        app.set_sync_progress(text.into());
                    }
                })
                .ok();
            },
        ));
        app.set_sync_running(true);
        app.set_sync_progress("Starting...".into());
        log::info!("Auto sync started");
    });

    let state_ref = Rc::clone(&state);
    app.on_cancel_sync(move || {
        if let Some(job) = state_ref.borrow().sync_job.as_ref() {
            job.cancel.store(true, Ordering::Relaxed);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_set_recording_sync(move |index, frames| {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let Some(entry) = s.recording_sync.get_mut(index as usize) else {
            return;
        };
        if entry.offset == i64::from(frames) {
            return;
        }
        entry.offset = i64::from(frames);
        log::info!("Recording {} sync set to {frames} frames", index + 1);
        s.edit.dirty_since.set(Some(Instant::now()));
        sync_recording_rows(&s, &app);
        s.apply_recording_sync();
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_clear_recording_sync(move || {
        let mut s = state_ref.borrow_mut();
        s.recording_sync.clear();
        s.edit.dirty_since.set(Some(Instant::now()));
        if let Some(app) = app_weak.upgrade() {
            sync_recording_rows(&s, &app);
        }
        s.apply_recording_sync();
        log::info!("Camera sync per recording cleared");
    });

    let app_weak = app.as_weak();
    app.on_apply_plan_style(move |style| {
        if let Some(app) = app_weak.upgrade()
            && let Some((steady, crisp)) = crate::export::PlannedUi::style_values(style.as_str())
        {
            app.set_export_plan_steady(steady);
            app.set_export_plan_crisp(crisp);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_remove_field_mask(move |index| {
        let mut s = state_ref.borrow_mut();
        let index = index as usize;
        if index >= s.field_masks.len() {
            return;
        }
        let removed = s.field_masks.remove(index);
        log::info!("Removed field mask from {:.2}s", removed.start_secs);
        s.edit.dirty_since.set(Some(Instant::now()));
        if let Some(app) = app_weak.upgrade() {
            sync_field_masks(&mut s, &app);
            let note = if s.field_masks.is_empty() {
                "The calibration's mask applies again.".to_string()
            } else {
                format!("{} mask(s) left.", s.field_masks.len())
            };
            s.toasts.push(
                Severity::Info,
                "Field mask removed",
                format!(
                    "Removed the mask from {}. {note}",
                    format_clock(removed.start_secs)
                ),
            );
            crate::toast::sync_to_ui(&s.toasts, &app);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_export_player_model(move || {
        let dialog = rfd::FileDialog::new()
            .set_title("Select YOLO ONNX model for players")
            .add_filter("ONNX", &["onnx"]);
        if let Some(path) = dialog.pick_file()
            && let Some(app) = app_weak.upgrade()
        {
            app.set_export_player_model_path(path.to_string_lossy().to_string().into());
            let mut s = state_ref.borrow_mut();
            s.user_settings.ai_player_model_path = Some(path);
            s.user_settings.save();
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_clear_export_player_model(move || {
        if let Some(app) = app_weak.upgrade() {
            app.set_export_player_model_path("".into());
        }
        let mut s = state_ref.borrow_mut();
        s.user_settings.ai_player_model_path = None;
        s.user_settings.save();
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_export_ball_crop_model(move || {
        let dialog = rfd::FileDialog::new()
            .set_title("Select small (640) YOLO ONNX ball model for crop tracking")
            .add_filter("ONNX", &["onnx"]);
        if let Some(path) = dialog.pick_file()
            && let Some(app) = app_weak.upgrade()
        {
            app.set_export_ball_crop_model_path(path.to_string_lossy().to_string().into());
            let mut s = state_ref.borrow_mut();
            s.user_settings.ai_ball_crop_model_path = Some(path);
            s.user_settings.save();
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_clear_export_ball_crop_model(move || {
        if let Some(app) = app_weak.upgrade() {
            app.set_export_ball_crop_model_path("".into());
        }
        let mut s = state_ref.borrow_mut();
        s.user_settings.ai_ball_crop_model_path = None;
        s.user_settings.save();
    });

    let app_weak = app.as_weak();
    app.on_apply_panner_preset(move |name| {
        #[cfg(feature = "autocam")]
        if let Some(app) = app_weak.upgrade() {
            use reco_autocam::panners::{ClusterMode, FieldPannerConfig, FramingMode};
            let cfg = FieldPannerConfig::from_preset_name(name.as_str()).unwrap_or_default();
            let framing = if cfg.framing == FramingMode::FrameAll {
                "frame_all"
            } else {
                "action"
            };
            let cluster = match cfg.cluster_mode {
                ClusterMode::TrimmedMean => "trimmed_mean",
                ClusterMode::MostInFrame => "most_in_frame",
                ClusterMode::Density => "density",
            };
            app.set_export_framing(framing.into());
            app.set_export_cluster_mode(cluster.into());
            app.set_export_lock_pitch(cfg.lock_pitch);
            // The engine works in radians; the GUI shows degrees.
            app.set_export_cluster_bandwidth_deg(cfg.cluster_bandwidth_rad.to_degrees());
            app.set_export_dead_zone_deg(cfg.dead_zone_rad.to_degrees());
            app.set_export_ball_weight(cfg.ball_weight);
            app.set_export_ball_reach_deg(cfg.ball_max_dist_from_cluster.to_degrees());
            app.set_export_max_pan_speed_deg(cfg.max_velocity_rad_per_sec.to_degrees());
            app.set_export_fov_tight(cfg.fov_tight);
            app.set_export_fov_wide(cfg.fov_wide);
            app.set_export_fov_default(cfg.fov_default);
        }
        #[cfg(not(feature = "autocam"))]
        let _ = (&app_weak, &name);
    });
    // Fill the panner controls from the initial preset, so they show the
    // engine's own values rather than the UI file's approximations.
    app.invoke_apply_panner_preset(app.get_export_panner_preset());

    // Export profiles: choose, save as, update, delete.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_profile_select(move |name| {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        match profiles::load(&name) {
            Ok(p) => {
                let views = p.apply(&app);
                views.set_in(&mut s.camera_framing);
                s.profile_base = Some(p);
                s.user_settings.export_profile = Some(name.to_string());
                s.user_settings.save();
                log::info!("Export profile '{name}' chosen");
                sync_framing(&s, &app);
                sync_profiles(&s, &app);
                refresh_detections_status(&app, &s);
            }
            Err(e) => {
                log::warn!("Export profile '{name}': {e}");
                app.set_profile_error(e.into());
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_profile_save_as(move |name| {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let name = match profiles::clean_name(&name) {
            Ok(n) => n,
            Err(e) => {
                app.set_profile_error(e.into());
                return;
            }
        };
        let p = profiles::ExportProfile::capture(&app, profiles::ViewFovs::of(&s.camera_framing));
        match profiles::save(&name, &p) {
            Ok(()) => {
                log::info!("Export profile '{name}' saved");
                s.profile_base = Some(p);
                s.user_settings.export_profile = Some(name);
                s.user_settings.save();
                app.set_profile_error("".into());
                app.set_profile_naming(false);
                sync_profiles(&s, &app);
            }
            Err(e) => app.set_profile_error(e.into()),
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_profile_update(move || {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let Some(name) = s.user_settings.export_profile.clone() else {
            return;
        };
        let p = profiles::ExportProfile::capture(&app, profiles::ViewFovs::of(&s.camera_framing));
        match profiles::save(&name, &p) {
            Ok(()) => {
                log::info!("Export profile '{name}' updated");
                s.profile_base = Some(p);
                app.set_profile_error("".into());
                sync_profiles(&s, &app);
            }
            Err(e) => app.set_profile_error(e.into()),
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_profile_delete(move || {
        let mut s = state_ref.borrow_mut();
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let Some(name) = s.user_settings.export_profile.clone() else {
            return;
        };
        match profiles::delete(&name) {
            Ok(()) => {
                log::info!("Export profile '{name}' deleted");
                s.profile_base = None;
                s.user_settings.export_profile = None;
                s.user_settings.save();
                app.set_profile_error("".into());
                sync_profiles(&s, &app);
            }
            Err(e) => app.set_profile_error(e.into()),
        }
    });

    // Unsaved calibration changes at export: save, save as a new file,
    // or revert to the saved file - then export. Or cancel.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_export_cal_choice(move |choice| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        app.set_export_cal_changes("".into());
        let mut s = state_ref.borrow_mut();
        let saved_to = match choice.as_str() {
            "save" => s
                .calibration_path
                .clone()
                .map(|p| (p, s.save_calibration())),
            "save_as" => {
                let current = s.calibration_path.clone();
                let mut dialog = rfd::FileDialog::new()
                    .set_title("Save calibration as")
                    .add_filter("JSON", &["json"]);
                if let Some(p) = current.as_ref() {
                    if let Some(dir) = p.parent() {
                        dialog = dialog.set_directory(dir);
                    }
                    let stem = p.file_stem().map_or_else(
                        || "calibration".to_string(),
                        |s| s.to_string_lossy().into_owned(),
                    );
                    dialog = dialog.set_file_name(format!("{stem}_edited.json"));
                }
                let Some(path) = dialog.save_file() else {
                    return; // dialog cancelled: no export
                };
                Some((path.clone(), s.save_calibration_to(&path)))
            }
            "revert" => {
                // Reload the saved file (as picking it again would).
                log::info!("Export: reverting the calibration to the saved file");
                if s.bridge.is_some() {
                    s.unload_pipeline();
                    app.set_files_loaded(false);
                }
                s.cal_export_ok = true;
                drop(s);
                try_init_and_update(&state_ref, &app_weak);
                app.set_cal_dirty(false);
                app.set_lens_dirty(false);
                start_or_queue_after_cal_choice(&app);
                return;
            }
            _ => return, // cancel
        };
        match saved_to {
            Some((path, Ok(()))) => {
                if s.calibration_path.as_ref() != Some(&path) {
                    app.set_calibration_path(display_name(&path).into());
                    s.user_settings.push_calibration(path.clone());
                    sync_recent_paths(&s.user_settings, &app);
                    s.calibration_path = Some(path);
                }
                app.set_cal_dirty(false);
                app.set_lens_dirty(false);
                s.cal_export_ok = true;
                drop(s);
                start_or_queue_after_cal_choice(&app);
            }
            Some((_, Err(e))) => {
                log::error!("Save calibration: {e}");
                app.set_export_error_text(format!("Calibration not saved: {e}").into());
            }
            None => app.set_export_error_text("No calibration file to save to".into()),
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_start_export(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        if s.export_thread.is_some() {
            log::warn!("Export already running, ignoring start request");
            return;
        }
        if let Some(job) = snapshot_export(&mut s, &app, false) {
            launch_export(&mut s, &app, job);
        }
    });

    let state_ref = Rc::clone(&state);
    app.on_cancel_export(move || {
        let s = state_ref.borrow();
        log::info!("Cancel requested");
        s.export_interrupted.store(true, Ordering::Relaxed);
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_toggle_recording(move |codec, quality| {
        let mut s = state_ref.borrow_mut();
        if s.is_recording() {
            if let Some((path, frames)) = s.stop_recording()
                && let Some(app) = app_weak.upgrade()
            {
                app.set_recording(false);
                app.set_last_output_path(path.display().to_string().into());
                s.toasts.push_with_ttl(
                    crate::toast::Severity::Info,
                    "Recording saved",
                    format!("{frames} frames\n{}", path.display()),
                    Duration::from_secs(8),
                );
                crate::toast::sync_to_ui(&s.toasts, &app);
            }
        } else {
            match s.start_recording(codec.as_str(), quality.as_str()) {
                Ok(path) => {
                    if let Some(app) = app_weak.upgrade() {
                        app.set_recording(true);
                        s.toasts.push(
                            crate::toast::Severity::Info,
                            "Recording started",
                            path.display().to_string(),
                        );
                        crate::toast::sync_to_ui(&s.toasts, &app);
                    }
                }
                Err(e) => {
                    log::error!("Recording failed: {e}");
                    if let Some(app) = app_weak.upgrade() {
                        s.toasts
                            .push(crate::toast::Severity::Error, "Recording failed", e);
                        crate::toast::sync_to_ui(&s.toasts, &app);
                    }
                }
            }
        }
    });

    app.on_show_in_folder(move |path| {
        let path = PathBuf::from(path.as_str());
        let folder = path.parent().unwrap_or(&path);
        if let Err(e) = open::that(folder) {
            log::error!("Failed to open folder: {e}");
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    {
        let app_weak = app.as_weak();
        let state_ref = Rc::clone(&state);
        app.on_answer_session_reload(move |accept| {
            if let Some(app) = app_weak.upgrade() {
                app.set_reload_dialog_open(false);
            }
            let pending = state_ref.borrow_mut().pending_reload.take();
            match pending {
                Some(p) if accept => apply_session_reload(&state_ref, &app_weak, p),
                Some(p) => log::info!("Session reload from {} declined", p.edit_path.display()),
                None => {}
            }
            try_init_and_update(&state_ref, &app_weak);
        });
    }

    app.on_submit_bug_report(move |user_message, contact, include_logs| {
        let mut s = state_ref.borrow_mut();
        let msg = user_message.to_string();
        let contact_str = contact.to_string();

        let report = if include_logs {
            let sys_report = build_bug_report(&s, &app_weak);
            format!(
                "## User description\n{msg}\n\n## Contact\n{}\n\n{sys_report}",
                if contact_str.trim().is_empty() {
                    "(not provided)"
                } else {
                    contact_str.trim()
                }
            )
        } else {
            format!(
                "## User description\n{msg}\n\n## Contact\n{}",
                if contact_str.trim().is_empty() {
                    "(not provided)"
                } else {
                    contact_str.trim()
                }
            )
        };

        // Always try to send via telemetry (even without opt-in -
        // bug reports are an explicit user action, not passive tracking).
        let cid = s
            .user_settings
            .telemetry_client_id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let client = s.telemetry.get_or_insert_with(|| {
            log::info!("Creating one-shot telemetry client for bug report");
            telemetry_client::TelemetryClient::new(cid)
        });
        client.bug_report(&report);

        // Save contact for next time
        if !contact_str.trim().is_empty() {
            s.user_settings
                .telemetry_client_id
                .get_or_insert_with(|| uuid::Uuid::new_v4().to_string());
            s.user_settings.save();
        }

        let _ = arboard::Clipboard::new().and_then(|mut cb| cb.set_text(report));

        s.toasts.push(
            crate::toast::Severity::Info,
            "Report sent",
            "Thank you! Your report has been sent to the developer.",
        );

        if let Some(app) = app_weak.upgrade() {
            crate::toast::sync_to_ui(&s.toasts, &app);
        }
    });

    // ── Playback timer ──

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    let timer = slint::Timer::default();
    let update_check = Arc::clone(&update_result);
    timer.start(
        slint::TimerMode::Repeated,
        std::time::Duration::from_millis(TICK_INTERVAL_MS as u64),
        move || {
            // Dev/test preload (RECO_AUTOLOAD): fire once, after the GPU
            // device has been captured by the rendering notifier.
            #[cfg(feature = "automation")]
            {
                let ready = {
                    let s = state_ref.borrow();
                    s.autoload.is_some() && s.shared_gpu.is_some()
                };
                if ready {
                    let spec = state_ref.borrow_mut().autoload.take();
                    if let Some(spec) = spec {
                        run_autoload(&state_ref, &app_weak, spec);
                    }
                }
            }

            let mut s = state_ref.borrow_mut();

            // Save trim/cut edits once they have been idle a moment.
            if s.edit.dirty_since.get().is_some_and(|t| t.elapsed() >= EDIT_SAVE_DEBOUNCE)
                && let Some(app) = app_weak.upgrade()
            {
                flush_edit_file(&mut s, &app);
            }
            if let Some(app) = app_weak.upgrade() {
                sync_active_mask(&mut s, &app);
                if app.get_export_dialog_open() {
                    refresh_profile_modified(&s, &app);
                }
            }

            // Check for update notification from the background thread.
            if let Ok(mut guard) = update_check.try_lock()
                && let Some(tag) = guard.take()
                && let Some(app) = app_weak.upgrade()
            {
                        let url = format!(
                            "https://github.com/reco-project/video-stitcher/releases/tag/{tag}"
                        );
                        s.toasts.push_with_ttl(
                            Severity::Info,
                            format!("Update available: {tag}"),
                            "Opening download page in your browser.",
                            Duration::from_secs(30),
                        );
                        log::info!("Toast pushed for update {tag}");
                        crate::toast::sync_to_ui(&s.toasts, &app);
                        let _ = open::that(&url);
            }

            // Auto sync finished?
            if let Some(job) = s.sync_job.as_ref()
                && let Ok(result) = job.rx.try_recv()
            {
                let cancelled = job.cancel.load(Ordering::Relaxed);
                s.sync_job = None;
                if let Some(app) = app_weak.upgrade() {
                    app.set_sync_running(false);
                    match result {
                        Ok(entries) if !cancelled && !entries.is_empty() => {
                            let shown: Vec<String> = entries
                                .iter()
                                .map(|e| format!("{:+}", e.offset))
                                .collect();
                            log::info!("Auto sync: offsets per recording {}", shown.join(", "));
                            s.recording_sync = entries;
                            s.edit.dirty_since.set(Some(Instant::now()));
                            sync_recording_rows(&s, &app);
                            s.apply_recording_sync();
                            app.set_status_text(
                                format!("Camera sync measured for {} recording(s)", shown.len())
                                    .into(),
                            );
                        }
                        Ok(_) => app.set_status_text("Auto sync cancelled".into()),
                        Err(e) => {
                            log::warn!("Auto sync failed: {e}");
                            app.set_status_text(format!("Auto sync failed: {e}").into());
                        }
                    }
                }
            }

            // Mask editor frames decoded?
            if let Some(frames) = s.mask_frames_rx.as_ref().and_then(|rx| rx.try_recv().ok())
                && let Some(app) = app_weak.upgrade()
            {
                s.mask_frames_rx = None;
                show_mask_editor(&mut s, &app, frames);
            }

            // Game log: tone search finished?
            let finished = s
                .game_log_job
                .as_ref()
                .and_then(|j| j.rx.try_recv().ok());
            if let Some(result) = finished
                && let Some(job) = s.game_log_job.take()
                && let Some(app) = app_weak.upgrade()
            {
                app.set_game_log_running(false);
                match result {
                    Ok(mut recordings) => {
                        game_log::place(&job.log, &mut recordings);
                        let heard: usize = recordings.iter().map(|r| r.tones.len()).sum();
                        log::info!(
                            "Game log {}: {} recording(s), {heard} sync tone(s) heard",
                            job.file,
                            recordings.len()
                        );
                        // Cuts made from a log imported before are replaced;
                        // the same log again keeps the ones changed by hand.
                        let old_cuts = match s.game_log.take() {
                            Some(old) if old.log.created_ms == job.log.created_ms => old.cuts,
                            Some(old) => {
                                undo_game_log(&s, &app, &old);
                                Vec::new()
                            }
                            None => Vec::new(),
                        };
                        let padding = s.user_settings.game_log_padding.unwrap_or_default();
                        s.game_log = Some(game_log::GameLogEntry {
                            file: job.file,
                            log: job.log,
                            recordings,
                            padding,
                            cuts: old_cuts,
                            scoreboard: Default::default(),
                        });
                        apply_game_log(&mut s, &app);
                    }
                    Err(e) => {
                        log::warn!("Game log import failed: {e}");
                        if !job.cancel.load(Ordering::Relaxed) {
                            s.toasts
                                .push(Severity::Warn, "Could not import the game log", e);
                            crate::toast::sync_to_ui(&s.toasts, &app);
                        }
                    }
                }
            }

            // Poll for calibration results from the background thread.
            if let Some(rx) = &s.cal_rx
                && let Ok(result) = rx.try_recv()
            {
                s.cal_rx = None;
                handle_calibration_result(result, &mut s, &app_weak);
                return;
            }

            // Poll the export worker for completion.
            if let Some(rx) = &s.export_rx
                && let Ok((outcome, notice)) = rx.try_recv()
            {
                s.export_rx = None;
                // The fast-decode worker crashed and the export was redone
                // with standard decode.
                if let Some(notice) = notice {
                    s.toasts
                        .push(Severity::Warn, "Fast decode stopped unexpectedly", notice);
                }
                if let Some(h) = s.export_thread.take() {
                    let _ = h.join();
                }
                // A queued export: record how it went.
                if let Some(id) = s.queue_current.take() {
                    let status = crate::export_queue::JobStatus::of(&outcome);
                    log::info!("Export queue: job {id} {}", status.key());
                    if let Some(j) = s.export_queue.get_mut(id) {
                        j.status = status;
                    }
                    s.export_queue.save();
                }
                let queue_goes_on =
                    s.queue_running && !s.queue_stop && s.export_queue.waiting() > 0;
                // Rebuild the preview from the in-memory calibration, on any
                // outcome (not between queued exports: the next one would
                // release it again).
                if !queue_goes_on
                    && let Some(cal) = s.calibration.clone()
                {
                    match s.init_with_calibration(cal) {
                        Ok(_) => {
                            s.preview_dirty = true;
                            log::info!("Rebuilt live preview after export");
                        }
                        Err(e) => log::warn!("Failed to rebuild preview after export: {e}"),
                    }
                }
                if let Some(app) = app_weak.upgrade() {
                    app.set_export_in_progress(false);
                    app.set_export_progress(0.0);
                    match outcome {
                        ExportOutcome::Ok(frames, path) => {
                            app.set_export_status_text("".into());
                            app.set_status_text(
                                format!("Export complete: {frames} frames -> {}", path.display(),)
                                    .into(),
                            );
                            app.set_last_output_path(path.display().to_string().into());
                            if let Some(ref t) = s.telemetry {
                                let fps = s.playback.fps();
                                let dur = if fps > 0.0 { frames as f64 / fps } else { 0.0 };
                                let codec = app.get_export_codec().to_string();
                                t.export_complete(frames, dur, &codec);
                            }
                            s.toasts.push(
                                Severity::Info,
                                "Export complete",
                                format!("{frames} frames to {}", path.display()),
                            );
                            crate::toast::sync_to_ui(&s.toasts, &app);

                            // Repeat-export driver: measure VRAM now that the
                            // preview has been rebuilt (the steady state between
                            // runs), then either trigger the next export or quit.
                            // A leak shows up as `used` that never returns to the
                            // baseline logged at startup. Deferred via single_shot
                            // so the next start_export runs after this borrow of
                            // `s` is released (start_export borrows it too).
                            #[cfg(feature = "automation")]
                            if s.auto_export_mode {
                                s.auto_export_done += 1;
                                let done = s.auto_export_done;
                                let total = s.auto_export_total;
                                let vram = autoexport_vram();
                                if done < total {
                                    log::info!(
                                        "RECO_AUTOEXPORT: run {done}/{total} complete, {vram}; starting next"
                                    );
                                    let base = s.auto_export_base.clone();
                                    let app_w = app_weak.clone();
                                    slint::Timer::single_shot(
                                        std::time::Duration::from_millis(800),
                                        move || {
                                            if let Some(app) = app_w.upgrade() {
                                                if let Some(base) = base {
                                                    let out = autoexport_run_path(&base, done + 1);
                                                    app.set_export_output_path(
                                                        out.display().to_string().into(),
                                                    );
                                                }
                                                app.invoke_start_export();
                                            }
                                        },
                                    );
                                } else {
                                    log::info!(
                                        "RECO_AUTOEXPORT: all {total} runs complete, final {vram}; quitting"
                                    );
                                    slint::Timer::single_shot(
                                        std::time::Duration::from_millis(1500),
                                        || {
                                            let _ = slint::quit_event_loop();
                                        },
                                    );
                                }
                            }
                        }
                        ExportOutcome::Cancelled => {
                            app.set_export_status_text("".into());
                            app.set_status_text("Export cancelled".into());
                            #[cfg(feature = "automation")]
                            if s.auto_export_mode {
                                log::warn!(
                                    "RECO_AUTOEXPORT: run cancelled, {}; quitting",
                                    autoexport_vram()
                                );
                                slint::Timer::single_shot(
                                    std::time::Duration::from_millis(1000),
                                    || {
                                        let _ = slint::quit_event_loop();
                                    },
                                );
                            }
                        }
                        ExportOutcome::Failed(err) => {
                            app.set_export_status_text("".into());
                            let crate::export::ExportFailure {
                                title,
                                body,
                                detail,
                            } = err;
                            // Build the detailed status now (body is moved into
                            // the toast below) and apply it AFTER sync_to_ui,
                            // whose status-bar fallback would otherwise replace
                            // it with the generic toast title.
                            let status = format!("Export failed - {body}");
                            let msg = detail;
                            if let Some(ref t) = s.telemetry {
                                let codec = app.get_export_codec().to_string();
                                t.export_error(&msg, &codec);
                            }
                            s.toasts.push(Severity::Error, title, body);
                            crate::toast::sync_to_ui(&s.toasts, &app);
                            app.set_status_text(status.into());
                            #[cfg(feature = "automation")]
                            if s.auto_export_mode {
                                log::warn!(
                                    "RECO_AUTOEXPORT: run failed ({msg}), {}; quitting",
                                    autoexport_vram()
                                );
                                slint::Timer::single_shot(
                                    std::time::Duration::from_millis(1000),
                                    || {
                                        let _ = slint::quit_event_loop();
                                    },
                                );
                            }
                        }
                    }
                    // A running queue goes on with the next export (or
                    // finishes).
                    if s.queue_running {
                        run_next_queued(&mut s, &app);
                    }
                }
                return;
            }

            // Finalizing is now signaled explicitly by the export thread
            // via StitchJob::on_finalizing(), no timer heuristic needed.

            // Persist window size, debounced (Tier 3d).
            if let Some(app) = app_weak.upgrade() {
                let size = app.window().size();
                let cur = (size.width, size.height);
                let maximized = app.window().is_maximized();
                s.user_settings.window_maximized = maximized;
                let last = s.last_persisted_window_size.unwrap_or((0, 0));
                if cur != last {
                    s.last_window_size_save_at = Some(Instant::now());
                    s.last_persisted_window_size = Some(cur);
                    if !maximized {
                        s.user_settings.window_size = Some(cur);
                    }
                } else if let Some(since) = s.last_window_size_save_at
                    && since.elapsed() > Duration::from_secs(2)
                {
                    s.user_settings.save();
                    s.last_window_size_save_at = None;
                }
            }


            // Re-plan an open camera review when its settings change.
            #[cfg(feature = "autocam")]
            if let Some(app) = app_weak.upgrade() {
                watch_review_settings(&mut s, &app);
            }

            // Expire aged toasts (Tier 3a).
            if !s.toasts.is_empty()
                && s.toasts.expire(Instant::now())
                && let Some(app) = app_weak.upgrade()
            {
                crate::toast::sync_to_ui(&s.toasts, &app);
            }

            // Commit a debounced seek once the requested fraction has
            // stopped changing. During drag the fraction is refreshed
            // every pixel, so the elapsed check never passes. Only
            // after the user lets go does ~120ms pass without new
            // requests, triggering one seek instead of hundreds.
            if !s.is_exporting()
                && let Some((frac, requested_at)) = s.pending_seek
                && Instant::now().duration_since(requested_at)
                    >= Duration::from_millis(SEEK_DEBOUNCE_MS)
            {
                s.pending_seek = None;
                match s.seek_playback(frac) {
                    Ok(()) => {
                        let img = s.render_current();
                        if let (Some(app), Some(img)) = (app_weak.upgrade(), img) {
                            app.set_preview_frame(img);
                            let fps = s.playback.fps();
                            let total = s.playback.total_frames().unwrap_or(0);
                            sync_frame_display(&app, s.playback.frame_index(), total, fps);
                            s.last_render_at = Some(Instant::now());
                        }
                    }
                    Err(e) => log::error!("Seek error: {e}"),
                }
                return;
            }

            // Playback, camera-lerp, and rendering now happen in
            // `vsync_render_tick` (driven by Slint's BeforeRendering
            // notifier), so this timer only handles work that does
            // not need vsync alignment. When playback is active we
            // nudge Slint to keep redrawing so BeforeRendering fires
            // even if nothing marked the window dirty yet.
            if let Some(app) = app_weak.upgrade()
                && (app.get_playing() || s.pending_seek.is_some() || s.preview_dirty)
            {
                app.window().request_redraw();
            }
        },
    );

    // Auto-open the files panel when no files are loaded so the user
    // sees the first action they need to take.
    if !app.get_files_loaded() {
        app.set_files_panel_open(true);
    }

    app.run()?;
    // Don't lose an edit made just before closing the window.
    if state.borrow().edit.dirty_since.get().is_some() {
        flush_edit_file(&mut state.borrow_mut(), &app);
    }
    Ok(())
}

/// The export start/end window in seconds (end defaults to the clip end).
fn export_window(app: &RecoApp) -> (f32, f32) {
    let start = app.get_export_start_secs().max(0.0);
    let end = app.get_export_end_secs();
    let end = if end > 0.0 {
        end
    } else {
        app.get_clip_duration_secs()
    };
    (start, end)
}

/// The range an export covers: the test range when it is on, otherwise
/// the timeline's start/end window.
fn export_range(app: &RecoApp) -> (f32, f32) {
    if app.get_export_test_range() {
        let start = app.get_export_test_start_secs().max(0.0);
        (start, app.get_export_test_end_secs().max(start))
    } else {
        export_window(app)
    }
}

/// Snapshot the export panel's AI settings (UI thread only).
/// Log the calibration an export uses, and warn when it differs from the
/// calibration file (edited in the GUI and not saved): the export uses the
/// edited one.
fn log_export_calibration(cal: &MatchCalibration, path: Option<&Path>) {
    log::info!(
        "Export calibration: {} - rig tilt {:.2} deg, roll {:.2} deg, left fx {:.1}, right fx {:.1},          sync offset {}",
        path.map_or_else(|| "(none)".to_string(), |p| p.display().to_string()),
        cal.rig_tilt.to_degrees(),
        cal.rig_roll.to_degrees(),
        cal.left.fx,
        cal.right.fx,
        cal.sync_offset
    );
    let Some(path) = path else {
        return;
    };
    match MatchCalibration::from_file(path) {
        Ok(on_disk) => {
            let (a, b) = (
                serde_json::to_value(&on_disk).unwrap_or_default(),
                serde_json::to_value(cal).unwrap_or_default(),
            );
            if a != b {
                let mut changed: Vec<String> = Vec::new();
                if let (Some(a), Some(b)) = (a.as_object(), b.as_object()) {
                    for (k, v) in b {
                        if a.get(k) != Some(v) {
                            changed.push(k.clone());
                        }
                    }
                }
                log::warn!(
                    "Export calibration differs from {} (edited in the GUI, not saved): {}",
                    path.display(),
                    changed.join(", ")
                );
            }
        }
        Err(e) => log::warn!(
            "Export calibration file {} can't be read: {e}",
            path.display()
        ),
    }
}

/// The planned-camera choices in the export panel.
fn planned_ui(app: &RecoApp) -> crate::export::PlannedUi {
    crate::export::PlannedUi {
        camera_mode: app.get_export_camera_mode().to_string(),
        style: app.get_export_plan_style().to_string(),
        steady: app.get_export_plan_steady(),
        crisp: app.get_export_plan_crisp(),
        light_lookahead_secs: app.get_export_light_lookahead_secs(),
        stabilize: app.get_export_stabilize(),
        goal_ahead: app.get_export_goal_ahead(),
        ball_margin_deg: app.get_export_ball_margin_deg(),
        half_court: app.get_export_half_court(),
        hoop_areas: app.get_export_hoop_areas(),
    }
}

/// Show remembered planned-camera choices in the export panel.
fn apply_planned_ui(app: &RecoApp, p: &crate::export::PlannedUi) {
    let mode = match p.camera_mode.as_str() {
        "light" | "standard" => p.camera_mode.as_str(),
        _ => "two_pass",
    };
    app.set_export_camera_mode(mode.into());
    app.set_export_plan_style(p.style.as_str().into());
    app.set_export_plan_steady(p.steady.clamp(0.0, 1.0));
    app.set_export_plan_crisp(p.crisp.clamp(0.0, 1.0));
    app.set_export_light_lookahead_secs(p.light_lookahead_secs.clamp(1.0, 20.0));
    app.set_export_stabilize(p.stabilize);
    app.set_export_goal_ahead(p.goal_ahead);
    app.set_export_ball_margin_deg(p.ball_margin_deg.clamp(0.0, 15.0));
    app.set_export_half_court(p.half_court);
    app.set_export_hoop_areas(p.hoop_areas);
}

/// Show the match's planned-camera framing next to the preview and in the
/// export panel.
fn sync_framing(s: &AppState, app: &RecoApp) {
    use crate::export::{DEFAULT_PREFERRED_FOV, DEFAULT_TIGHTEST_FOV, DEFAULT_WIDEST_FOV};
    let f = &s.camera_framing;
    let fov = |v: Option<f64>, d: f64| match v {
        Some(v) => format!("{v:.0}\u{00B0}"),
        None => format!("{d:.0}\u{00B0} (default)"),
    };
    let tilt = match f.pitch_deg {
        Some(p) => format!("{p:+.1}\u{00B0}"),
        None => "from the players".to_string(),
    };
    let mut summary = format!(
        "Tightest {}, preferred {}, widest {}; tilt {}",
        fov(f.tightest_fov_deg, DEFAULT_TIGHTEST_FOV),
        fov(f.preferred_fov_deg, DEFAULT_PREFERRED_FOV),
        fov(f.widest_fov_deg, DEFAULT_WIDEST_FOV),
        tilt
    );
    if !f.fits_coverage() {
        summary.push_str("; black edges allowed (constrained look off)");
    } else if let Some(cap) = s.export_fov_cap() {
        let cap = f64::from(cap);
        let wider = [f.tightest_fov_deg, f.preferred_fov_deg, f.widest_fov_deg]
            .into_iter()
            .flatten()
            .any(|v| v > cap + 0.5);
        if wider {
            summary.push_str(&format!(
                ". The export can show at most {cap:.0}°, so wider views are zoomed in to that"
            ));
        }
    }
    app.set_framing_summary(summary.into());
    app.set_framing_set(!f.is_empty());
}

/// Show the export profiles and the chosen one in the export panel.
fn sync_profiles(s: &AppState, app: &RecoApp) {
    let names: Vec<slint::SharedString> = profiles::list().into_iter().map(Into::into).collect();
    app.set_profile_names(Rc::new(slint::VecModel::from(names)).into());
    let active = s
        .profile_base
        .as_ref()
        .and(s.user_settings.export_profile.clone())
        .unwrap_or_default();
    app.set_profile_active(active.into());
    refresh_profile_modified(s, app);
}

/// "(modified)" when the panel differs from the chosen profile.
fn refresh_profile_modified(s: &AppState, app: &RecoApp) {
    let modified = s.profile_base.as_ref().is_some_and(|base| {
        *base != profiles::ExportProfile::capture(app, profiles::ViewFovs::of(&s.camera_framing))
    });
    if app.get_profile_modified() != modified {
        app.set_profile_modified(modified);
    }
}

/// Show the imported game log in the Stitching section.
fn sync_game_log_ui(s: &AppState, app: &RecoApp) {
    sync_scoreboard_rows(s, app);
    let Some(g) = s.game_log.as_ref() else {
        app.set_game_log_summary(slint::SharedString::new());
        app.set_game_log_rows(Rc::new(slint::VecModel::<GameLogRow>::default()).into());
        app.set_game_log_events(Rc::new(slint::VecModel::<slint::SharedString>::default()).into());
        return;
    };
    app.set_game_log_summary(format!("{}: {}", g.file, g.log.summary()).into());
    let rows: Vec<GameLogRow> = g
        .recordings
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let (text, warn) = r.describe(i);
            GameLogRow {
                text: text.into(),
                warn,
            }
        })
        .collect();
    app.set_game_log_rows(Rc::new(slint::VecModel::from(rows)).into());
    let events: Vec<slint::SharedString> = g
        .log
        .events
        .iter()
        .map(|e| g.log.describe(e).into())
        .collect();
    app.set_game_log_events(Rc::new(slint::VecModel::from(events)).into());
    app.set_game_log_after(g.padding.after_pause_secs as f32);
    app.set_game_log_before(g.padding.before_resume_secs as f32);
    app.set_game_log_min(g.padding.min_stoppage_secs as f32);
}

/// Set the export's start/end and the stoppage cuts from the imported
/// game log, replacing the cuts it made before (other cuts stay).
fn apply_game_log(s: &mut AppState, app: &RecoApp) {
    let Some(entry) = s.game_log.as_mut() else {
        return;
    };
    let made = game_log::edit(&entry.log, &entry.recordings, &entry.padding);
    let clip = app.get_clip_duration_secs();
    if let Some(start) = made.start_secs {
        app.set_export_start_secs((start as f32).clamp(0.0, clip));
    }
    if let Some(end) = made.end_secs {
        let start = app.get_export_start_secs();
        app.set_export_end_secs((end as f32).clamp(start, clip));
    }
    let removed_secs: f64 = made.cuts.iter().map(|c| c.end - c.start).sum();
    let kept;
    {
        let mut cuts = s.cuts.borrow_mut();
        cuts.remove_unchanged(&cut_ranges(&entry.cuts));
        kept = cuts.len();
        for c in &made.cuts {
            cuts.add(c.start as f32, c.end as f32, clip, frame_secs(app));
        }
        sync_cuts(app, &cuts);
    }
    entry.cuts = made.cuts.clone();
    let unsure = entry
        .recordings
        .iter()
        .filter(|r| !matches!(r.placed, game_log::Placed::Tone | game_log::Placed::Manual))
        .count();
    let mut detail = format!(
        "{} stoppage cut(s), {} removed",
        made.cuts.len(),
        game_log::fmt_secs(removed_secs)
    );
    if made.start_secs.is_some() || made.end_secs.is_some() {
        detail.push_str("; start and end set from the game");
    }
    if kept > 0 {
        detail.push_str(&format!(
            ". {kept} other cut(s) were already there and stay (the × next to 'Keep' under the \
             timeline clears all cuts)"
        ));
    }
    if unsure > 0 {
        detail.push_str(&format!(
            ". {unsure} recording(s) had no sync tone: check the cuts there"
        ));
    }
    if made.unplaced_stoppages > 0 {
        detail.push_str(&format!(
            ". {} stoppage(s) fall outside the videos",
            made.unplaced_stoppages
        ));
    }
    log::info!("Game log applied: {detail}");
    app.set_game_log_note(detail.clone().into());
    s.edit.dirty_since.set(Some(Instant::now()));
    sync_game_log_ui(s, app);
    s.toasts.push(Severity::Info, "Game log applied", detail);
    crate::toast::sync_to_ui(&s.toasts, app);
}

/// A game log's cuts as the timeline's `(start, end)` ranges.
fn cut_ranges(cuts: &[edit_file::CutEntry]) -> Vec<(f32, f32)> {
    cuts.iter()
        .map(|c| (c.start as f32, c.end as f32))
        .collect()
}

/// Take back what a game log did to the timeline: its cuts, also those
/// changed by hand since, and the start and end where they are still the
/// log's. Returns what was done, for the user.
fn undo_game_log(s: &AppState, app: &RecoApp, entry: &game_log::GameLogEntry) -> String {
    let clip = app.get_clip_duration_secs();
    let made = game_log::edit(&entry.log, &entry.recordings, &entry.padding);
    let from_log = |set: Option<f64>, now: f32| {
        set.is_some_and(|t| ((t as f32).clamp(0.0, clip) - now).abs() < 0.05)
    };
    if from_log(made.start_secs, app.get_export_start_secs()) {
        app.set_export_start_secs(0.0);
    }
    if from_log(made.end_secs, app.get_export_end_secs()) {
        app.set_export_end_secs(clip);
    }
    let mut cuts = s.cuts.borrow_mut();
    let removed = cuts.remove_overlapping(&cut_ranges(&entry.cuts));
    sync_cuts(app, &cuts);
    let mut detail = format!("{removed} cut(s) removed with it");
    if !cuts.is_empty() {
        detail.push_str(&format!("; {} cut(s) that aren't from it stay", cuts.len()));
    }
    detail
}

/// Show the match's camera sync per recording in the Stitching section.
fn sync_recording_rows(s: &AppState, app: &RecoApp) {
    let rows: Vec<SyncRow> = s
        .recording_sync
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let (label, offset, detail, warn) = recording_sync::row(i, e);
            SyncRow {
                label: label.into(),
                offset,
                detail: detail.into(),
                warn,
            }
        })
        .collect();
    app.set_sync_rows(Rc::new(slint::VecModel::from(rows)).into());
}

/// Lookahead fit for the light planned camera, `(comfortable, risky)`
/// seconds: its buffer holds ~1.5 decoded stereo frames (NV12) per frame of
/// lookahead in system RAM on CPU-decoded exports (always on Windows, and
/// with stabilization), on top of ~3 GB for the rest of the export.
fn light_lookahead_ram_fit(width: u32, height: u32, fps: f64) -> (f32, f32) {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let total = sys.total_memory() as f64;
    let per_sec = f64::from(width) * f64::from(height) * 1.5 * 2.0 * fps.max(1.0) * 1.5;
    if total <= 0.0 || per_sec <= 0.0 {
        return (0.0, 0.0);
    }
    let base = 3.0e9;
    let green = ((0.6 * total - base) / per_sec).max(0.0);
    let red = ((0.85 * total - base) / per_sec).max(green);
    (green as f32, red as f32)
}

fn autocam_ui_config(
    app: &RecoApp,
    field_masks: &[reco_core::calibration::FieldRoiChange],
    not_ball: &[edit_file::NotBallEntry],
    camera_framing: edit_file::CameraFraming,
    recording_sync: &[edit_file::RecordingSync],
) -> crate::export::AutocamUiConfig {
    crate::export::AutocamUiConfig {
        enabled: app.get_export_autocam_enabled(),
        model_path: app.get_export_model_path().to_string(),
        tracking_mode: app.get_export_tracking_mode().to_string(),
        detection_interval: app.get_export_detection_interval().max(1) as u32,
        player_model_path: app.get_export_player_model_path().to_string(),
        ball_crop_model_path: app.get_export_ball_crop_model_path().to_string(),
        player_interval: (app.get_export_detection_interval().max(1)
            * app.get_export_player_every().max(1)) as u32,
        ball_confidence: app.get_export_ball_confidence(),
        player_confidence: app.get_export_player_confidence(),
        field_masks: field_masks.to_vec(),
        not_ball: not_ball.to_vec(),
        lookahead_secs: app.get_export_lookahead_secs() as f64,
        preset: app.get_export_panner_preset().to_string(),
        framing: app.get_export_framing().to_string(),
        lock_pitch: app.get_export_lock_pitch(),
        cluster_mode: app.get_export_cluster_mode().to_string(),
        cluster_bandwidth_rad: app.get_export_cluster_bandwidth_deg().to_radians(),
        dead_zone_rad: app.get_export_dead_zone_deg().to_radians(),
        ball_weight: app.get_export_ball_weight(),
        ball_reach_rad: app.get_export_ball_reach_deg().to_radians(),
        max_pan_speed_rad_per_sec: app.get_export_max_pan_speed_deg().to_radians(),
        fov_tight: app.get_export_fov_tight(),
        fov_wide: app.get_export_fov_wide(),
        fov_default: app.get_export_fov_default(),
        save_detections: app.get_export_save_detections(),
        rerun_ai: app.get_export_rerun_ai(),
        planned: planned_ui(app),
        camera_framing,
        sync_changes: recording_sync::changes(recording_sync),
    }
}

/// Refresh the export dialog's saved-detections line: what the export
/// will do with the AI given the current settings and range.
fn refresh_detections_status(app: &RecoApp, s: &AppState) {
    #[cfg(feature = "autocam")]
    {
        let ac = autocam_ui_config(
            app,
            &s.field_masks,
            &s.not_ball,
            s.camera_framing,
            &s.recording_sync,
        );
        let ready = ac.enabled && ac.tracking_mode != "sweep" && !ac.model_path.is_empty();
        let (Some(left), Some(right)) = (
            s.left_input.clone().or_else(|| {
                s.left_path
                    .clone()
                    .map(reco_io::stitch_job::InputPath::Single)
            }),
            s.right_input.clone().or_else(|| {
                s.right_path
                    .clone()
                    .map(reco_io::stitch_job::InputPath::Single)
            }),
        ) else {
            app.set_export_detections_status("".into());
            app.set_export_detections_warn(false);
            return;
        };
        if !ready || !ac.uses_saved_detections() {
            app.set_export_detections_status("".into());
            app.set_export_detections_warn(false);
            return;
        }
        let (start, end) = export_range(app);
        let ranges = {
            let cuts = s.cuts.borrow();
            if cuts.is_empty() {
                vec![(start, end)]
            } else {
                cuts.keep_ranges(start, end)
            }
        };
        let config = crate::export::autocam_config(
            &ac,
            false,
            s.calibration.as_ref().and_then(|c| c.field_roi.as_ref()),
        );
        let fps = s.playback.fps() as f32;
        let choice = crate::detections::choose(&config, &left, &right, fps, &ranges, ac.rerun_ai);
        app.set_export_detections_warn(choice.warning);
        let text = if ac.planned.camera_mode == "two_pass" && ac.plan_mode().is_some() {
            let sway_missing = ac.planned.stabilize
                && s.calibration.as_ref().is_none_or(|cal| {
                    crate::export::sway_file_covering(
                        &left,
                        &right,
                        cal,
                        &ac,
                        &ranges,
                        f64::from(fps),
                    )
                    .is_none()
                });
            match (choice.replay, sway_missing) {
                (true, false) => format!("{} Two passes: only the render pass runs.", choice.text),
                (true, true) => format!(
                    "{} Two passes: pass 1 only measures the tripod sway (no AI), pass 2 plans \
                     the camera and renders.",
                    choice.text
                ),
                (false, _) => format!(
                    "{} Two passes: pass 1 runs the AI, pass 2 plans the camera and renders.",
                    choice.text
                ),
            }
        } else {
            choice.text
        };
        app.set_export_detections_status(text.into());
    }
    #[cfg(not(feature = "autocam"))]
    let _ = (app, s);
}

/// Shortest allowed cut: one source frame.
fn frame_secs(app: &RecoApp) -> f32 {
    let fps = app.get_fps();
    if fps > 0.0 { 1.0 / fps } else { 1.0 / 30.0 }
}

/// Refresh the kept-duration readout (window minus cuts).
fn update_kept_secs(app: &RecoApp, cuts: &cuts::CutList) {
    let (start, end) = export_window(app);
    app.set_export_kept_secs(cuts.kept_secs(start, end).max(0.0));
    update_test_kept_secs(app, cuts);
}

/// Refresh the export test range's kept-duration readout.
fn update_test_kept_secs(app: &RecoApp, cuts: &cuts::CutList) {
    let start = app.get_export_test_start_secs().max(0.0);
    let end = app.get_export_test_end_secs();
    app.set_export_test_kept_secs(cuts.kept_secs(start, end.max(start)).max(0.0));
}

/// Push the cut list to the timeline and refresh the kept duration.
fn sync_cuts(app: &RecoApp, cuts: &cuts::CutList) {
    let model: Vec<CutRange> = cuts
        .as_slice()
        .iter()
        .map(|&(start, end)| CutRange { start, end })
        .collect();
    app.set_export_cuts(slint::ModelRc::new(slint::VecModel::from(model)));
    update_kept_secs(app, cuts);
}

/// Autosave state for the per-match edit file (see [`edit_file`]).
#[derive(Default)]
struct EditState {
    /// Edit file for the loaded inputs; `None` before inputs load. Also
    /// identifies the inputs, so a new pair is noticed on load.
    source: Option<PathBuf>,
    /// False when the file exists but could not be read (corrupt, or
    /// from a newer version) or was made for other videos: it is then
    /// left alone rather than replaced.
    writable: bool,
    /// An edit file made for other videos, waiting for the user's choice
    /// (use it anyway, or start a new edit).
    pending: Option<edit_file::EditFile>,
    /// Back the file up before the next save (it was made for other
    /// files, so saving would lose what it recorded).
    backup_first: bool,
    /// Input file names recorded in the file, captured on load so a
    /// flush during an input change still describes the old inputs.
    left: Vec<String>,
    right: Vec<String>,
    /// Where those files are relative to the edit file (see
    /// [`edit_file::relative_locations`]), captured with the names.
    left_paths: Vec<String>,
    right_paths: Vec<String>,
    /// What the file holds (or the untrimmed state when there is no file
    /// yet). Autosave writes only when the edit differs from this.
    saved: Option<edit_file::EditFile>,
    /// Set by every trim/cut change; the playback timer saves once it is
    /// `EDIT_SAVE_DEBOUNCE` old. Shared with the Slint callbacks.
    dirty_since: Rc<Cell<Option<Instant>>>,
}

/// The current trim and cuts as an edit file, or `None` before inputs load.
fn current_edit(s: &AppState, app: &RecoApp) -> Option<edit_file::EditFile> {
    let dir = s.edit.source.as_ref()?.parent().unwrap_or(Path::new(""));
    let (start, end) = export_window(app);
    let cuts = s.cuts.borrow();
    Some(edit_file::EditFile {
        version: edit_file::VERSION,
        left: s.edit.left.clone(),
        right: s.edit.right.clone(),
        left_paths: s.edit.left_paths.clone(),
        right_paths: s.edit.right_paths.clone(),
        calibration: s
            .calibration_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned()),
        calibration_path: s
            .calibration_path
            .as_ref()
            .and_then(|p| edit_file::relative_location(dir, p)),
        duration_secs: app.get_clip_duration_secs() as f64,
        start_secs: start as f64,
        end_secs: end as f64,
        cuts: cuts
            .as_slice()
            .iter()
            .map(|&(start, end)| edit_file::CutEntry {
                start: start as f64,
                end: end as f64,
            })
            .collect(),
        field_masks: s.field_masks.clone(),
        not_ball: s.not_ball.clone(),
        checked_moments: s.checked_moments.clone(),
        training_flags: s.training_flags.clone(),
        // Only the tilt is the match's; the views are export settings.
        camera_framing: edit_file::CameraFraming {
            pitch_deg: s.camera_framing.pitch_deg,
            constrained_look: s.camera_framing.constrained_look,
            ..Default::default()
        },
        recording_sync: s.recording_sync.clone(),
        game_log: s.game_log.clone(),
        image: edit_file::ImageEntry::of(s.image_adjust),
    })
}

/// Put the match's image settings on the sliders (percent).
fn sync_image_ui(s: &AppState, app: &RecoApp) {
    let a = s.image_adjust;
    app.set_adjust_brightness(a.brightness * 100.0);
    app.set_adjust_contrast(a.contrast * 100.0);
    app.set_adjust_saturation(a.saturation * 100.0);
}

/// Write the edit file if the trim/cuts changed since it was last saved
/// or loaded. Never creates a file for an untouched (untrimmed) clip.
fn flush_edit_file(s: &mut AppState, app: &RecoApp) {
    s.edit.dirty_since.set(None);
    let (Some(path), Some(current)) = (s.edit.source.clone(), current_edit(s, app)) else {
        return;
    };
    if !s.edit.writable || s.edit.saved.as_ref() == Some(&current) {
        return;
    }
    if current.is_untrimmed() && !path.exists() {
        s.edit.saved = Some(current);
        return;
    }
    if s.edit.backup_first && path.exists() {
        s.edit.backup_first = false;
        match edit_file::backup(&path) {
            Ok(to) => log::info!("Backed up {} to {}", path.display(), to.display()),
            Err(e) => {
                // Without a backup, leave the old file alone.
                log::warn!("{e}; the edit file is not updated");
                s.edit.writable = false;
                s.toasts.push(Severity::Warn, "Edit file not updated", e);
                crate::toast::sync_to_ui(&s.toasts, app);
                return;
            }
        }
    }
    match edit_file::save(&path, &current) {
        Ok(()) => {
            log::info!(
                "Saved edit ({} cut(s), {:.1}-{:.1}s) to {}",
                current.cuts.len(),
                current.start_secs,
                current.end_secs,
                path.display()
            );
            s.edit.saved = Some(current);
        }
        Err(e) => {
            log::warn!("Edit file save failed: {e}");
            // Don't retry every tick; the next edit tries again.
            s.edit.saved = Some(current);
            s.toasts.push(Severity::Warn, "Could not save cuts", e);
            crate::toast::sync_to_ui(&s.toasts, app);
        }
    }
}

/// After new inputs load (trim and cuts already reset to the whole clip),
/// apply the inputs' edit file if there is one and it matches them.
/// Put an edit file's trim, cuts, masks, framing and sync on screen.
/// Entries past the end of a shorter clip are dropped.
fn apply_edit(s: &mut AppState, app: &RecoApp, file: &edit_file::EditFile, path: &Path) {
    let clip_secs = app.get_clip_duration_secs() as f64;
    let file_label = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let end = file.trim_end(clip_secs);
    let start = file.start_secs.clamp(0.0, end);
    app.set_export_start_secs(start as f32);
    app.set_export_end_secs(end as f32);
    {
        let mut cuts = s.cuts.borrow_mut();
        cuts.clear();
        for c in &file.cuts {
            cuts.add(
                c.start as f32,
                c.end as f32,
                clip_secs as f32,
                frame_secs(app),
            );
        }
        sync_cuts(app, &cuts);
    }
    s.field_masks = file.field_masks.clone();
    s.field_masks
        .sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));
    s.not_ball = file.not_ball.clone();
    s.checked_moments = file.checked_moments.clone();
    s.training_flags = file.training_flags.clone();
    sync_field_masks(s, app);
    // Views saved with a match before they moved to the export settings
    // seed the settings when none are set yet.
    let saved_views = profiles::ViewFovs::of(&file.camera_framing);
    if !saved_views.is_empty() && profiles::ViewFovs::of(&s.camera_framing).is_empty() {
        saved_views.set_in(&mut s.camera_framing);
    }
    s.camera_framing.pitch_deg = file.camera_framing.pitch_deg;
    s.camera_framing.constrained_look = file.camera_framing.constrained_look;
    s.use_constrained_look = s.camera_framing.fits_coverage();
    app.set_use_constrained_look(s.use_constrained_look);
    sync_framing(s, app);
    // A recording that starts past the end of a shorter clip isn't here.
    let total = s.playback.total_frames().unwrap_or(u64::MAX);
    let sync: Vec<edit_file::RecordingSync> = file
        .recording_sync
        .iter()
        .filter(|r| r.left_frame < total)
        .cloned()
        .collect();
    if s.recording_sync != sync {
        s.recording_sync = sync;
        sync_recording_rows(s, app);
        s.apply_recording_sync();
    }
    s.game_log = file.game_log.clone();
    let log_off = match (s.game_log.as_mut(), s.left_input.as_ref()) {
        (Some(entry), Some(left)) => game_log::fit_real_time(&mut entry.recordings, left),
        _ => 0.0,
    };
    if log_off > 0.5 {
        log::info!("Game log: placed up to {log_off:.1}s off before; recordings re-measured");
        s.toasts.push(
            Severity::Warn,
            "Game log timing corrected",
            format!(
                "Its cuts were made up to {log_off:.0} s early late in the game. Use 'Redo cuts' \
                 to place them again; cuts you changed by hand stay."
            ),
        );
    }
    sync_game_log_ui(s, app);
    s.set_image_adjust(
        file.image
            .map_or(ImageAdjust::NEUTRAL, edit_file::ImageEntry::adjust),
    );
    sync_image_ui(s, app);
    let restored = s.cuts.borrow().len();
    let masks = s.field_masks.len();
    log::info!(
        "Restored edit ({restored} cut(s), {masks} field mask(s)) from {}",
        path.display()
    );
    let mask_note = if masks > 0 {
        format!(", {masks} field mask(s)")
    } else {
        String::new()
    };
    s.toasts.push(
        Severity::Info,
        "Edit restored",
        format!("{restored} cut(s){mask_note} and the start/end range from {file_label}."),
    );
    crate::toast::sync_to_ui(&s.toasts, app);
}

fn restore_edit_file(s: &mut AppState, app: &RecoApp, source: Option<PathBuf>) {
    s.edit.source = source.clone();
    s.edit.writable = true;
    s.edit.pending = None;
    s.edit.backup_first = false;
    app.set_edit_mismatch_text("".into());
    s.edit.left = s
        .left_input
        .as_ref()
        .map(edit_file::file_names)
        .unwrap_or_default();
    s.edit.right = s
        .right_input
        .as_ref()
        .map(edit_file::file_names)
        .unwrap_or_default();
    let dir = source
        .as_deref()
        .and_then(Path::parent)
        .unwrap_or(Path::new(""));
    let locations = |input: Option<&reco_io::stitch_job::InputPath>| {
        input
            .map(|i| edit_file::relative_locations(dir, &edit_file::input_paths(i)))
            .unwrap_or_default()
    };
    s.edit.left_paths = locations(s.left_input.as_ref());
    s.edit.right_paths = locations(s.right_input.as_ref());
    s.edit.saved = None;
    let Some(path) = source else {
        return;
    };
    let file_label = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let clip_secs = app.get_clip_duration_secs() as f64;
    match edit_file::load(&path) {
        Ok(None) => {}
        Ok(Some(file)) => match file.fit(&s.edit.left, &s.edit.right, clip_secs) {
            edit_file::Fit::Exact => apply_edit(s, app, &file, &path),
            edit_file::Fit::SameStart(note) => {
                log::info!("Edit file {}: {note}", path.display());
                apply_edit(s, app, &file, &path);
                s.edit.backup_first = true;
                s.toasts.push(
                    Severity::Info,
                    "Edit restored from other files",
                    format!("{file_label}: {note}. It is backed up before it is first updated."),
                );
                crate::toast::sync_to_ui(&s.toasts, app);
            }
            edit_file::Fit::Mismatch(reason) => {
                log::warn!("Edit file {} not applied: {reason}", path.display());
                s.edit.writable = false;
                s.edit.pending = Some(file);
                app.set_edit_mismatch_text(
                    format!("{file_label} doesn't match these videos: {reason}.").into(),
                );
            }
        },
        Err(e) => {
            log::warn!("Edit file not loaded: {e}");
            s.edit.writable = false;
            s.toasts.push(
                Severity::Warn,
                "Edit file not loaded",
                format!("{e}. It won't be overwritten; cuts made now are not saved."),
            );
            crate::toast::sync_to_ui(&s.toasts, app);
        }
    }
    // The state now on screen matches the file (or the untrimmed clip),
    // so the resets above don't count as edits.
    s.edit.saved = current_edit(s, app);
    s.edit.dirty_since.set(None);
}

/// Label for an input's file field: its name, plus the segment count
/// for a chained recording.
fn input_label(input: &reco_io::stitch_job::InputPath) -> String {
    match input {
        reco_io::stitch_job::InputPath::Single(p) => display_name(p),
        reco_io::stitch_job::InputPath::Chained(ps) => {
            format!("{} ({} segments)", display_name(&ps[0]), ps.len())
        }
    }
}

/// A session reload waiting for the user's answer in the in-app dialog.
struct PendingReload {
    edit_path: PathBuf,
    plan: edit_file::ReloadPlan,
    summary: String,
}

/// After the left video is picked: if its edit file names a right video,
/// calibration or further left segments that are found on disk and not
/// loaded yet, offer to load them (`ask == false` loads without asking,
/// for automation).
///
/// The question is an in-app dialog, not a native message box: a native
/// box blocks the event loop inside this callback and can open behind
/// the main window, so the app looks frozen. Returns `true` when the
/// dialog is up; the caller then leaves `try_init_and_update` to the
/// answer, so the pipeline is built once with the whole session.
fn offer_session_reload(
    state: &Rc<RefCell<AppState>>,
    app_weak: &slint::Weak<RecoApp>,
    ask: bool,
) -> bool {
    let (edit_path, file, plan) = {
        let s = state.borrow();
        let Some(left) = s.left_input.as_ref() else {
            return false;
        };
        let edit_path = edit_file::path_for(left);
        // Unreadable files are reported when the inputs load.
        let Ok(Some(file)) = edit_file::load(&edit_path) else {
            return false;
        };
        let Some(plan) = edit_file::plan_reload(
            &edit_path,
            &file,
            left,
            s.right_input.as_ref(),
            s.calibration_path.as_deref(),
        ) else {
            return false;
        };
        (edit_path, file, plan)
    };
    if plan.is_empty() {
        if !plan.missing.is_empty() {
            log::info!(
                "Edit file {} names files that were not found: {}",
                edit_path.display(),
                plan.missing.join(", ")
            );
        }
        return false;
    }

    let mut lines = Vec::new();
    if !plan.right.is_empty() {
        let names: Vec<String> = plan.right.iter().map(|p| display_name(p)).collect();
        lines.push(format!("Right video: {}", names.join(", ")));
    }
    if !plan.extra_left.is_empty() {
        let names: Vec<String> = plan.extra_left.iter().map(|p| display_name(p)).collect();
        lines.push(format!("More left segments: {}", names.join(", ")));
    }
    if let Some(cal) = &plan.calibration {
        lines.push(format!("Calibration: {}", display_name(cal)));
    }
    if !file.is_untrimmed() {
        lines.push(format!(
            "Edit: {} cut(s), start/end {:.0}-{:.0} s",
            file.cuts.len(),
            file.start_secs,
            file.end_secs
        ));
    }
    if !plan.missing.is_empty() {
        lines.push(format!("Not found: {}", plan.missing.join(", ")));
    }
    let pending = PendingReload {
        edit_path,
        plan,
        summary: lines.join("\n"),
    };
    let app = app_weak.upgrade();
    if ask && let Some(app) = &app {
        app.set_reload_dialog_text(
            format!(
                "{} lists the rest of this match:\n\n{}",
                display_name(&pending.edit_path),
                pending.summary
            )
            .into(),
        );
        app.set_reload_dialog_open(true);
        log::info!(
            "Offering session reload from {}",
            pending.edit_path.display()
        );
        state.borrow_mut().pending_reload = Some(pending);
        return true;
    }
    apply_session_reload(state, app_weak, pending);
    false
}

/// Load the files of an accepted session reload.
fn apply_session_reload(
    state: &Rc<RefCell<AppState>>,
    app_weak: &slint::Weak<RecoApp>,
    pending: PendingReload,
) {
    let PendingReload {
        edit_path,
        plan,
        summary,
    } = pending;
    log::info!(
        "Loading session from {}: {}",
        edit_path.display(),
        summary.replace('\n', "; ")
    );

    let mut s = state.borrow_mut();
    let app = app_weak.upgrade();
    if s.bridge.is_some() {
        s.unload_pipeline();
        if let Some(app) = &app {
            app.set_files_loaded(false);
        }
    }
    if !plan.extra_left.is_empty()
        && let Some(left) = s.left_input.as_ref()
    {
        let mut all = edit_file::input_paths(left);
        all.extend(plan.extra_left.iter().cloned());
        let input = reco_io::stitch_job::InputPath::Chained(all);
        if let Some(app) = &app {
            app.set_left_path(input_label(&input).into());
        }
        s.left_input = Some(input);
    }
    if !plan.right.is_empty() {
        let input = if plan.right.len() == 1 {
            reco_io::stitch_job::InputPath::Single(plan.right[0].clone())
        } else {
            reco_io::stitch_job::InputPath::Chained(plan.right.clone())
        };
        if let Some(app) = &app {
            app.set_right_path(input_label(&input).into());
        }
        s.user_settings.push_right(plan.right[0].clone());
        s.right_path = Some(plan.right[0].clone());
        s.right_input = Some(input);
    }
    if let Some(cal) = &plan.calibration {
        if let Some(app) = &app {
            app.set_calibration_path(display_name(cal).into());
        }
        s.user_settings.push_calibration(cal.clone());
        s.calibration_path = Some(cal.clone());
    }
    if let Some(app) = &app {
        sync_recent_paths(&s.user_settings, app);
        if !plan.missing.is_empty() {
            s.toasts.push(
                Severity::Warn,
                "Some session files not found",
                format!(
                    "{} - pick them by hand. Looked next to {} and where they were saved.",
                    plan.missing.join(", "),
                    display_name(&edit_path)
                ),
            );
            crate::toast::sync_to_ui(&s.toasts, app);
        }
    }
}

/// Wire the timeline's cut callbacks to the shared cut list.
fn register_cut_callbacks(
    app: &RecoApp,
    cuts: &Rc<RefCell<cuts::CutList>>,
    edit_dirty: &Rc<Cell<Option<Instant>>>,
) {
    let app_weak = app.as_weak();
    let list = Rc::clone(cuts);
    let dirty = Rc::clone(edit_dirty);
    app.on_add_export_cut(move |a, b| {
        let Some(app) = app_weak.upgrade() else {
            return -1;
        };
        let mut list = list.borrow_mut();
        let index = list.add(a, b, app.get_clip_duration_secs(), frame_secs(&app));
        sync_cuts(&app, &list);
        dirty.set(Some(Instant::now()));
        index.map_or(-1, |i| i as i32)
    });

    let app_weak = app.as_weak();
    let list = Rc::clone(cuts);
    let dirty = Rc::clone(edit_dirty);
    app.on_move_export_cut_edge(move |index, edge, t| {
        let Some(app) = app_weak.upgrade() else {
            return t;
        };
        let mut list = list.borrow_mut();
        let Ok(index) = usize::try_from(index) else {
            return t;
        };
        let moved = list.move_edge(
            index,
            edge.clamp(0, 1) as u8,
            t,
            app.get_clip_duration_secs(),
            frame_secs(&app),
        );
        sync_cuts(&app, &list);
        dirty.set(Some(Instant::now()));
        moved.unwrap_or(t)
    });

    let app_weak = app.as_weak();
    let list = Rc::clone(cuts);
    let dirty = Rc::clone(edit_dirty);
    app.on_remove_export_cut(move |index| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut list = list.borrow_mut();
        if let Ok(index) = usize::try_from(index) {
            list.remove(index);
        }
        sync_cuts(&app, &list);
        dirty.set(Some(Instant::now()));
    });

    let app_weak = app.as_weak();
    let list = Rc::clone(cuts);
    let dirty = Rc::clone(edit_dirty);
    app.on_clear_export_cuts(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut list = list.borrow_mut();
        list.clear();
        sync_cuts(&app, &list);
        dirty.set(Some(Instant::now()));
    });

    let list = Rc::clone(cuts);
    app.on_export_cut_hit(move |t, tolerance| {
        // Evaluated from Slint bindings (cursor shape); never block.
        list.try_borrow()
            .map(|l| cuts::CutHit::encode(l.hit(t, tolerance)))
            .unwrap_or(-1)
    });

    let app_weak = app.as_weak();
    let list = Rc::clone(cuts);
    let dirty = Rc::clone(edit_dirty);
    {
        let app_weak = app.as_weak();
        let list = Rc::clone(cuts);
        app.on_export_test_range_changed(move || {
            if let (Some(app), Ok(list)) = (app_weak.upgrade(), list.try_borrow()) {
                update_test_kept_secs(&app, &list);
            }
        });
    }

    app.on_export_window_changed(move || {
        if let (Some(app), Ok(list)) = (app_weak.upgrade(), list.try_borrow()) {
            update_kept_secs(&app, &list);
        }
        // Also fires for programmatic resets; autosave only writes when
        // the edit actually differs from what is on disk.
        dirty.set(Some(Instant::now()));
    });
}

/// Vsync-aligned playback tick. Called from Slint's `BeforeRendering`
/// notifier so render submissions land at deterministic phase
/// relative to the compositor's 60 Hz cycle. Returns `true` when a
/// frame was submitted.
fn vsync_render_tick(state: &Rc<RefCell<AppState>>, app_weak: &slint::Weak<RecoApp>) -> bool {
    let mut s = state.borrow_mut();
    if s.is_exporting() {
        return false;
    }

    // Adaptive preview: resize render target to match the preview
    // container. Skipped during recording because the encoder was
    // initialized at a fixed resolution and the NV12 readback must
    // match. Also caps at 1920x1080 to prevent GPU starvation on
    // high-DPI displays.
    if !s.is_recording()
        && let Some(app) = app_weak.upgrade()
        && let Some(bridge) = s.bridge.as_mut()
    {
        let area_w = (app.get_preview_area_width().max(320.0) as u32).min(1920);
        let area_h = (app.get_preview_area_height().max(240.0) as u32).min(1080);
        let (cur_w, cur_h) = bridge.viewport_size();
        if area_w.abs_diff(cur_w) > 16 || area_h.abs_diff(cur_h) > 16 {
            bridge.resize(area_w, area_h);
            s.preview_dirty = true;
        }
    }

    let camera_changed = s.smooth_camera();
    let video_advanced = match s.playback.tick() {
        Ok(advanced) => advanced,
        Err(e) => {
            log::error!("Playback tick error: {e}");
            if let Some(app) = app_weak.upgrade() {
                app.set_status_text(format!("Error: {e}").into());
            }
            false
        }
    };

    // Playback runs past cuts: when consecutive frames move into a cut,
    // jump to its end. Scrubbing (or starting playback) inside a cut
    // still shows it, so cut edges can be checked.
    if video_advanced && s.playback.state() == PlayState::Playing {
        let frame = s.playback.frame_index();
        let prev = s.last_play_frame.replace(frame);
        let fps = s.playback.fps();
        let total = s.playback.total_frames().unwrap_or(0);
        if let Some(prev) = prev
            && frame > prev
            && frame - prev <= 3
            && fps > 0.0
            && total > 0
        {
            let (t, prev_t) = (frame as f32 / fps as f32, prev as f32 / fps as f32);
            let cut_end = {
                let cuts = s.cuts.borrow();
                cuts.containing(t)
                    .map(|i| cuts.as_slice()[i])
                    .filter(|&(start, _)| prev_t < start)
                    .map(|(_, end)| end)
            };
            if let Some(end) = cut_end {
                log::debug!("Playback: skipping cut {t:.2}s -> {end:.2}s");
                let fraction = (end * fps as f32 / total as f32).min(1.0);
                // Backdate so the timer runs the seek on its next tick.
                s.pending_seek = Some((
                    fraction,
                    Instant::now() - Duration::from_millis(SEEK_DEBOUNCE_MS),
                ));
                s.last_play_frame = None;
            }
        }
    } else if s.playback.state() != PlayState::Playing {
        s.last_play_frame = None;
    }

    let was_dirty = s.preview_dirty;
    if !(camera_changed || video_advanced || was_dirty) {
        return false;
    }
    // Clear dirty only if the camera has fully converged on its target.
    // If the lerp still has work to do, keep dirty so the timer will
    // nudge Slint for another BeforeRendering on the next tick - that
    // is how paused panning stays smooth until the user lets go AND
    // the camera eases to rest.
    s.preview_dirty = camera_changed;

    let img = s.render_current();
    if let (Some(app), Some(img)) = (app_weak.upgrade(), img) {
        app.set_preview_frame(img);
        s.last_render_at = Some(Instant::now());
        if video_advanced {
            let fps = s.playback.fps();
            let total = s.playback.total_frames().unwrap_or(0);
            sync_frame_display(&app, s.playback.frame_index(), total, fps);
            if s.playback.state() == PlayState::Finished {
                app.set_playing(false);
                app.set_status_text("Playback finished".into());
            }
        }
        // Reflect camera state to the UI properties so sliders and
        // the reset button stay in sync with what the user is
        // actually seeing. FOV comes from PoseControl's current (the
        // renderer pipeline's fov is driven by `smooth_camera`).
        let current = s.pose.current_pose();
        app.set_yaw(current.yaw);
        app.set_pitch(current.pitch);
        if let Some(fov) = current.fov_degrees {
            app.set_fov(fov);
        }
        return true;
    }
    false
}

/// GPU free/used VRAM (MB) via `nvidia-smi`, for repeat-export leak logging.
/// Returns a short descriptive string; never fails the run.
#[cfg(feature = "automation")]
fn autoexport_vram() -> String {
    std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.free,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| format!("free/used MB = {}", s.trim()))
        .unwrap_or_else(|| "nvidia-smi unavailable".into())
}

/// Output path for repeat-export run `n`: `base_n.ext` (1-based), so successive
/// runs in one session do not overwrite each other.
#[cfg(feature = "automation")]
fn autoexport_run_path(base: &std::path::Path, n: u32) -> PathBuf {
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("export");
    let ext = base.extension().and_then(|e| e.to_str()).unwrap_or("mp4");
    let name = format!("{stem}_{n}.{ext}");
    base.with_file_name(name)
}

/// Execute an [`AutoloadSpec`]: set inputs + calibration, build the preview,
/// and optionally start an export. Dev/test hook (RECO_AUTOLOAD) only.
#[cfg(feature = "automation")]
fn run_autoload(
    state: &Rc<RefCell<AppState>>,
    app_weak: &slint::Weak<RecoApp>,
    spec: AutoloadSpec,
) {
    log::info!(
        "RECO_AUTOLOAD: preloading {} left + {} right segment(s), cal {:?}",
        spec.left.len(),
        spec.right.len(),
        spec.cal
    );
    let make_input = |paths: &[PathBuf]| {
        if paths.len() == 1 {
            reco_io::stitch_job::InputPath::Single(paths[0].clone())
        } else {
            reco_io::stitch_job::InputPath::Chained(paths.to_vec())
        }
    };
    {
        let mut s = state.borrow_mut();
        s.left_input = Some(make_input(&spec.left));
        s.left_path = Some(spec.left[0].clone());
        if let Some(app) = app_weak.upgrade() {
            app.set_left_path(display_name(&spec.left[0]).into());
        }
        if !spec.right.is_empty() {
            s.right_input = Some(make_input(&spec.right));
            s.right_path = Some(spec.right[0].clone());
            if let Some(app) = app_weak.upgrade() {
                app.set_right_path(display_name(&spec.right[0]).into());
            }
        }
        if let Some(cal) = &spec.cal {
            s.calibration_path = Some(cal.clone());
            if let Some(app) = app_weak.upgrade() {
                app.set_calibration_path(display_name(cal).into());
            }
        }
    }
    if spec.right.is_empty() {
        let _ = offer_session_reload(state, app_weak, false);
    }
    try_init_and_update(state, app_weak);
    if let Some(exp) = spec.export
        && let Some(app) = app_weak.upgrade()
    {
        // Repeat-export driver: run `exp.repeats` exports back-to-back in this
        // one session so a cross-export GPU leak shows up as VRAM that never
        // returns to baseline. The completion handler re-triggers the next run
        // and quits when done. `remaining` counts runs AFTER this first one.
        {
            let mut s = state.borrow_mut();
            s.auto_export_mode = true;
            s.auto_export_total = exp.repeats;
            s.auto_export_done = 0;
            s.auto_export_base = Some(exp.output.clone());
        }
        let first_out = autoexport_run_path(&exp.output, 1);
        app.set_export_output_path(first_out.display().to_string().into());
        if let Some(model) = &exp.model {
            app.set_export_autocam_enabled(true);
            app.set_export_model_path(model.display().to_string().into());
            app.set_export_tracking_mode("field".into());
            app.set_export_lookahead_secs(exp.lookahead_secs);
        }
        if let Some(player_model) = &exp.player_model {
            app.set_export_player_model_path(player_model.display().to_string().into());
        }
        if let Some(crop_model) = &exp.crop_model {
            app.set_export_ball_crop_model_path(crop_model.display().to_string().into());
        }
        log::info!(
            "RECO_AUTOEXPORT: baseline {}; starting export 1/{} -> {} (lookahead {}s)",
            autoexport_vram(),
            exp.repeats,
            first_out.display(),
            exp.lookahead_secs
        );
        app.invoke_start_export();
    }
}

/// VRAM budget (bytes) available to the lookahead pool at export time.
///
/// Uses the same free-trusting estimate as the export pre-flight. Note the
/// slider samples `free` while the live preview is still resident, whereas the
/// export releases the preview first, so this figure is slightly conservative
/// (it counts the preview against the budget) - a safe direction: the slider
/// never shows green for a lookahead the export would reject. A test build can
/// override the budget via `RECO_VRAM_BUDGET_GB` to exercise the risk zones on a
/// large GPU.
fn budget_for_lookahead(free_vram: u64, total_vram: u64) -> usize {
    #[cfg(feature = "automation")]
    if let Ok(gb) = std::env::var("RECO_VRAM_BUDGET_GB")
        && let Ok(v) = gb.parse::<f64>()
    {
        return (v * 1e9) as usize;
    }
    // Same budget the export pre-flight uses, so the slider's risk zones match
    // what the engine will accept.
    reco_core::session::lookahead_budget_bytes(free_vram, total_vram)
}

/// Reset the per-match UI and state when the inputs changed (a new pair,
/// appended segments, or a different clip length): timeline length and
/// export trim, cuts, masks, framing, sync, game log and picture, then
/// load the new inputs' edit file. Does nothing for a calibration-only
/// change, so a manual trim survives it.
fn reset_for_new_input(
    s: &mut AppState,
    app: &RecoApp,
    prev_total: Option<u64>,
    prev_edit_source: Option<PathBuf>,
    total: u64,
    fps: f64,
) {
    let edit_source = s.left_input.as_ref().map(edit_file::path_for);
    if !((prev_total != Some(total) || edit_source != prev_edit_source) && fps > 0.0) {
        return;
    }
    // Pending edits belong to the previous inputs.
    if s.edit.dirty_since.get().is_some() {
        flush_edit_file(s, app);
    }
    let clip_secs = total as f32 / fps as f32;
    app.set_clip_duration_secs(clip_secs);
    app.set_export_start_secs(0.0);
    app.set_export_end_secs(clip_secs);
    // Cuts are times in the old input; drop them too.
    s.cuts.borrow_mut().clear();
    sync_cuts(app, &s.cuts.borrow());
    // Masks and framing belong to the old footage too.
    s.field_masks.clear();
    s.not_ball.clear();
    s.checked_moments.clear();
    s.training_flags.clear();
    sync_field_masks(s, app);
    // The tilt was the old footage's; the views stay.
    s.camera_framing.pitch_deg = None;
    s.camera_framing.constrained_look = None;
    s.use_constrained_look = true;
    app.set_use_constrained_look(true);
    sync_framing(s, app);
    app.set_framing_mode(false);
    app.set_framing_from_export(false);
    // So does the sync measured for the old files.
    if let Some(job) = s.sync_job.take() {
        job.cancel.store(true, Ordering::Relaxed);
    }
    app.set_sync_running(false);
    s.recording_sync.clear();
    sync_recording_rows(s, app);
    // And the game log placed on them.
    if let Some(job) = s.game_log_job.take() {
        job.cancel.store(true, Ordering::Relaxed);
    }
    app.set_game_log_running(false);
    s.game_log = None;
    sync_game_log_ui(s, app);
    // A new match starts with an unchanged picture.
    s.set_image_adjust(ImageAdjust::NEUTRAL);
    sync_image_ui(s, app);
    // The match is in: the file list can make room.
    app.set_section_files_open(false);
    log::info!(
        "Export trim and cuts reset to full clip ({clip_secs:.1}s, {total} frames) after input change"
    );
    restore_edit_file(s, app, edit_source);
}

fn try_init_and_update(state: &Rc<RefCell<AppState>>, app_weak: &slint::Weak<RecoApp>) {
    let mut s = state.borrow_mut();
    if let Some(app) = app_weak.upgrade() {
        sync_segments(&s, &app);
    }
    // Capture the pre-init clip length so we can distinguish an input
    // change (new load / appended segments) from a calibration-only
    // reload further down.
    let prev_total = s.playback.total_frames();
    // Same for the inputs: a different pair with an identical frame
    // count must still reset the trim and load its own edit file.
    let prev_edit_source = s.edit.source.clone();
    match s.try_init() {
        Ok(true) => {
            let fps = s.playback.fps();
            let total = s.playback.total_frames().unwrap_or(0);

            s.clamp_targets();
            let clamped_fov = s.pose.current_fov_deg();
            if let Some(bridge) = s.bridge.as_mut() {
                bridge.renderer_mut().pipeline_mut().set_fov(clamped_fov);
            }
            let img = s.render_current();
            // Seed calibration slider values from the baseline layout.
            let layout = s.cal_baseline_layout.clone();

            let (in_w, in_h) = s.playback.input_dimensions().unwrap_or((0, 0));

            // Snapshot current lens params as the fine-tune baseline so
            // Reset Lens can restore them. For manual match.json loads
            // this comes from the loaded calibration directly.
            let lens_baseline = s.bridge.as_ref().map(|b| {
                let cal = b.renderer().pipeline().calibration();
                (cal.left.clone(), cal.right.clone())
            });
            if let Some((l, r)) = lens_baseline.as_ref() {
                s.cal_baseline_left_params = Some(l.clone());
                s.cal_baseline_right_params = Some(r.clone());
            }
            // Same for viewport-level settings (rig tilt, blend width).
            let rig_tilt_rad = s
                .bridge
                .as_ref()
                .map(|b| b.renderer().pipeline().viewport().rig_tilt);
            let rig_roll_rad = s
                .bridge
                .as_ref()
                .map(|b| b.renderer().pipeline().viewport().rig_roll);
            let blend_width = s
                .bridge
                .as_ref()
                .map(|b| b.renderer().pipeline().viewport().blend_width);
            // Lens-correction strength came in via the loaded calibration and
            // the renderer was seeded with it at bridge creation; mirror it
            // into AppState so a later save re-persists the right value.
            let lens_correction = s.calibration.as_ref().map(|c| c.lens_correction_amount);
            if let Some(lc) = lens_correction {
                s.lens_correction_amount = lc;
            }

            if let Some(app) = app_weak.upgrade() {
                app.set_files_loaded(true);
                // Light planned camera: lookahead fit against system RAM.
                if in_w > 0 && in_h > 0 {
                    let (green, red) = light_lookahead_ram_fit(in_w, in_h, fps);
                    app.set_light_lookahead_green_max(green);
                    app.set_light_lookahead_red_min(red);
                    log::info!(
                        "Light lookahead RAM fit: comfortable <= {green:.0}s, risky >= {red:.0}s"
                    );
                }
                // Lookahead VRAM risk thresholds for the export slider. The
                // pool stores source-resolution frames (re-rendered into the
                // export), so the ceiling scales with source resolution, not
                // output. Budget = total VRAM minus a reserve for
                // decode/stitch/encode/AI; the preview is freed during export,
                // so it is not counted here.
                match s
                    .bridge
                    .as_ref()
                    .and_then(|b| b.renderer().gpu().available_vram())
                {
                    Some((free, total)) if total > 0 && in_w > 0 && in_h > 0 => {
                        let budget = budget_for_lookahead(free, total);
                        let fit = reco_core::session::lookahead_fit(in_w, in_h, 1, budget, fps);
                        app.set_lookahead_green_max(fit.safe_secs as f32);
                        app.set_lookahead_red_min(fit.max_secs as f32);
                        app.set_lookahead_risk_active(true);
                        log::info!(
                            "Lookahead VRAM fit: safe<={:.1}s tight<={:.1}s @ {in_w}x{in_h}, \
                             budget {:.1} GB",
                            fit.safe_secs,
                            fit.max_secs,
                            budget as f64 / 1e9,
                        );
                        // VRAM-aware default: if the current lookahead would
                        // not fit (red zone = guaranteed export failure), seed
                        // it to the comfortable value instead. This only
                        // rescues an unusable value; a lookahead that already
                        // fits is left as the user set it, so a deliberate
                        // in-budget choice is never overridden.
                        if app.get_export_lookahead_secs() as f64 > fit.max_secs {
                            let safe = fit.safe_secs as f32;
                            app.set_export_lookahead_secs(safe);
                            log::info!(
                                "Lookahead lowered to {safe:.1}s to fit VRAM \
                                 (chosen value exceeded the {:.1}s ceiling)",
                                fit.max_secs,
                            );
                        }
                    }
                    _ => app.set_lookahead_risk_active(false),
                }
                // The match's own masks count too, not just the calibration's.
                sync_field_masks(&mut s, &app);
                sync_frame_display(&app, s.playback.frame_index(), total, fps);
                app.set_fps(fps as f32);
                app.set_status_text(format!("Ready - {:.0} fps - {total} frames", fps).into());
                // The export trim defaults to the whole clip. When the input
                // length changes (new file, appended segments, or a shorter
                // clip) a previously seeded trim end would stick to the old
                // duration and silently truncate the export, so refresh it
                // here. A manual trim survives a calibration-only reload,
                // where the frame total is unchanged.
                reset_for_new_input(&mut s, &app, prev_total, prev_edit_source, total, fps);
                if let Some(img) = img {
                    app.set_preview_frame(img);
                }
                if let Some(layout) = layout {
                    let rig = s.calibration.as_ref().is_some_and(|c| c.rig.is_some());
                    sync_cal_layout_ui(&app, &layout, rig);
                    app.set_cal_dirty(false);
                }
                if let Some(rt) = rig_tilt_rad {
                    app.set_rig_tilt(rt.to_degrees());
                }
                if let Some(rr) = rig_roll_rad {
                    app.set_rig_roll(rr.to_degrees());
                }
                if let Some(bw) = blend_width {
                    app.set_blend_width(bw);
                }
                if let Some(lc) = lens_correction {
                    app.set_lens_correction_amount(lc);
                }
                if let Some(cal) = s.calibration.as_ref() {
                    app.set_sync_offset(cal.sync_offset as i32);
                }
                app.set_fov(clamped_fov);
                // Manual calibration JSON does not embed lens-profile info,
                // so clear the display (hide the lens card) and just show
                // the candidates count for this resolution so the user
                // still knows how many database entries could match.
                set_lens_profile_props(&app, None, None, in_w, in_h);
                // Lens fine-tune sliders are seeded from the loaded
                // calibration's camera params either way; the Lens
                // fine-tune section is gated on `files-loaded` in Slint.
                if let Some((l, r)) = lens_baseline.as_ref() {
                    set_lens_sliders(&app, l, r);
                    app.set_lens_dirty(false);
                }
                // Seed export dialog output filename suggestion to
                // sit next to the left-video file for convenience.
                let left_path = s.left_path.clone();
                if let Some(left_path) = left_path {
                    let suggested = left_path.with_file_name(format!(
                        "{}_stitched.mp4",
                        left_path
                            .file_stem()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_else(|| "reco".into())
                    ));
                    app.set_export_output_path(suggested.to_string_lossy().to_string().into());
                }

                if let Some(ref t) = s.telemetry {
                    let gpu = s
                        .bridge
                        .as_ref()
                        .map(|b| {
                            let g = b.renderer().gpu();
                            format!("{} ({:?})", g.gpu_name(), g.backend_name())
                        })
                        .unwrap_or_else(|| "unknown".into());
                    let os = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
                    let (ai_status, _) = ai_capability_summary();
                    t.context(&gpu, &os, &ai_status);
                    let (w, h) = s.playback.input_dimensions().unwrap_or((0, 0));
                    let fps = s.playback.fps();
                    let decoder = s
                        .bridge
                        .as_ref()
                        .map(|_| "D3D11VA/NVDEC/VT")
                        .unwrap_or("unknown");
                    let sync = s.calibration.as_ref().map(|c| c.sync_offset).unwrap_or(0);
                    t.source_info(w, h, fps, decoder, sync);
                }
            }
        }
        Ok(false) => {
            // Not all files selected yet - update status.
            let s_ref = &*s;
            let missing: Vec<&str> = [
                s_ref.left_path.is_none().then_some("left video"),
                s_ref.right_path.is_none().then_some("right video"),
                s_ref.calibration_path.is_none().then_some("calibration"),
            ]
            .into_iter()
            .flatten()
            .collect();

            if let Some(app) = app_weak.upgrade() {
                app.set_status_text(format!("Still need: {}", missing.join(", ")).into());
            }
        }
        Err(e) => {
            log::error!("Init error: {e}");
            if let Some(app) = app_weak.upgrade() {
                // Batch G emits "invalid input path (...): <reason>" for
                // validation failures. Classify so the toast carries a
                // reason-specific title; fall back to generic "Init
                // failed" otherwise.
                let (title, body) = classify_init_error(&e);
                app.set_status_text(title.clone().into());
                app.set_files_loaded(false);
                s.toasts.push(Severity::Error, title, body);
                crate::toast::sync_to_ui(&s.toasts, &app);
            }
        }
    }
}

/// Inspect an init error string and decide what to show the user.
///
/// Batch G's `SourceError::InvalidPath` display format is
/// `"invalid input path (path): reason"`. We substring-match to pick
/// a friendlier title; the full stringified error becomes the body.
fn classify_init_error(err: &str) -> (String, String) {
    if err.contains("invalid input path") {
        let title = if err.contains("file not found") {
            "File not found"
        } else if err.contains("permission denied") {
            "Permission denied"
        } else if err.contains("file is empty") {
            "Empty file"
        } else if err.contains("not a regular file") {
            "Not a video file"
        } else {
            "Invalid file"
        };
        (title.to_string(), err.to_string())
    } else {
        ("Init failed".to_string(), err.to_string())
    }
}

/// Handle a calibration result from the background thread.
fn handle_calibration_result(
    result: CalibrationResult,
    state: &mut AppState,
    app_weak: &slint::Weak<RecoApp>,
) {
    if let Some(app) = app_weak.upgrade() {
        app.set_calibrating(false);
    }

    match result {
        Ok(output) => {
            let confidence = output.confidence;
            let total_matches = output.total_matches;
            if let Some(ref t) = state.telemetry {
                t.calibration_complete(confidence, total_matches);
            }
            let left_profile = output.left_lens_profile.clone();
            let right_profile = output.right_lens_profile.clone();
            let review_note = output.review_note.clone();
            let needs_leveling = output.needs_leveling;
            // Either camera resolving to a Fallback profile means no real
            // camera match was found - the user must know, because it is the
            // most common reason calibration looks wrong or fails outright.
            let used_fallback = [left_profile.as_ref(), right_profile.as_ref()]
                .into_iter()
                .flatten()
                .any(|p| matches!(p.source, ProfileSource::Fallback));
            // As in `try_init_and_update`: a first calibration of new inputs
            // must also set up the timeline, trim and edit file.
            let prev_total = state.playback.total_frames();
            let prev_edit_source = state.edit.source.clone();
            match state.init_with_calibration(output.calibration) {
                Ok(true) => {
                    let fps = state.playback.fps();
                    let total = state.playback.total_frames().unwrap_or(0);
                    state.reset_view();
                    state.clamp_targets();
                    let clamped_fov = state.pose.current_fov_deg();
                    if let Some(bridge) = state.bridge.as_mut() {
                        bridge.renderer_mut().pipeline_mut().set_fov(clamped_fov);
                    }
                    let img = state.render_current();
                    let (in_w, in_h) = state.playback.input_dimensions().unwrap_or((0, 0));

                    // Snapshot camera intrinsics as the Lens fine-tune
                    // baseline so Reset Lens can restore them after
                    // manual edits.
                    let lens_baseline = state.bridge.as_ref().map(|b| {
                        let cal = b.renderer().pipeline().calibration();
                        (cal.left.clone(), cal.right.clone())
                    });
                    if let Some((l, r)) = lens_baseline.as_ref() {
                        state.cal_baseline_left_params = Some(l.clone());
                        state.cal_baseline_right_params = Some(r.clone());
                    }

                    // Grab the layout baseline so the Calibration sliders
                    // (intersect, camera-axis offset, x_ty) show the
                    // auto-calibrated values instead of 0. Without this
                    // the preview looks correct while the sliders read
                    // 0; clicking any of them snaps the layout to ~0
                    // and destroys the calibration.
                    let layout_baseline = state.cal_baseline_layout.clone();
                    // Same idea for rig tilt and blend width: read the
                    // calibrated values off the viewport so the View
                    // panel sliders match what the preview actually shows.
                    let rig_tilt_rad = state
                        .bridge
                        .as_ref()
                        .map(|b| b.renderer().pipeline().viewport().rig_tilt);
                    // rig_roll was previously omitted here (only the manual
                    // load restored it), so an auto-calibrated roll left the
                    // slider at 0 while the preview was corrected - touching
                    // it then snapped roll back to 0 and broke the cal.
                    let rig_roll_rad = state
                        .bridge
                        .as_ref()
                        .map(|b| b.renderer().pipeline().viewport().rig_roll);
                    let blend_width = state
                        .bridge
                        .as_ref()
                        .map(|b| b.renderer().pipeline().viewport().blend_width);
                    let lens_correction =
                        state.calibration.as_ref().map(|c| c.lens_correction_amount);
                    if let Some(lc) = lens_correction {
                        state.lens_correction_amount = lc;
                    }

                    // Auto-save calibration next to the left video so
                    // it appears in Recent and can be reloaded.
                    if let Some(left) = state.left_path.as_ref() {
                        let cal_path = left.with_file_name(format!(
                            "{}_calibration.json",
                            left.file_stem()
                                .map(|s| s.to_string_lossy().into_owned())
                                .unwrap_or_else(|| "reco".into())
                        ));
                        if let Some(cal) = state.calibration.as_ref() {
                            match serde_json::to_string_pretty(cal) {
                                Ok(json) => match std::fs::write(&cal_path, json) {
                                    Ok(()) => {
                                        log::info!(
                                            "Auto-saved calibration to {}",
                                            cal_path.display()
                                        );
                                        state.calibration_path = Some(cal_path.clone());
                                        state.user_settings.push_calibration(cal_path.clone());
                                    }
                                    Err(e) => {
                                        log::warn!("Failed to auto-save calibration: {e}");
                                    }
                                },
                                Err(e) => {
                                    log::warn!("Failed to serialize calibration: {e}");
                                }
                            }
                        }
                    }

                    if let Some(app) = app_weak.upgrade() {
                        let cal_label = state
                            .calibration_path
                            .as_ref()
                            .map(|p| display_name(p))
                            .unwrap_or_else(|| "(auto-calibrated)".into());
                        app.set_files_loaded(true);
                        reset_for_new_input(state, &app, prev_total, prev_edit_source, total, fps);
                        sync_field_masks(state, &app);
                        app.set_calibration_path(cal_label.into());
                        sync_recent_paths(&state.user_settings, &app);
                        sync_frame_display(&app, state.playback.frame_index(), total, fps);
                        app.set_fps(fps as f32);
                        app.set_status_text(
                            format!("Auto-calibrated - {:.0} fps - {total} frames", fps,).into(),
                        );
                        if let Some(img) = img {
                            app.set_preview_frame(img);
                        }
                        if let Some(layout) = layout_baseline.as_ref() {
                            let rig = state.calibration.as_ref().is_some_and(|c| c.rig.is_some());
                            sync_cal_layout_ui(&app, layout, rig);
                            app.set_cal_dirty(false);
                        }
                        if let Some(rt) = rig_tilt_rad {
                            app.set_rig_tilt(rt.to_degrees());
                        }
                        if let Some(rr) = rig_roll_rad {
                            app.set_rig_roll(rr.to_degrees());
                        }
                        if let Some(bw) = blend_width {
                            app.set_blend_width(bw);
                        }
                        if let Some(lc) = lens_correction {
                            app.set_lens_correction_amount(lc);
                        }
                        if let Some(cal) = state.calibration.as_ref() {
                            app.set_sync_offset(cal.sync_offset as i32);
                        }
                        app.set_fov(clamped_fov);
                        set_lens_profile_props(&app, left_profile, right_profile, in_w, in_h);
                        if let Some((l, r)) = lens_baseline.as_ref() {
                            set_lens_sliders(&app, l, r);
                            app.set_lens_dirty(false);
                        }

                        if confidence < 0.5 {
                            log::warn!(
                                "Low calibration confidence ({:.0}%, {total_matches} matches). \
                                 Stitch quality may be poor.",
                                confidence * 100.0
                            );
                            state.toasts.push(
                                Severity::Warn,
                                "Low calibration confidence",
                                format!(
                                    "{:.0}% confidence ({total_matches} matches). \
                                     Try recording with more camera overlap.",
                                    confidence * 100.0
                                ),
                            );
                            crate::toast::sync_to_ui(&state.toasts, &app);
                        }
                        if let Some(reason) = review_note.as_ref() {
                            log::warn!("Camera-rig calibration not confirmed: {reason}");
                            state.toasts.push(
                                Severity::Warn,
                                "Check the stitch",
                                format!(
                                    "The calibration's own checks did not confirm it ({reason}). \
                                     Look at the seam on a few frames; if lines are doubled, \
                                     re-calibrate from another moment."
                                ),
                            );
                            crate::toast::sync_to_ui(&state.toasts, &app);
                        }
                        if needs_leveling {
                            state.toasts.push(
                                Severity::Info,
                                "Level the picture",
                                "The camera-rig calibration can't tell which way is level. \
                                 Set Rig tilt and Rig roll in the View panel, then save.",
                            );
                            crate::toast::sync_to_ui(&state.toasts, &app);
                        }
                        if used_fallback {
                            log::warn!(
                                "calibration used a GENERIC fallback lens profile (no \
                                 camera match at {in_w}x{in_h}); stitch quality may be \
                                 poor and the optimizer can fail to converge"
                            );
                            state.toasts.push(
                                Severity::Warn,
                                "Using a generic lens profile",
                                format!(
                                    "No lens profile matched your camera at {in_w}x{in_h}, \
                                     so a generic one was used. If the stitch looks wrong, \
                                     load a lens profile or adjust the Lens sliders."
                                ),
                            );
                            crate::toast::sync_to_ui(&state.toasts, &app);
                        }
                    }
                }
                Ok(false) => {}
                Err(e) => {
                    log::error!("Post-calibration init: {e}");
                    if let Some(app) = app_weak.upgrade() {
                        app.set_status_text("Post-calibration init failed".into());
                        state.toasts.push(Severity::Error, "Init failed", e.clone());
                        crate::toast::sync_to_ui(&state.toasts, &app);
                    }
                }
            }
        }
        Err(e) => {
            log::error!("Auto-calibration failed: {e}");
            if let Some(ref t) = state.telemetry {
                t.calibration_error(&e.to_string());
            }
            // Critical: unload the live pipeline so the preview stops
            // rendering whatever it was showing before. Otherwise the
            // preview keeps playing the OLD right/left video while the
            // state thinks the new paths are active - and export would
            // read the new paths and produce garbage. Flipping
            // `files-loaded=false` forces the user to re-pick or
            // re-calibrate from a clean state.
            state.unload_pipeline();
            if let Some(app) = app_weak.upgrade() {
                app.set_files_loaded(false);
                app.set_status_text("Calibration failed".into());
                // Toast wants a display-ready message; stringify at
                // the UI boundary (not across the mpsc channel).
                state
                    .toasts
                    .push(Severity::Error, "Auto-calibration failed", e.to_string());
                crate::toast::sync_to_ui(&state.toasts, &app);
            }
        }
    }
}

/// The scoreboard look as set in the panel.
fn scoreboard_style_from_ui(app: &RecoApp) -> scoreboard::ScoreboardStyle {
    let position = usize::try_from(app.get_sb_position())
        .ok()
        .and_then(|i| scoreboard::Position::ALL.get(i).copied())
        .unwrap_or_default();
    scoreboard::ScoreboardStyle {
        position,
        size: app.get_sb_size(),
        text_color: app.get_sb_text_color().trim().to_string(),
        box_color: app.get_sb_box_color().trim().to_string(),
        box_opacity: app.get_sb_box_opacity() / 100.0,
        shadow: app.get_sb_shadow(),
        team_colors: app.get_sb_team_colors(),
    }
    .sanitized()
}

fn swatch(color: &str) -> slint::Color {
    match scoreboard::parse_color(color) {
        Some([r, g, b]) => slint::Color::from_rgb_u8(r, g, b),
        None => slint::Color::from_argb_u8(0, 0, 0, 0),
    }
}

/// Show the saved scoreboard look in the panel.
fn sync_scoreboard_style(s: &AppState, app: &RecoApp) {
    let style = s.user_settings.scoreboard.sanitized();
    app.set_sb_show(s.user_settings.show_scoreboard);
    app.set_sb_position(style.position.index() as i32);
    app.set_sb_size(style.size);
    app.set_sb_text_color(style.text_color.clone().into());
    app.set_sb_box_color(style.box_color.clone().into());
    app.set_sb_box_opacity(style.box_opacity * 100.0);
    app.set_sb_shadow(style.shadow);
    app.set_sb_team_colors(style.team_colors);
    app.set_sb_text_swatch(swatch(&style.text_color));
    app.set_sb_box_swatch(swatch(&style.box_color));
    app.set_sb_name_max(scoreboard::NAME_MAX_CHARS as i32);
}

/// Show the log's teams and scores (with the user's fixes).
fn sync_scoreboard_rows(s: &AppState, app: &RecoApp) {
    let Some(entry) = s.game_log.as_ref() else {
        app.set_sb_rows(Rc::new(slint::VecModel::<ScoreRow>::default()).into());
        app.set_sb_note(slint::SharedString::new());
        app.set_sb_edited(false);
        app.set_sb_preview_visible(false);
        return;
    };
    let (home, away) = scoreboard::teams(entry);
    app.set_sb_home_name(scoreboard::clamp_name(home.label()).into());
    app.set_sb_away_name(scoreboard::clamp_name(away.label()).into());
    app.set_sb_home_color(home.color.clone().into());
    app.set_sb_away_color(away.color.clone().into());
    app.set_sb_home_swatch(swatch(&home.color));
    app.set_sb_away_swatch(swatch(&away.color));
    let (hs, as_) = (
        scoreboard::Side::of(&home).name,
        scoreboard::Side::of(&away).name,
    );
    let mut score = (0, 0);
    let mut unplaced = 0;
    let rows: Vec<ScoreRow> = scoreboard::score_events(entry)
        .iter()
        .map(|e| {
            score = scoreboard::add_points(score, e);
            let at = game_log::timeline_secs(&entry.recordings, e.ms as f64);
            if at.is_none() {
                unplaced += 1;
            }
            ScoreRow {
                time: at
                    .map(format_clock)
                    .unwrap_or_else(|| "not in the videos".into())
                    .into(),
                team: i32::from(e.team.as_deref() == Some("away")),
                points: e.points.unwrap_or(0),
                running: format!("{hs} {} \u{2013} {} {as_}", score.0, score.1).into(),
                placed: at.is_some(),
            }
        })
        .collect();
    app.set_sb_rows(Rc::new(slint::VecModel::from(rows)).into());
    app.set_sb_edited(entry.scoreboard != scoreboard::ScoreEdits::default());
    app.set_sb_note(if unplaced > 0 {
        format!("{unplaced} score(s) happened while no video was recording; they count toward the later totals.").into()
    } else {
        slint::SharedString::new()
    });
}

/// Redraw the preview's scoreboard for the playhead, when what it shows
/// changed.
fn refresh_scoreboard_preview(s: &mut AppState, app: &RecoApp) {
    let frame = app.get_preview_frame().size();
    let entry = match s.game_log.as_ref() {
        Some(e) if s.user_settings.show_scoreboard && frame.width > 0 && frame.height > 0 => e,
        _ => {
            app.set_sb_preview_visible(false);
            s.sb_preview_key = None;
            return;
        }
    };
    let fps = app.get_fps();
    let secs = if fps > 0.0 {
        f64::from(app.get_current_frame()) / f64::from(fps)
    } else {
        0.0
    };
    let (changes, _) =
        scoreboard::score_changes(&scoreboard::score_events(entry), &entry.recordings);
    let score = scoreboard::score_at(&changes, secs);
    let (home, away) = scoreboard::teams(entry);
    let (home, away) = (scoreboard::Side::of(&home), scoreboard::Side::of(&away));
    let style = s.user_settings.scoreboard.sanitized();
    let key = format!(
        "{score:?}{home:?}{away:?}{style:?}{}x{}",
        frame.width, frame.height
    );
    if s.sb_preview_key.as_deref() == Some(key.as_str()) {
        return;
    }
    match scoreboard::render(&style, &home, &away, score, frame.width, frame.height) {
        Ok(img) => {
            let buffer = slint::SharedPixelBuffer::<slint::Rgba8Pixel>::clone_from_slice(
                img.rgba(),
                img.width(),
                img.height(),
            );
            let (fw, fh) = (frame.width as f32, frame.height as f32);
            app.set_sb_preview(slint::Image::from_rgba8(buffer));
            app.set_sb_preview_x(img.x() as f32 / fw);
            app.set_sb_preview_y(img.y() as f32 / fh);
            app.set_sb_preview_w(img.width() as f32 / fw);
            app.set_sb_preview_h(img.height() as f32 / fh);
            app.set_sb_preview_visible(true);
            s.sb_preview_key = Some(key);
        }
        Err(e) => {
            log::warn!("Scoreboard preview: {e}");
            app.set_sb_preview_visible(false);
        }
    }
}

/// The score events to edit: the user's list, made from the log's on the
/// first change.
fn edited_scores(entry: &mut game_log::GameLogEntry) -> &mut Vec<game_log::LogEvent> {
    if entry.scoreboard.scores.is_none() {
        entry.scoreboard.scores = Some(scoreboard::score_events(entry));
    }
    let scores = entry.scoreboard.scores.as_mut().expect("just set");
    scores.sort_by_key(|e| e.ms);
    scores
}

/// After a scoreboard change: save with the match, show it.
fn scoreboard_changed(s: &mut AppState, app: &RecoApp) {
    s.edit.dirty_since.set(Some(Instant::now()));
    sync_scoreboard_rows(s, app);
    s.sb_preview_key = None;
    refresh_scoreboard_preview(s, app);
}

fn register_scoreboard_callbacks(app: &RecoApp, state: &Rc<RefCell<AppState>>) {
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_sb_style_changed(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let style = scoreboard_style_from_ui(&app);
        app.set_sb_text_swatch(swatch(&app.get_sb_text_color()));
        app.set_sb_box_swatch(swatch(&app.get_sb_box_color()));
        s.user_settings.scoreboard = style;
        s.user_settings.show_scoreboard = app.get_sb_show();
        s.user_settings.save();
        s.sb_preview_key = None;
        refresh_scoreboard_preview(&mut s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_sb_teams_changed(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(entry) = s.game_log.as_mut() else {
            return;
        };
        let team = |name: slint::SharedString, color: slint::SharedString| {
            let n: String = name.chars().take(scoreboard::NAME_MAX_CHARS).collect();
            game_log::Team {
                name: n,
                short: String::new(),
                color: color.trim().to_string(),
            }
        };
        let home = team(app.get_sb_home_name(), app.get_sb_home_color());
        let away = team(app.get_sb_away_name(), app.get_sb_away_color());
        // Typing past the limit: keep the field at the limit.
        if app.get_sb_home_name().chars().count() > scoreboard::NAME_MAX_CHARS {
            app.set_sb_home_name(home.name.clone().into());
        }
        if app.get_sb_away_name().chars().count() > scoreboard::NAME_MAX_CHARS {
            app.set_sb_away_name(away.name.clone().into());
        }
        app.set_sb_home_swatch(swatch(&home.color));
        app.set_sb_away_swatch(swatch(&away.color));
        entry.scoreboard.home = Some(home);
        entry.scoreboard.away = Some(away);
        s.edit.dirty_since.set(Some(Instant::now()));
        s.sb_preview_key = None;
        refresh_scoreboard_preview(&mut s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_sb_refresh(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        // Skipped while the state is busy; the next frame redraws.
        if let Ok(mut s) = state_ref.try_borrow_mut() {
            refresh_scoreboard_preview(&mut s, &app);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_sb_row_team(move |i, team| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(entry) = s.game_log.as_mut() else {
            return;
        };
        if let Some(e) = usize::try_from(i)
            .ok()
            .and_then(|i| edited_scores(entry).get_mut(i))
        {
            e.team = Some(if team == 1 { "away" } else { "home" }.into());
        }
        scoreboard_changed(&mut s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_sb_row_points(move |i, points| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(entry) = s.game_log.as_mut() else {
            return;
        };
        if let Some(e) = usize::try_from(i)
            .ok()
            .and_then(|i| edited_scores(entry).get_mut(i))
        {
            e.points = Some(points.clamp(1, 3));
        }
        scoreboard_changed(&mut s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_sb_row_to_playhead(move |i| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let secs = playhead_secs(&s);
        let Some(entry) = s.game_log.as_mut() else {
            return;
        };
        let Some(ms) = scoreboard::phone_ms_at(&entry.recordings, secs) else {
            s.toasts.push(
                Severity::Warn,
                "Can't move the score here",
                "The playhead is in a recording the game log isn't lined up with.",
            );
            crate::toast::sync_to_ui(&s.toasts, &app);
            return;
        };
        if let Some(e) = usize::try_from(i)
            .ok()
            .and_then(|i| edited_scores(entry).get_mut(i))
        {
            e.ms = ms;
        }
        scoreboard_changed(&mut s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_sb_row_delete(move |i| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(entry) = s.game_log.as_mut() else {
            return;
        };
        let scores = edited_scores(entry);
        if let Ok(i) = usize::try_from(i)
            && i < scores.len()
        {
            scores.remove(i);
        }
        scoreboard_changed(&mut s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_sb_row_go(move |i| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let secs = {
            let s = state_ref.borrow();
            let Some(entry) = s.game_log.as_ref() else {
                return;
            };
            let events = scoreboard::score_events(entry);
            let Some(e) = usize::try_from(i).ok().and_then(|i| events.get(i)) else {
                return;
            };
            game_log::timeline_secs(&entry.recordings, e.ms as f64)
        };
        let clip = app.get_clip_duration_secs();
        if let Some(secs) = secs
            && clip > 0.0
        {
            app.invoke_seek((secs as f32 / clip).clamp(0.0, 1.0));
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_sb_add(move |team, points| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let secs = playhead_secs(&s);
        let Some(entry) = s.game_log.as_mut() else {
            return;
        };
        let Some(ms) = scoreboard::phone_ms_at(&entry.recordings, secs) else {
            s.toasts.push(
                Severity::Warn,
                "Can't add a score here",
                "The playhead is in a recording the game log isn't lined up with.",
            );
            crate::toast::sync_to_ui(&s.toasts, &app);
            return;
        };
        let scores = edited_scores(entry);
        scores.push(game_log::LogEvent {
            ms,
            kind: "score".into(),
            team: Some(if team == 1 { "away" } else { "home" }.into()),
            points: Some(points.clamp(1, 3)),
        });
        scores.sort_by_key(|e| e.ms);
        scoreboard_changed(&mut s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_sb_reset(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(entry) = s.game_log.as_mut() else {
            return;
        };
        entry.scoreboard = scoreboard::ScoreEdits::default();
        scoreboard_changed(&mut s, &app);
    });
}

/// What a camera review is built from, gathered on the UI thread.
#[cfg(feature = "autocam")]
struct ReviewInputs {
    calibration: MatchCalibration,
    config: reco_autocam::AutocamConfig,
    coverage: reco_core::projection::CoverageBoundary,
    aspect: f32,
    fps: f32,
    masks: Vec<reco_core::calibration::FieldRoiChange>,
}

/// Fill the export panel from the saved settings, once a session; later
/// calls keep it as the user left it. The panel holds the export (and
/// AI camera) settings that other tools, such as the camera review, read.
fn seed_export_panel(s: &mut AppState, app: &RecoApp) {
    if s.export_panel_seeded {
        return;
    }
    // Seed from persisted user defaults first (codec, quality,
    // model path) so the dialog reflects the user's last
    // choices across sessions...
    app.set_export_codec(s.user_settings.default_codec.clone().into());
    app.set_export_quality(s.user_settings.default_quality.clone().into());
    if let Some(model_path) = s.user_settings.ai_model_path.as_ref() {
        app.set_export_model_path(model_path.to_string_lossy().to_string().into());
    }
    app.set_export_player_model_path(
        s.user_settings
            .ai_player_model_path
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default()
            .into(),
    );
    app.set_export_ball_crop_model_path(
        s.user_settings
            .ai_ball_crop_model_path
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default()
            .into(),
    );
    app.set_export_detection_interval(s.user_settings.ai_ball_interval.max(1) as i32);
    apply_planned_ui(app, &s.user_settings.planned);
    app.set_export_player_every(s.user_settings.ai_player_every.max(1) as i32);
    let field_conf = s.user_settings.ai_ball_confidence.clamp(0.05, 0.95);
    let ball_mode_conf = s.user_settings.ai_ball_mode_confidence.clamp(0.05, 0.95);
    app.set_export_ball_confidence_field(field_conf);
    app.set_export_ball_confidence_ball(ball_mode_conf);
    app.set_export_ball_confidence(if app.get_export_tracking_mode() == "ball" {
        ball_mode_conf
    } else {
        field_conf
    });
    app.set_export_player_confidence(s.user_settings.ai_player_confidence.clamp(0.05, 0.95));
    // The panel as last used, then the chosen profile to
    // compare against.
    if let Some(last) = s.user_settings.last_export.clone() {
        let views = last.apply(app);
        views.set_in(&mut s.camera_framing);
    }
    s.profile_base = s
        .user_settings
        .export_profile
        .as_deref()
        .and_then(|n| profiles::load(n).ok());
    sync_profiles(s, app);
    sync_framing(s, app);
    s.export_panel_seeded = true;
}

/// The review's inputs from the current match and export settings, or
/// why there is nothing to review.
#[cfg(feature = "autocam")]
fn review_inputs(app: &RecoApp, s: &AppState) -> Result<ReviewInputs, String> {
    let calibration = s.calibration.clone().ok_or("Load a match first.")?;
    let (Some(left), Some(right)) = (
        s.left_input.clone().or_else(|| {
            s.left_path
                .clone()
                .map(reco_io::stitch_job::InputPath::Single)
        }),
        s.right_input.clone().or_else(|| {
            s.right_path
                .clone()
                .map(reco_io::stitch_job::InputPath::Single)
        }),
    ) else {
        return Err("Load a match first.".into());
    };
    let coverage = s
        .bridge
        .as_ref()
        .map(|b| b.renderer().coverage().clone())
        .ok_or("The preview isn't ready yet.")?;
    let ac = autocam_ui_config(
        app,
        &s.field_masks,
        &s.not_ball,
        s.camera_framing,
        &s.recording_sync,
    );
    if !ac.enabled || ac.tracking_mode == "sweep" {
        return Err("Turn on the AI camera (field tracking) in the export settings.".into());
    }
    if ac.plan_mode() != Some(reco_autocam::planner::PlanMode::Full) {
        return Err(
            "The review shows the planned camera: set the export's camera to \
                    \"planned, two passes\"."
                .into(),
        );
    }
    let mut config = crate::export::autocam_config(&ac, false, calibration.field_roi.as_ref());
    let fps = s.playback.fps() as f32;
    let Some(path) = crate::detections::review_file(&config, &left, &right, fps) else {
        return Err(format!(
            "No saved detections yet ({} not found): export once with the planned camera \
             (two passes) to save them.",
            crate::detections::path_for(&left).display()
        ));
    };
    config = config.with_detections(reco_autocam::detections_cache::DetectionCache {
        mode: reco_autocam::detections_cache::CacheMode::Replay,
        path,
        videos: vec![
            left.first_path().to_path_buf(),
            right.first_path().to_path_buf(),
        ],
    });
    if ac.planned.stabilize {
        let (stab, _) =
            crate::export::stabilizer_setup(&left, &right, &calibration, &ac, f64::from(fps));
        config.sway_corrections = crate::export::sway_file_covering(
            &left,
            &right,
            &calibration,
            &ac,
            &[],
            f64::from(fps),
        )
        .map(|f| std::sync::Arc::new(f.corrections(&stab)));
    }
    let masks = if s.field_masks.is_empty() {
        calibration
            .field_roi
            .clone()
            .map(|roi| {
                vec![reco_core::calibration::FieldRoiChange {
                    start_secs: 0.0,
                    roi,
                }]
            })
            .unwrap_or_default()
    } else {
        s.field_masks.clone()
    };
    let (w, h) = (
        app.get_export_width().max(1),
        app.get_export_height().max(1),
    );
    // The export plans with the view's true shape: a picture height below
    // 1 narrows it (see StitchPipeline::view_aspect).
    Ok(ReviewInputs {
        calibration,
        config,
        coverage,
        aspect: w as f32 / h as f32 * s.vertical_scale().min(1.0),
        fps,
        masks,
    })
}

/// Show the whole court: centred on the planned panorama, wide enough to
/// see it all, tilted as the planned camera holds it.
#[cfg(feature = "autocam")]
fn review_wide_view(s: &mut AppState) {
    let Some(data) = s.review.as_ref() else {
        return;
    };
    let scene = &data.review.scene;
    let (lo, hi) = (scene.view_yaw_min_deg, scene.view_yaw_max_deg);
    let (lo, hi) = if hi > lo && hi - lo < 300.0 {
        (lo, hi)
    } else {
        (-60.0, 60.0)
    };
    let yaw = ((lo + hi) * 0.5).to_radians() as f32;
    let aspect = s.bridge.as_ref().map_or(16.0 / 9.0, |b| {
        let (w, h) = b.viewport_size();
        w as f64 / h.max(1) as f64
    });
    let fov = reco_autocam::planner::fov_from_half_width((hi - lo) * 0.5 + 4.0, aspect)
        .clamp(30.0, f64::from(FOV_MAX)) as f32;
    let rig_tilt = s
        .bridge
        .as_ref()
        .map_or(0.0, |b| b.renderer().pipeline().viewport().rig_tilt);
    let pitch = data.review.level_pitch_rad + (yaw.cos() * rig_tilt.tan()).atan();
    let mut t = IntentTranslator::new(&mut s.pose);
    t.dispatch(ControlIntent::Pose(PoseIntent::SetYawRad(yaw)));
    t.dispatch(ControlIntent::Pose(PoseIntent::SetPitchRad(pitch)));
    t.dispatch(ControlIntent::Pose(PoseIntent::SetFovDeg(fov)));
    s.preview_dirty = true;
}

/// Redraw the review's overlay, timeline and summary for the frame on
/// screen.
#[cfg(feature = "autocam")]
fn sync_review_overlay(s: &mut AppState, app: &RecoApp) {
    let secs = playhead_secs(s);
    let (Some(data), Some(bridge), Some((ry, rp))) =
        (s.review.as_ref(), s.bridge.as_ref(), s.last_render_pose)
    else {
        return;
    };
    let pipeline = bridge.renderer().pipeline();
    let (vw, vh) = bridge.viewport_size();
    let aspect = vw as f32 / vh.max(1) as f32;
    let (ew, eh) = (
        app.get_export_width().max(1),
        app.get_export_height().max(1),
    );
    let border = data
        .review
        .camera_at(secs)
        .and_then(|c| Some((c, c.fov_degrees?)))
        .map(|(c, fov)| pipeline.view_border(c.yaw, c.pitch, fov, ew as f32 / eh as f32, 8))
        .unwrap_or_default();
    let ov = review::overlay(
        data,
        secs,
        |yaw, pitch| pipeline.project_to_view(ry, rp, aspect, yaw, pitch),
        &border,
        app.get_review_pic_aspect(),
    );
    let tl = review::timeline(data, secs, f64::from(app.get_review_tl_aspect()));
    let why = review::why(data, secs);
    let boxes: Vec<ReviewBox> = ov
        .boxes
        .iter()
        .map(|b| ReviewBox {
            x: b.x,
            y: b.y,
            w: b.w,
            h: b.h,
            kind: b.kind,
            alpha: b.alpha,
            selected: matches!(
                (&b.pick, &s.review_selected),
                (Some(p), Some(sel)) if p.same(sel)
            ),
        })
        .collect();
    app.set_review_boxes(slint::ModelRc::new(slint::VecModel::from(boxes)));
    app.set_review_frame_path(ov.frame.into());
    app.set_review_mask_path(ov.mask.into());
    app.set_review_trail_path(ov.trail.into());
    app.set_review_why(why.into());
    app.set_review_tl_camera(tl.camera.into());
    app.set_review_tl_edges(tl.frame_edges.into());
    app.set_review_tl_ball(tl.ball.into());
    app.set_review_tl_players(tl.players.into());
    app.set_review_tl_lost(tl.lost.into());
    app.set_review_tl_away(tl.away.into());
    app.set_review_tl_flags(
        review::flag_ticks(
            s.training_flags.iter().map(|f| f.secs),
            secs,
            f64::from(app.get_review_tl_aspect()),
        )
        .into(),
    );
    sync_training_flags(s, app);
    app.set_review_tl_from(format_clock(tl.from.max(0.0)).into());
    app.set_review_tl_to(format_clock(tl.to).into());
    s.review_boxes = ov.boxes;
    sync_review_moment_text(s, app, secs);
}

/// Whether a review moment was checked and found right.
#[cfg(feature = "autocam")]
fn moment_checked(s: &AppState, m: &reco_autocam::review::OffPlay) -> bool {
    s.checked_moments
        .iter()
        .any(|c| c.covers(m.start_secs, m.end_secs))
}

/// The review bar's line on the moment at `secs` (camera away from most
/// players), or how many there are to check.
#[cfg(feature = "autocam")]
fn sync_review_moment_text(s: &AppState, app: &RecoApp, secs: f64) {
    let Some(data) = s.review.as_ref() else {
        return;
    };
    let ms = &data.moments;
    let left = ms.iter().filter(|m| !moment_checked(s, m)).count();
    let here = review::moment_at(ms, secs);
    let text = match here {
        Some(i) => format!(
            "Moment {} of {} at {}: {}.",
            i + 1,
            ms.len(),
            format_clock(ms[i].start_secs),
            review::describe_moment(&ms[i])
        ),
        None if ms.is_empty() => {
            "No moments found where the camera left most of the players.".to_string()
        }
        None => {
            let checked = ms.len() - left;
            format!(
                "{left} moment{} to check where the camera left most of the players{}.",
                if left == 1 { "" } else { "s" },
                if checked > 0 {
                    format!(" ({checked} looked right)")
                } else {
                    String::new()
                }
            )
        }
    };
    let on = here.is_some();
    let checked = here.is_some_and(|i| moment_checked(s, &ms[i]));
    if app.get_review_moment_text() != text.as_str() {
        app.set_review_moment_text(text.into());
    }
    app.set_review_moment_on(on);
    app.set_review_moment_checked(checked);
    app.set_review_moments_left(left as i32);
}

/// Put the review's moments on the main timeline (orange; checked ones
/// green), or clear them when there is no review.
#[cfg(feature = "autocam")]
fn sync_review_moments(s: &AppState, app: &RecoApp) {
    let spans: Vec<MomentSpan> = s
        .review
        .as_ref()
        .map(|d| {
            d.moments
                .iter()
                .map(|m| MomentSpan {
                    start: m.start_secs as f32,
                    end: m.end_secs as f32,
                    checked: moment_checked(s, m),
                })
                .collect()
        })
        .unwrap_or_default();
    app.set_review_moment_spans(slint::ModelRc::new(slint::VecModel::from(spans)));
}

/// Seek the preview to `secs` (on the next timer tick).
fn seek_to_secs(s: &mut AppState, secs: f64) {
    let fps = s.playback.fps();
    let total = s.playback.total_frames().unwrap_or(0);
    if fps <= 0.0 || total == 0 {
        return;
    }
    let fraction = ((secs.max(0.0) * fps) / total as f64).clamp(0.0, 1.0) as f32;
    // Backdated so the timer seeks on its next tick.
    s.pending_seek = Some((
        fraction,
        Instant::now() - Duration::from_millis(SEEK_DEBOUNCE_MS),
    ));
}

/// Leave the review: forget it and put the view back.
#[cfg(feature = "autocam")]
fn close_review(s: &mut AppState, app: &RecoApp) {
    s.review = None;
    s.review_watch.clear();
    s.review_boxes.clear();
    select_review_ball(s, app, None);
    s.review_camera_view = false;
    if let Some((pose, constrained)) = s.review_restore.take() {
        s.use_constrained_look = constrained;
        let mut t = IntentTranslator::new(&mut s.pose);
        t.dispatch(ControlIntent::Pose(PoseIntent::SetYawRad(pose.yaw)));
        t.dispatch(ControlIntent::Pose(PoseIntent::SetPitchRad(pose.pitch)));
        if let Some(fov) = pose.fov_degrees {
            t.dispatch(ControlIntent::Pose(PoseIntent::SetFovDeg(fov)));
            if let Some(bridge) = s.bridge.as_mut() {
                bridge.renderer_mut().pipeline_mut().set_fov(fov);
            }
        }
        s.clamp_targets();
    }
    s.preview_dirty = true;
    app.set_review_mode(false);
    app.set_review_camera_view(false);
    app.set_review_tip("".into());
    app.set_review_boxes(slint::ModelRc::default());
    sync_review_moments(s, app);
}

/// What the review is built from, as text: the export (and AI camera)
/// settings, the field masks, the output size and the saved detections
/// files. The open review is re-planned when it changes.
#[cfg(feature = "autocam")]
fn review_key(app: &RecoApp, s: &AppState) -> String {
    let ac = autocam_ui_config(
        app,
        &s.field_masks,
        &s.not_ball,
        s.camera_framing,
        &s.recording_sync,
    );
    let roi = s.calibration.as_ref().and_then(|c| c.field_roi.as_ref());
    let left = s.left_input.clone().or_else(|| {
        s.left_path
            .clone()
            .map(reco_io::stitch_job::InputPath::Single)
    });
    format!(
        "{}|{}|{}x{}|{}|{}",
        serde_json::to_string(&ac).unwrap_or_default(),
        serde_json::to_string(&roi).unwrap_or_default(),
        app.get_export_width(),
        app.get_export_height(),
        s.vertical_scale(),
        left.as_ref()
            .map(crate::detections::saved_stamp)
            .unwrap_or_default()
    )
}

/// Re-plan the open review once its settings have changed and settled
/// (checked twice a second).
#[cfg(feature = "autocam")]
fn watch_review_settings(s: &mut AppState, app: &RecoApp) {
    if s.review.is_none() || app.get_review_busy() {
        return;
    }
    let now = Instant::now();
    if s.review_watch_at
        .is_some_and(|t| now.duration_since(t) < Duration::from_millis(500))
    {
        return;
    }
    s.review_watch_at = Some(now);
    let key = review_key(app, s);
    if s.review_watch.check(key, now, Duration::from_secs(1)) {
        log::info!("Camera review: settings changed, re-planning");
        start_review_build(s, app);
        if app.get_review_busy() {
            app.set_review_status("Settings changed: re-planning the camera...".into());
        }
    }
}

/// Build the review on a worker thread from the current settings (the
/// result arrives through `review-ready`), or say why it can't be.
#[cfg(feature = "autocam")]
fn start_review_build(s: &mut AppState, app: &RecoApp) {
    s.review_watch.built(review_key(app, s));
    let inputs = match review_inputs(app, s) {
        Ok(i) => i,
        Err(e) => {
            app.set_review_status(e.into());
            return;
        }
    };
    s.review_source = Some((
        inputs.config.detections.as_ref().map(|c| c.path.clone()),
        [
            ("ball", Some(&inputs.config.model_path)),
            ("player", inputs.config.player_model_path.as_ref()),
            ("crop", inputs.config.ball_crop_model_path.as_ref()),
        ]
        .into_iter()
        .filter_map(|(role, p)| {
            p.filter(|p| !p.as_os_str().is_empty())
                .map(|p| training_frames::ModelFile {
                    role: role.into(),
                    path: p.clone(),
                })
        })
        .collect(),
    ));
    app.set_review_busy(true);
    app.set_review_status("Reading the saved detections and planning the camera...".into());
    let slot = std::sync::Arc::clone(&s.review_pending);
    let weak = app.as_weak();
    std::thread::spawn(move || {
        let t0 = Instant::now();
        let result = reco_autocam::review::review(
            &inputs.calibration,
            &inputs.config,
            Some(&inputs.coverage),
            inputs.aspect,
            inputs.fps,
        )
        .map(|r| {
            let hoops = inputs.config.hoop_areas;
            review::ReviewData::new(r, &inputs.calibration, &inputs.masks, hoops)
        });
        log::info!(
            "Camera review: built in {:.1} s",
            t0.elapsed().as_secs_f64()
        );
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = weak.upgrade() {
                app.invoke_review_ready();
            }
        });
    });
}

/// Pick a ball in the review (or none) and show what can be done with it.
#[cfg(feature = "autocam")]
fn select_review_ball(s: &mut AppState, app: &RecoApp, pick: Option<review::BallPick>) {
    s.review_selected = pick;
    let text = match &pick {
        None => String::new(),
        Some(p) if p.mark.is_some() => format!(
            "Picked at {}: marked not the ball (with its whole track).",
            format_clock(p.secs)
        ),
        Some(p) if p.chosen => format!(
            "Picked at {}: the ball the camera follows.",
            format_clock(p.secs)
        ),
        Some(p) => format!(
            "Picked at {}: a ball the camera doesn't follow.",
            format_clock(p.secs)
        ),
    };
    app.set_review_selected(text.into());
    app.set_review_selected_marked(pick.is_some_and(|p| p.mark.is_some()));
    sync_picked_flag(s, app);
}

/// The frame on screen: playback counts the frames it has shown, so the
/// last one shown is one less.
#[cfg(feature = "autocam")]
fn shown_frame(s: &AppState) -> u64 {
    s.playback.frame_index().saturating_sub(1)
}

/// Show the training-frame flags: how many, and whether the playhead's
/// frame is one.
#[cfg(feature = "autocam")]
fn sync_training_flags(s: &AppState, app: &RecoApp) {
    let frame = shown_frame(s);
    app.set_review_flag_count(s.training_flags.len() as i32);
    app.set_review_frame_flagged(s.training_flags.iter().any(|f| f.frame == frame));
}

/// Flag the playhead's frame as a training image, with the ball under the
/// mouse when `at_pointer` and it is over the picture; unflag it if it is
/// flagged.
#[cfg(feature = "autocam")]
fn toggle_training_flag(s: &mut AppState, app: &RecoApp, at_pointer: bool) {
    let frame = shown_frame(s);
    let fps = s.playback.fps();
    let secs = if fps > 0.0 { frame as f64 / fps } else { 0.0 };
    if let Some(i) = s.training_flags.iter().position(|f| f.frame == frame) {
        s.training_flags.remove(i);
        log::info!("Training frames: unflagged {}", format_clock(secs));
    } else {
        let ball = (|| {
            let (x, y) = s.review_hover.filter(|_| at_pointer)?;
            let (data, bridge, (ry, rp)) =
                (s.review.as_ref()?, s.bridge.as_ref()?, s.last_render_pose?);
            let pipeline = bridge.renderer().pipeline();
            let (vw, vh) = bridge.viewport_size();
            let aspect = vw as f32 / vh.max(1) as f32;
            let (yaw, pitch) = review::unproject(
                |yaw, pitch| pipeline.project_to_view(ry, rp, aspect, yaw, pitch),
                x,
                y,
            )?;
            data.camera_point(yaw, pitch)
        })();
        let flag = edit_file::TrainingFlag {
            frame,
            secs,
            camera: ball.map(|(c, _, _)| {
                match c {
                    reco_core::detect::detector::CameraId::Left => "left",
                    reco_core::detect::detector::CameraId::Right => "right",
                }
                .to_string()
            }),
            x: ball.map(|b| b.1),
            y: ball.map(|b| b.2),
            kind: None,
            bbox: None,
        };
        log::info!(
            "Training frames: flagged {} (frame {frame}, {})",
            format_clock(secs),
            match (&flag.camera, flag.x, flag.y) {
                (Some(c), Some(x), Some(y)) => format!("ball in the {c} camera at {x:.3}, {y:.3}"),
                _ => "no ball position".into(),
            }
        );
        s.training_flags.push(flag);
        s.training_flags.sort_by_key(|f| f.frame);
    }
    s.edit.dirty_since.set(Some(Instant::now()));
    sync_review_overlay(s, app);
}

/// What the review knows about `flag`'s moment: the saved detection step
/// nearest it (within half the detection interval, at least a frame), the
/// ball the camera planner followed, and the field mask in effect.
#[cfg(feature = "autocam")]
fn flag_context(s: &AppState, flag: &edit_file::TrainingFlag) -> training_frames::FrameContext {
    use reco_autocam::review::BallFate;
    use reco_core::detect::detector::CameraId;
    let masks = if s.field_masks.is_empty() {
        s.calibration
            .as_ref()
            .and_then(|c| c.field_roi.clone())
            .map(|roi| {
                vec![reco_core::calibration::FieldRoiChange {
                    start_secs: 0.0,
                    roi,
                }]
            })
            .unwrap_or_default()
    } else {
        s.field_masks.clone()
    };
    let roi = reco_core::calibration::active_field_roi(&masks, flag.secs).map(|(_, r)| r);
    let mut ctx = training_frames::FrameContext::default();
    for (i, cam) in ctx.cameras.iter_mut().enumerate() {
        cam.field_roi = roi
            .map(|r| if i == 0 { &r.left } else { &r.right })
            .filter(|p| p.len() >= 3)
            .cloned();
    }
    let Some(data) = s.review.as_ref() else {
        return ctx;
    };
    let steps = &data.review.steps;
    let interval = steps
        .windows(2)
        .map(|w| w[1].frame.saturating_sub(w[0].frame))
        .filter(|&d| d > 0)
        .min()
        .unwrap_or(1);
    let reach = (interval / 2).max(1);
    let Some(step) = steps
        .iter()
        .filter(|st| st.frame.abs_diff(flag.frame) <= reach)
        .min_by_key(|st| st.frame.abs_diff(flag.frame))
    else {
        return ctx;
    };
    ctx.detections_frame = Some(step.frame);
    ctx.tracking = step.balls.iter().any(|b| b.fate == BallFate::Chosen);
    let index = |c: CameraId| usize::from(c == CameraId::Right);
    for b in &step.balls {
        let d = &b.detection;
        let cam = &mut ctx.cameras[index(d.camera)];
        if b.fate == BallFate::Chosen {
            cam.followed = Some(cam.detections.len());
        }
        cam.detections.push(training_frames::SeenDetection {
            class: "ball",
            conf: d.confidence,
            center: (d.center_x, d.center_y),
            size: (d.width, d.height),
            outside_field: Some(b.outside),
            fate: Some(match b.fate {
                BallFate::Chosen => "chosen",
                BallFate::OutsideStill { .. } => "outside_still",
                BallFate::OutsideUnlinked => "outside_unlinked",
                BallFate::HoopUnlinked => "hoop_unlinked",
                BallFate::MarkedNotBall { .. } => "marked_not_ball",
                BallFate::NotChosen { .. } => "not_chosen",
            }),
        });
    }
    for d in &step.players {
        ctx.cameras[index(d.camera)]
            .detections
            .push(training_frames::SeenDetection {
                class: "person",
                conf: d.confidence,
                center: (d.center_x, d.center_y),
                size: (d.width, d.height),
                outside_field: None,
                fate: None,
            });
    }
    ctx
}

/// Flag the picked ball's frame as a training image: a detection that
/// isn't the ball. Unflags it if it is already flagged that way.
#[cfg(feature = "autocam")]
fn flag_false_positive(s: &mut AppState, app: &RecoApp) {
    use reco_core::detect::detector::CameraId;
    let Some(pick) = s.review_selected else {
        return;
    };
    let Some(data) = s.review.as_ref() else {
        return;
    };
    // The picked detection's step, for its frame and box size.
    let Some((frame, d)) = data.review.steps.iter().find_map(|st| {
        ((st.secs - pick.secs).abs() < 1e-6).then_some(())?;
        st.balls
            .iter()
            .map(|b| &b.detection)
            .find(|d| {
                d.camera == pick.camera
                    && (d.center_x - pick.x).abs() < 1e-6
                    && (d.center_y - pick.y).abs() < 1e-6
            })
            .map(|d| (st.frame, *d))
    }) else {
        return;
    };
    let camera = match pick.camera {
        CameraId::Left => "left",
        CameraId::Right => "right",
    };
    let same = |f: &edit_file::TrainingFlag| {
        f.frame == frame
            && f.kind() == "false_positive"
            && f.camera.as_deref() == Some(camera)
            && f.x == Some(d.center_x)
            && f.y == Some(d.center_y)
    };
    if let Some(i) = s.training_flags.iter().position(same) {
        s.training_flags.remove(i);
        log::info!("Training frames: unflagged a false positive at frame {frame}");
    } else {
        let fps = s.playback.fps();
        let (hw, hh) = (d.width / 2.0, d.height / 2.0);
        s.training_flags.push(edit_file::TrainingFlag {
            frame,
            secs: if fps > 0.0 { frame as f64 / fps } else { 0.0 },
            camera: Some(camera.into()),
            x: Some(d.center_x),
            y: Some(d.center_y),
            kind: Some("false_positive".into()),
            bbox: Some([
                d.center_x - hw,
                d.center_y - hh,
                d.center_x + hw,
                d.center_y + hh,
            ]),
        });
        s.training_flags.sort_by_key(|f| f.frame);
        log::info!("Training frames: flagged a false positive at frame {frame} ({camera} camera)");
    }
    s.edit.dirty_since.set(Some(Instant::now()));
    sync_review_overlay(s, app);
    sync_picked_flag(s, app);
}

/// Whether the picked ball is flagged as a false positive.
#[cfg(feature = "autocam")]
fn sync_picked_flag(s: &AppState, app: &RecoApp) {
    let flagged = s.review_selected.is_some_and(|p| {
        s.training_flags.iter().any(|f| {
            f.kind() == "false_positive"
                && f.x == Some(p.x)
                && f.y == Some(p.y)
                && (f.secs - p.secs).abs() < 0.5
        })
    });
    app.set_review_selected_flagged(flagged);
}

/// Export the flagged training frames to a folder the user picks, on a
/// worker thread; a second call stops a running export.
#[cfg(feature = "autocam")]
fn export_training_frames(s: &mut AppState, app: &RecoApp) {
    if let Some(cancel) = s.training_export_cancel.take() {
        cancel.store(true, Ordering::Relaxed);
        app.set_review_flag_status("Stopping...".into());
        return;
    }
    if s.training_flags.is_empty() {
        app.set_status_text(
            "No frames flagged: press T over a frame where the ball was missed.".into(),
        );
        return;
    }
    let (Some(left), Some(right)) = (s.left_input.clone(), s.right_input.clone()) else {
        return;
    };
    let mut dialog = rfd::FileDialog::new().set_title("Export flagged frames to");
    if let Some(dir) = &s.user_settings.training_frames_folder {
        dialog = dialog.set_directory(dir);
    }
    let Some(folder) = dialog.pick_folder() else {
        return;
    };
    s.user_settings.training_frames_folder = Some(folder.clone());
    s.user_settings.save();
    let offset = s.calibration.as_ref().map(|c| c.sync_offset).unwrap_or(0);
    let (cache, models) = s.review_source.clone().unwrap_or_default();
    let req = training_frames::ExportRequest {
        left,
        right,
        sync: recording_sync::plan(offset, &s.recording_sync),
        flags: s
            .training_flags
            .iter()
            .map(|f| (f.clone(), flag_context(s, f)))
            .collect(),
        cache,
        models,
        folder: folder.clone(),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    s.training_export_cancel = Some(Arc::clone(&cancel));
    app.set_review_flag_exporting(true);
    app.set_review_flag_status("Exporting flagged frames...".into());
    log::info!(
        "Training frames: exporting {} flag(s) to {}",
        req.flags.len(),
        folder.display()
    );
    let weak = app.as_weak();
    std::thread::spawn(move || {
        let progress_weak = weak.clone();
        let result = training_frames::export(&req, &cancel, |done, total| {
            let weak = progress_weak.clone();
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(app) = weak.upgrade() {
                    app.set_review_flag_status(
                        format!("Exporting flagged frames: {done} of {total}...").into(),
                    );
                }
            });
        });
        let text = match result {
            Ok(r) => {
                let mut text = format!("{} image(s) saved to {}", r.written, req.folder.display());
                if r.skipped > 0 {
                    text += &format!(", {} already there", r.skipped);
                }
                if !r.failed.is_empty() {
                    text += &format!(", {} failed (see reco-gui.log)", r.failed.len());
                }
                if r.cancelled {
                    text += " (stopped)";
                }
                text + "."
            }
            Err(e) => format!("Flagged frames not exported: {e}"),
        };
        log::info!("Training frames: {text}");
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = weak.upgrade() {
                app.set_review_flag_exporting(false);
                app.set_review_flag_status(text.clone().into());
                app.set_status_text(text.into());
                app.invoke_review_flag_export_done();
            }
        });
    });
}

/// The marks changed: save them with the match and rebuild the review.
#[cfg(feature = "autocam")]
fn review_marks_changed(s: &mut AppState, app: &RecoApp) {
    s.edit.dirty_since.set(Some(Instant::now()));
    app.set_review_mark_count(s.not_ball.len() as i32);
    select_review_ball(s, app, None);
    start_review_build(s, app);
}

#[cfg(feature = "autocam")]
fn register_review_callbacks(app: &RecoApp, state: &Rc<RefCell<AppState>>) {
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_open(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        // The export settings live in the export panel: load the saved
        // ones if the Export window hasn't been opened yet.
        seed_export_panel(&mut s, &app);
        start_review_build(&mut s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_ready(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let result = s
            .review_pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        app.set_review_busy(false);
        let data = match result {
            Some(Ok(d)) => d,
            Some(Err(e)) => {
                app.set_review_status(format!("Can't review: {e}").into());
                return;
            }
            None => return,
        };
        let steps = data.review.steps.len();
        let status = match (data.review.span(), &data.review.plan_error) {
            (_, Some(e)) => format!("Detections loaded, but no camera plan: {e}"),
            (Some((a, b)), None) => format!(
                "{steps} saved detection steps, {} to {}. Hover a box for why it was or wasn't followed.",
                format_clock(a),
                format_clock(b)
            ),
            (None, None) => "The saved detections are empty.".into(),
        };
        app.set_review_status(status.into());
        app.set_review_mark_count(s.not_ball.len() as i32);
        log::info!(
            "Camera review: {} moments with the camera away from most players",
            data.moments.len()
        );
        // Rebuilt after a correction: keep the view as it is.
        if s.review.is_some() {
            s.review = Some(data);
            sync_review_moments(&s, &app);
            sync_review_overlay(&mut s, &app);
            return;
        }
        // The whole court needs a wide view: framing and the constrained
        // look pause while reviewing.
        if app.get_framing_mode() {
            app.set_framing_mode(false);
        }
        if s.review_restore.is_none() {
            s.review_restore = Some((s.pose.target_pose(), s.use_constrained_look));
        }
        s.use_constrained_look = false;
        s.review = Some(data);
        sync_review_moments(&s, &app);
        s.review_camera_view = false;
        app.set_review_camera_view(false);
        app.set_review_mode(true);
        review_wide_view(&mut s);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_close(move || {
        if let Some(app) = app_weak.upgrade() {
            close_review(&mut state_ref.borrow_mut(), &app);
            app.set_review_status("".into());
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_refresh(move || {
        if let Some(app) = app_weak.upgrade() {
            sync_review_overlay(&mut state_ref.borrow_mut(), &app);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_view_changed(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        s.review_camera_view = app.get_review_camera_view();
        if !s.review_camera_view {
            // Back to the pose control's zoom.
            if let (Some(fov), Some(bridge)) =
                (s.pose.current_pose().fov_degrees, s.bridge.as_mut())
            {
                bridge.renderer_mut().pipeline_mut().set_fov(fov);
            }
        }
        s.preview_dirty = true;
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_hover(move |x, y| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        s.review_hover = ((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)).then_some((x, y));
        let tip = review::hit(&s.review_boxes, x, y).unwrap_or("");
        if app.get_review_tip() != tip {
            app.set_review_tip(tip.into());
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_click(move |x, y| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let pick = review::pick(&s.review_boxes, x, y);
        select_review_ball(&mut s, &app, pick);
        sync_review_overlay(&mut s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_flag_frame(move |at_pointer| {
        if let Some(app) = app_weak.upgrade() {
            toggle_training_flag(&mut state_ref.borrow_mut(), &app, at_pointer);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_export_flags(move || {
        if let Some(app) = app_weak.upgrade() {
            export_training_frames(&mut state_ref.borrow_mut(), &app);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_flag_false_positive(move || {
        if let Some(app) = app_weak.upgrade() {
            flag_false_positive(&mut state_ref.borrow_mut(), &app);
        }
    });

    let state_ref = Rc::clone(state);
    app.on_review_flag_export_done(move || {
        state_ref.borrow_mut().training_export_cancel = None;
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_mark_not_ball(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(p) = s.review_selected.filter(|p| p.mark.is_none()) else {
            return;
        };
        let mark = reco_autocam::hindsight::NotBallMark {
            secs: p.secs,
            camera: p.camera,
            x: p.x,
            y: p.y,
        };
        s.not_ball.push(edit_file::NotBallEntry::of(&mark));
        log::info!(
            "Camera review: marked not the ball at {:.2}s ({} marks)",
            p.secs,
            s.not_ball.len()
        );
        review_marks_changed(&mut s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_unmark(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(i) = s.review_selected.and_then(|p| p.mark) else {
            return;
        };
        if i < s.not_ball.len() {
            s.not_ball.remove(i);
            log::info!(
                "Camera review: removed a not-the-ball mark ({} left)",
                s.not_ball.len()
            );
            review_marks_changed(&mut s, &app);
        }
    });

    let state_ref = Rc::clone(state);
    app.on_review_seek(move |f| {
        let mut s = state_ref.borrow_mut();
        let secs = playhead_secs(&s) + (f64::from(f) - 0.5) * 2.0 * review::TIMELINE_HALF_SECS;
        seek_to_secs(&mut s, secs);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_moment_jump(move |forward| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let secs = playhead_secs(&s);
        let Some(data) = s.review.as_ref() else {
            return;
        };
        let target = review::step_moment(&data.moments, secs, forward, |m| moment_checked(&s, m))
            .map(|i| data.moments[i].start_secs - review::MOMENT_LEAD_SECS);
        match target {
            Some(t) => seek_to_secs(&mut s, t),
            None => app.set_status_text(
                if forward {
                    "No more moments to check after this one."
                } else {
                    "No moments to check before this one."
                }
                .into(),
            ),
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_review_moment_looks_right(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let secs = playhead_secs(&s);
        let Some(m) = s
            .review
            .as_ref()
            .and_then(|d| review::moment_at(&d.moments, secs).map(|i| d.moments[i].clone()))
        else {
            return;
        };
        let before = s.checked_moments.len();
        s.checked_moments
            .retain(|c| !c.covers(m.start_secs, m.end_secs));
        if s.checked_moments.len() == before {
            s.checked_moments.push(edit_file::CheckedMoment {
                start: m.start_secs,
                end: m.end_secs,
            });
            log::info!("Camera review: moment at {:.1}s looks right", m.start_secs);
        } else {
            log::info!(
                "Camera review: moment at {:.1}s back to check",
                m.start_secs
            );
        }
        s.edit.dirty_since.set(Some(Instant::now()));
        sync_review_moments(&s, &app);
        sync_review_moment_text(&s, &app, secs);
    });
}

/// Check the export window's settings and copy them into an export job
/// (for Start Export, or for the queue when `for_queue`). On a problem
/// the export window says what's wrong and nothing is returned; unsaved
/// calibration changes ask first (`export-cal-changes`), and the answer
/// starts or queues again.
fn snapshot_export(
    s: &mut AppState,
    app: &RecoApp,
    for_queue: bool,
) -> Option<crate::export::ExportJob> {
    let output_str = app.get_export_output_path().to_string();
    if output_str.is_empty() {
        log::warn!("Export: no output path set, ignoring");
        return None;
    }
    log::info!("Export requested: output={output_str}");
    // Unsaved calibration changes: ask first (export-cal-choice).
    if !std::mem::take(&mut s.cal_export_ok) {
        let changes = s.calibration_changes();
        if !changes.is_empty() {
            log::info!(
                "Export: calibration has unsaved changes ({}); asking",
                changes.join(", ")
            );
            app.set_export_cal_changes(changes.join(", ").into());
            app.set_export_cal_for_queue(for_queue);
            return None;
        }
    }
    app.set_export_cal_changes("".into());
    let output_path = PathBuf::from(&output_str);
    if let Some(parent) = output_path.parent() {
        if !parent.exists() {
            log::warn!(
                "Export: output directory does not exist: {}",
                parent.display()
            );
            app.set_export_error_text(
                format!("Output directory does not exist: {}", parent.display()).into(),
            );
            return None;
        }
        if parent.metadata().is_ok_and(|m| m.permissions().readonly()) {
            log::warn!(
                "Export: output directory has read-only attribute: {} (may be normal on Windows)",
                parent.display()
            );
        }
    }
    let (Some(left_path), Some(right_path), Some(cal)) = (
        s.left_path.clone(),
        s.right_path.clone(),
        s.effective_calibration(),
    ) else {
        log::error!("Cannot start export without left/right/calibration");
        return None;
    };
    log_export_calibration(&cal, s.calibration_path.as_deref());
    let left = s
        .left_input
        .clone()
        .unwrap_or(reco_io::stitch_job::InputPath::Single(left_path));
    let right = s
        .right_input
        .clone()
        .unwrap_or(reco_io::stitch_job::InputPath::Single(right_path));

    // Snapshot all export settings. Slint properties must not be
    // read from the worker thread — only the UI thread owns them.
    let output = PathBuf::from(output_str);
    let width = app.get_export_width() as u32;
    let height = app.get_export_height() as u32;
    let codec_str = app.get_export_codec().to_string();
    let quality_str = app.get_export_quality().to_string();
    let blend = app.get_blend_width();
    let seam_match = s.seam_match_config();
    let image_adjust = s.image_adjust();
    let vertical_scale = s.vertical_scale();
    let scoreboard = s
        .game_log
        .clone()
        .filter(|_| s.user_settings.show_scoreboard)
        .map(|entry| (s.user_settings.scoreboard.sanitized(), entry));
    let (start_secs, end_secs) = export_range(app);
    log::info!(
        "Export range: start={start_secs:.1}s, end={end_secs:.1}s{}",
        if app.get_export_test_range() {
            " (test range)"
        } else {
            ""
        }
    );
    // With cuts, export the start/end window minus the cuts as
    // keep-segments instead of the plain window.
    let keep_segments = {
        let cuts = s.cuts.borrow();
        if cuts.is_empty() {
            None
        } else {
            Some(cuts.keep_ranges(start_secs, end_secs))
        }
    };
    if let Some(ref segments) = keep_segments {
        if segments.is_empty() {
            app.set_export_error_text("Nothing to export: the cuts cover the whole range.".into());
            return None;
        }
        log::info!(
            "Export keep segments ({} cut(s)): {}",
            s.cuts.borrow().len(),
            segments
                .iter()
                .map(|(a, b)| format!("{a:.2}-{b:.2}s"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let autocam = autocam_ui_config(
        app,
        &s.field_masks,
        &s.not_ball,
        s.camera_framing,
        &s.recording_sync,
    );
    let replay_enabled = app.get_export_replay_enabled();
    let events_enabled = app.get_export_events_enabled();
    let events_path = if events_enabled {
        Some(output_path.with_extension("events.jsonl"))
    } else {
        None
    };

    // Persist the user's codec / quality / blend choices as the
    // defaults for next session. Model path is saved in the
    // on_pick_export_model callback so it sticks even if the user
    // never actually hits Start. Save is best-effort.
    s.user_settings.default_codec = codec_str.clone();
    s.user_settings.default_quality = quality_str.clone();
    s.user_settings.default_blend_width = blend;
    s.user_settings.ai_ball_interval = autocam.detection_interval;
    s.user_settings.ai_player_every = app.get_export_player_every().max(1) as u32;
    // The slider holds the current mode's ball confidence; the other
    // mode's is kept aside.
    if autocam.tracking_mode == "ball" {
        s.user_settings.ai_ball_mode_confidence = autocam.ball_confidence;
        s.user_settings.ai_ball_confidence = app.get_export_ball_confidence_field();
    } else {
        s.user_settings.ai_ball_confidence = autocam.ball_confidence;
        s.user_settings.ai_ball_mode_confidence = app.get_export_ball_confidence_ball();
    }
    s.user_settings.ai_player_confidence = autocam.player_confidence;
    s.user_settings.planned = autocam.planned.clone();
    s.user_settings.last_export = Some(profiles::ExportProfile::capture(
        app,
        profiles::ViewFovs::of(&s.camera_framing),
    ));
    s.user_settings.save();

    Some(crate::export::ExportJob {
        left,
        right,
        cal,
        output,
        replay_enabled,
        events_path,
        width,
        height,
        codec_str,
        quality_str,
        blend,
        seam_match,
        image_adjust,
        vertical_scale,
        scoreboard,
        start_secs,
        end_secs,
        keep_segments,
        autocam,
        fast_decode: app.get_export_fast_decode(),
    })
}

/// Run an export job on a worker thread; the UI shows its progress and
/// the frame tick picks up the outcome (`export_rx`).
fn launch_export(s: &mut AppState, app: &RecoApp, job: crate::export::ExportJob) {
    // Reset cancel flag, start a fresh channel for completion.
    s.export_interrupted.store(false, Ordering::Relaxed);
    let interrupted = Arc::clone(&s.export_interrupted);
    let (tx, rx) = std::sync::mpsc::channel();
    s.export_rx = Some(rx);

    // Don't seed the timestamp - wait for the first real progress update.
    // Seeding with now() would trigger "Finalizing" if the first frame
    // takes > 1.5s (common on slow GPUs or large videos).
    *s.export_last_progress_at.lock().unwrap() = None;
    let last_progress_at = Arc::clone(&s.export_last_progress_at);

    // Pause preview playback to avoid GPU contention with the
    // export pipeline. Preview rendering is also gated by
    // is_exporting() in vsync_render_tick.
    s.playback.pause();
    app.set_playing(false);

    // Release the preview pipeline so its VRAM is free for the export;
    // rebuilt on completion. run_export uses its own source.
    log::info!("Releasing preview GPU pipeline to free VRAM for export");
    s.reset_pipeline();

    app.set_export_error_text("".into());
    app.set_export_in_progress(true);
    app.set_export_progress(0.0);
    app.set_export_frames_done(0);
    app.set_export_frames_total(0);
    app.set_export_status_text("Initializing…".into());
    app.set_export_dialog_open(false);

    let report: Arc<dyn crate::export::ExportReport> =
        Arc::new(crate::export::WindowReport::new(app.as_weak()));
    let handle = std::thread::spawn(move || {
        let result = run_export_job(job, report, &interrupted, last_progress_at);
        let _ = tx.send(result);
    });
    s.export_thread = Some(handle);
}

/// Run `job`: with fast decode in an export worker process, redone in
/// this process with standard decode if the worker crashes (the notice
/// says so); otherwise here. Runs on the export thread.
fn run_export_job(
    job: crate::export::ExportJob,
    report: Arc<dyn crate::export::ExportReport>,
    interrupted: &AtomicBool,
    last_progress_at: Arc<Mutex<Option<Instant>>>,
) -> (ExportOutcome, Option<String>) {
    use crate::export_worker::WorkerEnd;
    if !job.fast_decode {
        return (
            crate::export::run_export(job, report, interrupted, last_progress_at),
            None,
        );
    }
    let why = match crate::export_worker::run_in_worker(
        &job,
        Arc::clone(&report),
        interrupted,
        Arc::clone(&last_progress_at),
    ) {
        WorkerEnd::Finished(outcome) => return (outcome, None),
        WorkerEnd::Crashed(why) => why,
    };
    if interrupted.load(Ordering::Relaxed) {
        return (ExportOutcome::Cancelled, None);
    }
    log::warn!("Export: fast decode worker failed ({why}); exporting again with standard decode");
    report
        .status("Fast decode stopped unexpectedly: exporting again with standard decode...".into());
    let job = crate::export::ExportJob {
        fast_decode: false,
        ..job
    };
    let outcome = crate::export::run_export(job, report, interrupted, last_progress_at);
    (
        outcome,
        Some(format!(
            "The export was redone with standard decode ({why}). Details are in reco-export-worker.log."
        )),
    )
}

/// After the unsaved-calibration question: carry on with what was asked,
/// Start Export or Add to Queue.
fn start_or_queue_after_cal_choice(app: &RecoApp) {
    if app.get_export_cal_for_queue() {
        app.invoke_queue_export();
    } else {
        app.invoke_start_export();
    }
}

/// Show the queue in the UI: its rows, counts and running state.
fn sync_queue_ui(s: &AppState, app: &RecoApp) {
    let rows: Vec<QueueRow> = s
        .export_queue
        .jobs
        .iter()
        .map(|j| QueueRow {
            id: j.id as i32,
            game: j.game().into(),
            detail: j.detail().into(),
            status: j.status_text().into(),
            state: j.status.key().into(),
            note: j.note.clone().unwrap_or_default().into(),
        })
        .collect();
    app.set_queue_rows(Rc::new(slint::VecModel::from(rows)).into());
    app.set_queue_count(s.export_queue.jobs.len() as i32);
    app.set_queue_waiting(s.export_queue.waiting() as i32);
    app.set_queue_running(s.queue_running);
    app.set_queue_stopping(s.queue_stop);
}

/// Start the next waiting export of a running queue, or finish the queue
/// when none is left (or it was stopped).
fn run_next_queued(s: &mut AppState, app: &RecoApp) {
    let next = if s.queue_stop {
        None
    } else {
        s.export_queue
            .next_waiting()
            .map(|j| (j.id, j.job.clone(), j.game()))
    };
    let Some((id, job, game)) = next else {
        let stopped = std::mem::take(&mut s.queue_stop);
        s.queue_running = false;
        s.queue_current = None;
        app.set_queue_label("".into());
        let summary = s.export_queue.summary();
        let title = if stopped {
            "Export queue stopped"
        } else {
            "Export queue finished"
        };
        log::info!("{title}: {summary}");
        app.set_status_text(format!("{title}: {summary}").into());
        s.toasts
            .push_with_ttl(Severity::Info, title, summary, Duration::from_secs(30));
        crate::toast::sync_to_ui(&s.toasts, app);
        sync_queue_ui(s, app);
        return;
    };
    let (pos, count) = s.export_queue.position(id);
    log::info!("Export queue: starting {game} ({pos} of {count})");
    if let Some(j) = s.export_queue.get_mut(id) {
        j.status = crate::export_queue::JobStatus::Running;
    }
    s.export_queue.save();
    s.queue_current = Some(id);
    app.set_queue_label(format!("{game} ({pos} of {count}) - ").into());
    sync_queue_ui(s, app);
    launch_export(s, app, job);
}

/// The export queue's callbacks: add, remove, clear, start and stop.
fn register_queue_callbacks(app: &RecoApp, state: &Rc<RefCell<AppState>>) {
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_queue_export(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(job) = snapshot_export(&mut s, &app, true) else {
            return;
        };
        // What the export will do with saved detections, as the Export
        // window says it: kept with the job when it sets some aside.
        refresh_detections_status(&app, &s);
        let note = app
            .get_export_detections_warn()
            .then(|| app.get_export_detections_status().to_string());
        let game = crate::export_queue::QueuedExport {
            id: 0,
            job: job.clone(),
            status: crate::export_queue::JobStatus::Waiting,
            note: None,
        }
        .game();
        match s.export_queue.push(job, note) {
            Ok(_) => {
                s.export_queue.save();
                log::info!("Export queued: {game}");
                app.set_export_error_text("".into());
                app.set_export_dialog_open(false);
                let waiting = s.export_queue.waiting();
                app.set_status_text(
                    format!(
                        "Queued {game} ({waiting} waiting). Open the next game, or start the queue."
                    )
                    .into(),
                );
                sync_queue_ui(&s, &app);
            }
            Err(e) => app.set_export_error_text(e.into()),
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_queue_remove(move |id| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        if s.export_queue.remove(id as u64) {
            s.export_queue.save();
        }
        sync_queue_ui(&s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_queue_clear_finished(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        s.export_queue.clear_finished();
        s.export_queue.save();
        sync_queue_ui(&s, &app);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_queue_start(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        if s.export_thread.is_some() || s.queue_running {
            log::warn!("Export queue: an export is already running");
            return;
        }
        if s.export_queue.waiting() == 0 {
            return;
        }
        s.queue_running = true;
        s.queue_stop = false;
        app.set_queue_dialog_open(false);
        run_next_queued(&mut s, &app);
    });

    // Stop: cancel the running export and run no more. Skip: cancel the
    // running export and go on with the next.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(state);
    app.on_queue_cancel(move |stop| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        if !s.queue_running {
            return;
        }
        log::info!(
            "Export queue: {}",
            if stop { "stop" } else { "skip this export" }
        );
        if stop {
            s.queue_stop = true;
        }
        s.export_interrupted.store(true, Ordering::Relaxed);
        sync_queue_ui(&s, &app);
    });

    let s = state.borrow();
    sync_queue_ui(&s, app);
}
