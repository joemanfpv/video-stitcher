//! Export runner.
//!
//! Runs [`StitchJob`](reco_io::StitchJob)s on a background thread of the
//! GUI, or in an export worker process (see `export_worker`). Either way
//! progress goes out through an [`ExportReport`]: the window's
//! ([`WindowReport`], via `invoke_from_event_loop`) or the worker's
//! output.
//!
//! Three camera modes (see [`PlannedUi::camera_mode`]):
//!
//! - **two_pass** (planned camera, best): pass 1 runs the AI and saves its
//!   detections (and the tripod sway) next to the left video; pass 2 plans
//!   the whole camera path from them and renders. Pass 1 is skipped when
//!   the saved detections (and sway) already cover the export.
//! - **light** (planned camera, one pass): plans during the export over
//!   the lookahead buffer.
//! - **standard**: the live field panner.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use reco_core::calibration::MatchCalibration;
use serde::{Deserialize, Serialize};

use crate::RecoApp;
use crate::edit_file::CameraFraming;

/// Result published by the export thread.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExportOutcome {
    /// Finished successfully - carries (frames, output path).
    Ok(u64, PathBuf),
    /// Export was cancelled by the user.
    Cancelled,
    /// Export failed.
    Failed(ExportFailure),
}

/// Why an export failed, as the user is told: a toast title and body, and
/// the full error for the log and the queue.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportFailure {
    /// Toast title, e.g. "GPU error".
    pub title: String,
    /// Toast body: what went wrong, and what to try.
    pub body: String,
    /// The error in full.
    pub detail: String,
}

impl From<reco_io::stitch_job::StitchError> for ExportFailure {
    fn from(err: reco_io::stitch_job::StitchError) -> Self {
        use reco_io::stitch_job::StitchError;
        let (title, body) = match &err {
            StitchError::EmptyOutput { .. } => (
                "Export produced no video",
                "The selected codec may not be supported on this hardware. Try H.264 or HEVC."
                    .to_string(),
            ),
            StitchError::Gpu(e) => ("GPU error", e.to_string()),
            StitchError::Calibration(e) => ("Calibration error", e.clone()),
            StitchError::Session(reco_core::session::types::SessionError::Config(detail)) => {
                ("Export failed", detail.clone())
            }
            other => ("Export failed", other.to_string()),
        };
        Self {
            title: title.into(),
            body,
            detail: err.to_string(),
        }
    }
}

/// Where an export reports how it is going: the window
/// ([`WindowReport`]) or an export worker's output.
pub trait ExportReport: Send + Sync {
    /// A status line, e.g. "Opening encoder and decoders...".
    fn status(&self, text: String);
    /// How many frames the export will render.
    fn total(&self, frames: u64);
    /// Frames rendered so far, the average rate, and the two-pass stage
    /// prefix ("" for a single pass).
    fn progress(&self, frames: u64, fps: f64, stage: &str);
    /// The pipeline's latest timings.
    fn telemetry(&self, view: TelemetryView);
}

/// The telemetry the export panel shows.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetryView {
    /// Average frames per second.
    pub fps_avg: f32,
    /// Recent frames per second.
    pub fps_recent: f32,
    /// Decode, stitch, readback, submit and total time per frame, ms.
    pub decode_ms: f32,
    /// See `decode_ms`.
    pub stitch_ms: f32,
    /// See `decode_ms`.
    pub readback_ms: f32,
    /// See `decode_ms`.
    pub submit_ms: f32,
    /// See `decode_ms`.
    pub total_ms: f32,
    /// 99th percentile frame time, ms.
    pub p99_ms: f32,
    /// AI detection time per frame, ms.
    pub detection_ms: f32,
    /// Tracks being followed.
    pub active_tracks: i32,
    /// Share of frames with the ball found, percent.
    pub ball_pct: f32,
    /// Detections per frame.
    pub det_per_frame: f32,
    /// The rendering GPU.
    pub gpu_name: String,
    /// The slowest stage, if known.
    pub bottleneck: String,
}

impl From<&reco_core::telemetry::TelemetrySnapshot> for TelemetryView {
    fn from(snap: &reco_core::telemetry::TelemetrySnapshot) -> Self {
        Self {
            fps_avg: snap.fps_average,
            fps_recent: snap.fps_recent,
            decode_ms: snap.avg_decode_ms,
            stitch_ms: snap.avg_stitch_ms,
            readback_ms: snap.avg_readback_ms,
            submit_ms: snap.avg_submit_ms,
            total_ms: snap.avg_total_ms,
            p99_ms: snap.p99_total_ms,
            detection_ms: snap.avg_detection_ms,
            active_tracks: snap.active_tracks as i32,
            ball_pct: snap.ball_presence_pct,
            det_per_frame: snap.detections_per_frame,
            gpu_name: snap.gpu_name.clone(),
            bottleneck: snap.bottleneck.map(|s| s.to_string()).unwrap_or_default(),
        }
    }
}

/// Reports an export to the window.
pub struct WindowReport {
    window: Mutex<slint::Weak<RecoApp>>,
}

impl WindowReport {
    /// Report to `window`.
    pub fn new(window: slint::Weak<RecoApp>) -> Self {
        Self {
            window: Mutex::new(window),
        }
    }

    /// Run `f` on the window, on the UI thread.
    fn with_app(&self, f: impl FnOnce(&RecoApp) + Send + 'static) {
        let weak = self.window.lock().unwrap().clone();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = weak.upgrade() {
                f(&app);
            }
        });
    }
}

impl ExportReport for WindowReport {
    fn status(&self, text: String) {
        self.with_app(move |app| app.set_export_status_text(text.into()));
    }

    fn total(&self, frames: u64) {
        self.with_app(move |app| {
            app.set_export_frames_total(frames as i32);
            app.set_export_frames_done(0);
            app.set_export_progress(0.0);
        });
    }

    fn progress(&self, frames: u64, fps: f64, stage: &str) {
        let stage = stage.to_string();
        self.with_app(move |app| {
            app.set_export_frames_done(frames as i32);
            let total = app.get_export_frames_total();
            if total > 0 {
                app.set_export_progress(frames as f32 / total as f32);
            }
            let eta = if total > 0 && fps > 0.0 {
                let remaining = (total as f64 - frames as f64) / fps;
                let mins = remaining as u64 / 60;
                let secs = remaining as u64 % 60;
                format!(" - ~{mins}:{secs:02} remaining")
            } else {
                String::new()
            };
            app.set_export_status_text(format!("{stage}Frame {frames} ({fps:.0} fps){eta}").into());
        });
    }

    fn telemetry(&self, view: TelemetryView) {
        self.with_app(move |app| {
            app.set_telem_fps_avg(view.fps_avg);
            app.set_telem_fps_recent(view.fps_recent);
            app.set_telem_decode_ms(view.decode_ms);
            app.set_telem_stitch_ms(view.stitch_ms);
            app.set_telem_readback_ms(view.readback_ms);
            app.set_telem_submit_ms(view.submit_ms);
            app.set_telem_total_ms(view.total_ms);
            app.set_telem_p99_ms(view.p99_ms);
            app.set_telem_detection_ms(view.detection_ms);
            app.set_telem_active_tracks(view.active_tracks);
            app.set_telem_ball_pct(view.ball_pct);
            app.set_telem_det_per_frame(view.det_per_frame);
            app.set_telem_gpu_name(view.gpu_name.into());
            app.set_telem_bottleneck(view.bottleneck.into());
        });
    }
}

/// Planned-camera and stabilization settings from the export panel,
/// remembered with the GUI settings. (One serializable struct, so export
/// profiles can store it with the rest later.)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlannedUi {
    /// `"two_pass"` (planned, best), `"light"` (planned, one pass) or
    /// `"standard"` (live panner).
    pub camera_mode: String,
    /// `"calm"`, `"balanced"`, `"close"` or `"custom"` (sliders moved).
    pub style: String,
    /// Steady (1) vs following (0): how strongly the camera prefers to
    /// hold still.
    pub steady: f32,
    /// Crisp (1) vs gentle (0) moves.
    pub crisp: f32,
    /// Lookahead for the light mode, seconds.
    pub light_lookahead_secs: f32,
    /// Cancel tripod sway (needs CPU decoding).
    pub stabilize: bool,
    /// Bring the goal into view on fast attacks.
    pub goal_ahead: bool,
    /// How far inside the frame edge the ball should stay, degrees.
    pub ball_margin_deg: f32,
    /// Rest on the half-court view of the half where play is and only
    /// follow the ball across (basketball). Needs a field mask.
    pub half_court: bool,
    /// The field mask's goal marks are basketball hoops: follow the ball
    /// around them too, above the outline (two-pass camera).
    pub hoop_areas: bool,
}

impl Default for PlannedUi {
    fn default() -> Self {
        Self {
            camera_mode: "two_pass".into(),
            style: "balanced".into(),
            steady: 0.5,
            crisp: 0.5,
            light_lookahead_secs: 10.0,
            stabilize: true,
            goal_ahead: true,
            ball_margin_deg: 6.0,
            half_court: false,
            hoop_areas: false,
        }
    }
}

/// Planner weight of the half-court view rule when it is on: well above
/// the players (1) and the goal-ahead rule (5), well below the ball (100),
/// so the ball still leads in transition.
#[cfg(feature = "autocam")]
const HALF_COURT_WEIGHT: f64 = 20.0;

/// Default framing when a match has none: vertical FOVs, degrees.
pub const DEFAULT_TIGHTEST_FOV: f64 = 22.0;
/// See [`DEFAULT_TIGHTEST_FOV`].
pub const DEFAULT_PREFERRED_FOV: f64 = 36.0;
/// See [`DEFAULT_TIGHTEST_FOV`].
pub const DEFAULT_WIDEST_FOV: f64 = 58.0;

impl PlannedUi {
    /// The (steady, crisp) values of a style preset.
    pub fn style_values(style: &str) -> Option<(f32, f32)> {
        match style {
            "calm" => Some((0.75, 0.4)),
            "balanced" => Some((0.5, 0.5)),
            "close" => Some((0.35, 0.6)),
            _ => None,
        }
    }

    /// Whether the planned camera is chosen.
    pub fn planned(&self) -> bool {
        self.camera_mode == "two_pass" || self.camera_mode == "light"
    }

    /// Planner settings for these choices and a match's framing.
    #[cfg(feature = "autocam")]
    pub fn planner_config(
        &self,
        framing: &CameraFraming,
        max_pan_speed_deg: f32,
    ) -> reco_autocam::planner::PlannerConfig {
        let tight = framing.tightest_fov_deg.unwrap_or(DEFAULT_TIGHTEST_FOV);
        let wide = framing
            .widest_fov_deg
            .unwrap_or(DEFAULT_WIDEST_FOV)
            .max(tight);
        let preferred = framing
            .preferred_fov_deg
            .unwrap_or(DEFAULT_PREFERRED_FOV)
            .clamp(tight, wide);
        // Steady 0.5 = the tested defaults (moving cost 40 pan, 10 zoom);
        // each end is 4x stronger / weaker. Crisp 0.5 = the default
        // easing; gentle eases ~3x longer, crisp ~3x shorter.
        let steady = f64::from(self.steady.clamp(0.0, 1.0));
        let crisp = f64::from(self.crisp.clamp(0.0, 1.0));
        let still = 40.0 * 4f64.powf(2.0 * steady - 1.0);
        let ease = 3f64.powf(1.0 - 2.0 * crisp);
        let mut cfg = reco_autocam::planner::PlannerConfig {
            fov_tight_deg: tight,
            fov_wide_deg: wide,
            preferred_fov_deg: Some(preferred),
            pitch_deg: framing.pitch_deg,
            fit_coverage: framing.fits_coverage(),
            max_pan_speed_deg_s: f64::from(max_pan_speed_deg.max(1.0)),
            ball_margin_deg: f64::from(self.ball_margin_deg.max(0.0)),
            still_weight: still,
            zoom_still_weight: still / 4.0,
            ..Default::default()
        };
        cfg.smooth_weights = [10.0, 20.0 * ease, 100.0 * ease * ease.sqrt()];
        cfg.zoom_smooth_weights = cfg.smooth_weights;
        if !self.goal_ahead {
            cfg.goal_weight = 0.0;
        }
        if self.half_court {
            cfg.half_court_weight = HALF_COURT_WEIGHT;
        }
        cfg
    }
}

/// Autocam + panner settings captured from the GUI export panel.
///
/// Slint properties can only be read on the UI thread, so the caller
/// snapshots them into this struct before spawning the worker thread.
/// String fields (`tracking_mode`, `framing`, `cluster_mode`) carry the
/// Slint combo values and are mapped to the reco-autocam enums inside
/// [`run_export`].
///
/// In an AI-less build (`--no-default-features`, no detection backend) the
/// fields are only snapshotted and never read, so dead-code is allowed for
/// that configuration alone.
#[cfg_attr(not(feature = "autocam"), allow(dead_code))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutocamUiConfig {
    /// Master toggle for the AI tracking pipeline.
    pub enabled: bool,
    /// Path to the YOLO model (ONNX/engine/NCNN dir). Empty = no-op.
    pub model_path: String,
    /// `"field"`, `"ball"`, or `"sweep"`.
    pub tracking_mode: String,
    /// Run the (ball) detector every N frames.
    pub detection_interval: u32,
    /// Optional dedicated player model (field mode). Empty = none.
    pub player_model_path: String,
    /// Optional small ball model for crop tracking (see
    /// [`reco_autocam::AutocamConfig::ball_crop_model_path`]). Empty = off.
    pub ball_crop_model_path: String,
    /// Run the player model every N frames (a multiple of
    /// `detection_interval`).
    pub player_interval: u32,
    /// Minimum ball detection confidence.
    pub ball_confidence: f32,
    /// Minimum player detection confidence.
    pub player_confidence: f32,
    /// Field masks for this match (empty: the calibration's mask).
    pub field_masks: Vec<reco_core::calibration::FieldRoiChange>,
    /// Ball detections marked "not the ball" in this match.
    pub not_ball: Vec<crate::edit_file::NotBallEntry>,
    /// Lookahead buffer depth in seconds (0 = off), standard camera.
    pub lookahead_secs: f64,
    /// Preset name used as the config base; visible knobs overlay it.
    pub preset: String,
    /// `"action"` or `"frame_all"`.
    pub framing: String,
    /// Horizontal-only pan (hold pitch level).
    pub lock_pitch: bool,
    /// `"density"`, `"trimmed_mean"` or `"most_in_frame"`.
    pub cluster_mode: String,
    /// Density-peak neighborhood / trim window, radians.
    pub cluster_bandwidth_rad: f32,
    /// Soft dead-zone radius, radians.
    pub dead_zone_rad: f32,
    /// Ball-vs-cluster blend weight (0..1); forced to 1.0 in ball mode.
    pub ball_weight: f32,
    /// How far (radians) the ball may be from the player cluster and
    /// still pull the camera.
    pub ball_reach_rad: f32,
    /// Fastest the camera may pan, radians per second.
    pub max_pan_speed_rad_per_sec: f32,
    /// Tight / wide / default field-of-view, degrees.
    pub fov_tight: f32,
    pub fov_wide: f32,
    pub fov_default: f32,
    /// Save the AI's detections next to the left video and reuse them in
    /// later exports when they fit (see [`crate::detections`]).
    pub save_detections: bool,
    /// Run the AI even when saved detections fit.
    pub rerun_ai: bool,
    /// Planned camera mode, style and stabilization.
    pub planned: PlannedUi,
    /// The match's framing for the planned camera.
    pub camera_framing: CameraFraming,
    /// Camera sync per recording, `(left input frame, offset)` (see
    /// [`reco_core::sync`]); empty: the calibration's offset throughout.
    /// Applies to the whole export, not only the AI: the frames paired,
    /// the saved detections and the saved sway all depend on it.
    pub sync_changes: Vec<(u64, i64)>,
}

impl AutocamUiConfig {
    /// AI off, everything else at plain values (tests).
    #[cfg(test)]
    pub fn test_default() -> Self {
        Self {
            enabled: false,
            model_path: String::new(),
            tracking_mode: "field".into(),
            detection_interval: 1,
            player_model_path: String::new(),
            ball_crop_model_path: String::new(),
            player_interval: 1,
            ball_confidence: 0.3,
            player_confidence: 0.3,
            field_masks: Vec::new(),
            not_ball: Vec::new(),
            lookahead_secs: 0.0,
            preset: String::new(),
            framing: "action".into(),
            lock_pitch: false,
            cluster_mode: "density".into(),
            cluster_bandwidth_rad: 0.1,
            dead_zone_rad: 0.0,
            ball_weight: 0.5,
            ball_reach_rad: 0.3,
            max_pan_speed_rad_per_sec: 0.5,
            fov_tight: 40.0,
            fov_wide: 80.0,
            fov_default: 60.0,
            save_detections: false,
            rerun_ai: false,
            planned: PlannedUi::default(),
            camera_framing: CameraFraming::default(),
            sync_changes: Vec::new(),
        }
    }

    /// The planned camera mode in effect: only with field tracking and a
    /// model; `None` for the standard camera.
    #[cfg(feature = "autocam")]
    pub fn plan_mode(&self) -> Option<reco_autocam::planner::PlanMode> {
        if !self.enabled || self.tracking_mode != "field" || self.model_path.is_empty() {
            return None;
        }
        match self.planned.camera_mode.as_str() {
            "two_pass" => Some(reco_autocam::planner::PlanMode::Full),
            "light" => Some(reco_autocam::planner::PlanMode::Light),
            _ => None,
        }
    }

    /// Whether detections are saved/reused: always for the two-pass
    /// camera, otherwise as chosen.
    pub fn uses_saved_detections(&self) -> bool {
        self.save_detections || (self.planned.camera_mode == "two_pass" && self.planned())
    }

    fn planned(&self) -> bool {
        self.enabled && self.tracking_mode == "field" && self.planned.planned()
    }
}

/// The reco-autocam config for these export settings (panner tuning
/// included). `field_roi` is the calibration's mask, used when the match
/// has no masks of its own.
#[cfg(feature = "autocam")]
pub fn autocam_config(
    ac: &AutocamUiConfig,
    is_10bit: bool,
    field_roi: Option<&reco_core::calibration::FieldRoi>,
) -> reco_autocam::AutocamConfig {
    let mode = match ac.tracking_mode.as_str() {
        "ball" => reco_autocam::TrackingMode::Ball,
        "sweep" => reco_autocam::TrackingMode::Sweep,
        _ => reco_autocam::TrackingMode::Field,
    };
    // Map the GUI knobs onto FieldPannerConfig, leaving every other
    // field at its validated default. Ball mode's ball_weight=1.0 is
    // owned by setup_autocam, so we pass the slider value as-is.
    let framing = match ac.framing.as_str() {
        "frame_all" => reco_autocam::panners::FramingMode::FrameAll,
        _ => reco_autocam::panners::FramingMode::Action,
    };
    let cluster_mode = match ac.cluster_mode.as_str() {
        "trimmed_mean" => reco_autocam::panners::ClusterMode::TrimmedMean,
        "most_in_frame" => reco_autocam::panners::ClusterMode::MostInFrame,
        _ => reco_autocam::panners::ClusterMode::Density,
    };
    let panner_cfg = reco_autocam::panners::FieldPannerConfig {
        framing,
        cluster_mode,
        cluster_bandwidth_rad: ac.cluster_bandwidth_rad,
        dead_zone_rad: ac.dead_zone_rad,
        ball_weight: ac.ball_weight,
        ball_max_dist_from_cluster: ac.ball_reach_rad,
        max_velocity_rad_per_sec: ac.max_pan_speed_rad_per_sec,
        lock_pitch: ac.lock_pitch,
        fov_tight: ac.fov_tight,
        fov_wide: ac.fov_wide,
        fov_default: ac.fov_default,
        // Preset is the base; the visible knobs above overlay it
        // (they mirror the preset until the user tweaks them).
        ..reco_autocam::panners::FieldPannerConfig::from_preset_name(&ac.preset).unwrap_or_default()
    };

    let mut config = reco_autocam::AutocamConfig::new(&ac.model_path)
        .with_tracking_mode(mode)
        .with_detection_interval(ac.detection_interval as u64)
        .with_player_interval(ac.player_interval as u64)
        .with_confidence(ac.ball_confidence, ac.player_confidence)
        .with_10bit(is_10bit)
        .with_hoop_areas(ac.planned.hoop_areas);
    if !ac.player_model_path.is_empty() {
        config = config.with_player_model(&ac.player_model_path);
    }
    if !ac.ball_crop_model_path.is_empty() {
        config = config.with_ball_crop_model(&ac.ball_crop_model_path);
    }
    config.field_panner_config = Some(panner_cfg);
    if let Some(plan_mode) = ac.plan_mode() {
        config = config.with_planned_camera(
            ac.planned.planner_config(
                &ac.camera_framing,
                ac.max_pan_speed_rad_per_sec.to_degrees(),
            ),
            plan_mode,
        );
    }
    if let Some(roi) = field_roi {
        config = config.with_field_roi(roi.clone());
    }
    // The match's own masks (changing during the video) take
    // precedence over the calibration's single mask.
    config.sync_changes = ac.sync_changes.clone();
    config.not_ball = ac
        .not_ball
        .iter()
        .filter_map(crate::edit_file::NotBallEntry::mark)
        .collect();
    config.with_field_roi_changes(ac.field_masks.clone())
}

/// The sway file for a left input: `<first left file stem>_sway.jsonl`
/// beside the detections and the edit file.
pub fn sway_path_for(left: &reco_io::stitch_job::InputPath) -> PathBuf {
    let first = left.first_path();
    let stem = first
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "reco".into());
    first.with_file_name(format!("{stem}_sway.jsonl"))
}

/// Telemetry sink that forwards snapshots to the Slint UI thread.
/// Passes the pipeline's telemetry to the export's report.
struct ExportTelemetrySink {
    report: Arc<dyn ExportReport>,
}

impl reco_core::telemetry::TelemetrySink for ExportTelemetrySink {
    fn on_snapshot(&mut self, snap: &reco_core::telemetry::TelemetrySnapshot) {
        self.report.telemetry(TelemetryView::from(snap));
    }
}

/// What one export pass does.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Pass {
    /// The only pass (standard or light camera).
    Single,
    /// Two-pass pass 1: gather what pass 2 needs - run the AI and save its
    /// detections (`ai`), and/or measure and save the tripod sway; the
    /// video it writes is thrown away.
    Analyze {
        /// Run the AI (the saved detections don't cover the export).
        ai: bool,
    },
    /// Two-pass pass 2: plan from the saved detections and render.
    Render,
}

/// Everything a pass needs (shared by both passes of a two-pass export).
struct ExportParams<'a> {
    left: reco_io::stitch_job::InputPath,
    right: reco_io::stitch_job::InputPath,
    cal: MatchCalibration,
    output: PathBuf,
    stream_url: Option<String>,
    replay_enabled: bool,
    events_path: Option<PathBuf>,
    width: u32,
    height: u32,
    codec_str: String,
    quality_str: String,
    blend: f32,
    seam_match: Option<reco_core::render::seam_match::SeamMatchConfig>,
    image_adjust: reco_core::render::image_adjust::ImageAdjust,
    vertical_scale: f32,
    scoreboard: Option<(
        crate::scoreboard::ScoreboardStyle,
        crate::game_log::GameLogEntry,
    )>,
    start_secs: f32,
    end_secs: f32,
    keep_segments: Option<Vec<(f32, f32)>>,
    autocam: AutocamUiConfig,
    fast_decode: bool,
    report: Arc<dyn ExportReport>,
    interrupted: &'a AtomicBool,
    last_progress_at: Arc<Mutex<Option<Instant>>>,
}

/// One export's settings, copied from the window when it is started or
/// queued: everything [`run_export`] needs, so a queued export runs as it
/// was set up even after the window moves on to another match.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportJob {
    /// Left camera input.
    pub left: reco_io::stitch_job::InputPath,
    /// Right camera input.
    pub right: reco_io::stitch_job::InputPath,
    /// The calibration as shown in the preview.
    pub cal: MatchCalibration,
    /// Output video file.
    pub output: PathBuf,
    /// Write instant-replay clips.
    pub replay_enabled: bool,
    /// Event log file, when enabled.
    pub events_path: Option<PathBuf>,
    /// Output width, pixels.
    pub width: u32,
    /// Output height, pixels.
    pub height: u32,
    /// Codec name as the export panel shows it.
    pub codec_str: String,
    /// Quality name as the export panel shows it.
    pub quality_str: String,
    /// Seam blend width.
    pub blend: f32,
    /// Seam color matching, when on.
    pub seam_match: Option<reco_core::render::seam_match::SeamMatchConfig>,
    /// Brightness, contrast and saturation.
    pub image_adjust: reco_core::render::image_adjust::ImageAdjust,
    /// Picture height correction.
    pub vertical_scale: f32,
    /// Scoreboard overlay style and game log, when shown.
    pub scoreboard: Option<(
        crate::scoreboard::ScoreboardStyle,
        crate::game_log::GameLogEntry,
    )>,
    /// Export window start, source seconds.
    pub start_secs: f32,
    /// Export window end, source seconds.
    pub end_secs: f32,
    /// The window minus the cuts, when there are cuts.
    pub keep_segments: Option<Vec<(f32, f32)>>,
    /// AI camera settings.
    pub autocam: AutocamUiConfig,
    /// Decode with Intel Quick Sync, in an export worker process (see
    /// `export_worker`). Off for jobs saved before it existed.
    #[serde(default)]
    pub fast_decode: bool,
}

/// Run an export (one or two passes, see the module docs), reporting to
/// `report`.
pub fn run_export(
    job: ExportJob,
    report: Arc<dyn ExportReport>,
    interrupted: &AtomicBool,
    last_progress_at: Arc<Mutex<Option<Instant>>>,
) -> ExportOutcome {
    let ExportJob {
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
        fast_decode,
    } = job;
    let params = ExportParams {
        left,
        right,
        cal,
        output,
        stream_url: None, // stream URL (Phase 6 GUI wiring)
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
        fast_decode,
        report,
        interrupted,
        last_progress_at,
    };

    #[cfg(feature = "autocam")]
    if params.autocam.plan_mode() == Some(reco_autocam::planner::PlanMode::Full) {
        let (need_ai, need_sway) = analysis_needed(&params);
        if need_ai || need_sway {
            match run_pass(&params, Pass::Analyze { ai: need_ai }) {
                ExportOutcome::Ok(..) => {}
                other => return other,
            }
        } else {
            log::info!("Export: saved detections (and sway) cover this export; pass 1 skipped");
        }
        return run_pass(&params, Pass::Render);
    }
    run_pass(&params, Pass::Single)
}

/// A failed export with `detail` as its message.
fn failed(detail: String) -> ExportOutcome {
    ExportOutcome::Failed(reco_io::stitch_job::StitchError::Other(detail).into())
}

/// The export's ranges in source seconds (the window minus the cuts).
fn ranges(p: &ExportParams<'_>) -> Vec<(f32, f32)> {
    p.keep_segments
        .clone()
        .unwrap_or_else(|| vec![(p.start_secs, p.end_secs)])
}

/// Source frame rate of the left input (30 when unknown).
fn source_fps(left: &reco_io::stitch_job::InputPath) -> f64 {
    reco_io::adapters::FfmpegFileSource::frame_rate(left.first_path())
        .map(|(n, d)| if d != 0 { n as f64 / d as f64 } else { 30.0 })
        .unwrap_or(30.0)
}

/// What the stabilizer measures with: search slots from the match's
/// first field mask (else the calibration's), and the settings a sway
/// file must match (including the camera sync).
pub fn stabilizer_setup(
    left: &reco_io::stitch_job::InputPath,
    right: &reco_io::stitch_job::InputPath,
    cal: &MatchCalibration,
    ac: &AutocamUiConfig,
    fps: f64,
) -> (
    reco_core::stabilize::StabilizerConfig,
    reco_core::stabilize::SwaySettings,
) {
    let roi = ac
        .field_masks
        .first()
        .map(|c| c.roi.clone())
        .or_else(|| cal.field_roi.clone());
    let config = reco_core::stabilize::StabilizerConfig::from_field_roi(roi.as_ref());
    let videos = vec![
        left.first_path().to_path_buf(),
        right.first_path().to_path_buf(),
    ];
    let settings = reco_core::stabilize::SwaySettings::new(&videos, cal, &config, fps)
        .with_sync(&ac.sync_changes);
    (config, settings)
}

/// Frames of slack at each end of a range: an export starting at a time
/// can land a frame either side of it, like the detections (see
/// [`crate::detections`]).
const SWAY_EDGE_FRAMES: u64 = 2;

/// The saved sway beside `left`, when it matches these settings and
/// covers every range (source seconds) of an export.
pub fn sway_file_covering(
    left: &reco_io::stitch_job::InputPath,
    right: &reco_io::stitch_job::InputPath,
    cal: &MatchCalibration,
    ac: &AutocamUiConfig,
    ranges: &[(f32, f32)],
    fps: f64,
) -> Option<reco_core::stabilize::SwayFile> {
    let (_, settings) = stabilizer_setup(left, right, cal, ac, fps);
    let path = sway_path_for(left);
    let file = match reco_core::stabilize::SwayFile::read(&path, &settings) {
        Ok(f) => f,
        Err(e) => {
            if e.kind() != std::io::ErrorKind::NotFound {
                log::info!("Saved sway {} not used: {e}", path.display());
            }
            return None;
        }
    };
    let frame = |s: f32| (f64::from(s.max(0.0)) * fps).round() as u64;
    ranges
        .iter()
        .filter(|(a, b)| b > a)
        .all(|&(a, b)| {
            let (from, to) = (
                frame(a) + SWAY_EDGE_FRAMES,
                frame(b).saturating_sub(1 + SWAY_EDGE_FRAMES),
            );
            file.covers(from, to.max(from))
        })
        .then_some(file)
}

/// [`sway_file_covering`] for an export.
fn saved_sway_covering(p: &ExportParams<'_>, fps: f64) -> Option<reco_core::stabilize::SwayFile> {
    sway_file_covering(&p.left, &p.right, &p.cal, &p.autocam, &ranges(p), fps)
}

/// What a two-pass export's pass 1 must do: `(run the AI, measure the
/// sway)` - the saved detections, or (with stabilization) the saved
/// sway, don't cover the export.
#[cfg(feature = "autocam")]
fn analysis_needed(p: &ExportParams<'_>) -> (bool, bool) {
    let fps = source_fps(&p.left);
    let config = autocam_config(&p.autocam, false, p.cal.field_roi.as_ref());
    let choice = crate::detections::choose(
        &config,
        &p.left,
        &p.right,
        fps as f32,
        &ranges(p),
        p.autocam.rerun_ai,
    );
    log::info!("Export (two passes): {}", choice.text);
    let need_sway = p.autocam.planned.stabilize && saved_sway_covering(p, fps).is_none();
    if need_sway {
        log::info!("Export (two passes): no saved tripod sway for this export yet");
    }
    (!choice.replay, need_sway)
}

/// Run one pass of an export.
fn run_pass(p: &ExportParams<'_>, pass: Pass) -> ExportOutcome {
    use reco_io::output::{Codec, Quality};

    let codec: Codec = p.codec_str.parse().unwrap_or_default();
    let quality: Quality = p.quality_str.parse().unwrap_or_default();
    let autocam = &p.autocam;
    let report = &p.report;
    let (left, right) = (&p.left, &p.right);
    let (start_secs, end_secs) = (p.start_secs, p.end_secs);
    // Two-pass stages say which pass they are.
    let stage = match pass {
        Pass::Single => "",
        Pass::Analyze { ai: true } => "Pass 1 of 2 (finding ball and players): ",
        Pass::Analyze { ai: false } => "Pass 1 of 2 (measuring tripod sway): ",
        Pass::Render => "Pass 2 of 2 (rendering): ",
    };
    // Inputs and ranges for the detection cache decision.
    #[cfg(feature = "autocam")]
    let cache_inputs = (left.clone(), right.clone(), ranges(p));

    #[cfg(feature = "autocam")]
    if autocam.enabled && autocam.tracking_mode != "sweep" && !autocam.model_path.is_empty() {
        let model_path = std::path::Path::new(&autocam.model_path);
        if let Err(e) = reco_autocam::validate_model_path(model_path) {
            return failed(e.to_string());
        }
        if autocam.tracking_mode == "field"
            && !autocam.player_model_path.is_empty()
            && let Err(e) =
                reco_autocam::validate_model_path(std::path::Path::new(&autocam.player_model_path))
        {
            return failed(e.to_string());
        }
        if !autocam.ball_crop_model_path.is_empty()
            && let Err(e) = reco_autocam::validate_model_path(std::path::Path::new(
                &autocam.ball_crop_model_path,
            ))
        {
            return failed(e.to_string());
        }
    }

    #[cfg(feature = "autocam")]
    let field_roi = p.cal.field_roi.clone();

    let post_status = |text: String| report.status(text);

    post_status(format!("{stage}Probing source..."));

    use reco_core::source::FrameSource;
    let fps = source_fps(left);
    if let Ok(source) = reco_io::adapters::FfmpegFileSource::open_from_inputs(left, right, 0)
        && let Some(full_total) = source.total_frames()
    {
        let start_frames = if start_secs > 0.0 {
            (start_secs as f64 * fps) as u64
        } else {
            0
        };
        let end_frames = if end_secs > 0.0 {
            (end_secs as f64 * fps) as u64
        } else {
            full_total
        };
        let range_total = match p.keep_segments {
            // Same per-bound rounding as StitchJob's frame ranges.
            Some(ref segments) => segments
                .iter()
                .map(|&(a, b)| {
                    ((b as f64 * fps).round() as u64)
                        .saturating_sub((a as f64 * fps).round() as u64)
                })
                .sum(),
            None => end_frames.saturating_sub(start_frames),
        };
        report.total(range_total);
    }

    post_status(format!("{stage}Opening encoder and decoders..."));

    // Pass 1's video is only a by-product: a small throwaway file (see
    // FRICTION.md: StitchJob has no analysis-only mode).
    let throwaway = std::env::temp_dir().join(format!("reco_pass1_{}.mp4", std::process::id()));
    let (output, width, height) = match pass {
        Pass::Analyze { .. } => (throwaway.clone(), 640, 360),
        _ => (p.output.clone(), p.width, p.height),
    };

    let progress_report = Arc::clone(report);
    let progress_start = Instant::now();
    let progress_last_at = Arc::clone(&p.last_progress_at);
    let effective_output = match pass {
        Pass::Analyze { .. } => output.clone(),
        _ => p
            .stream_url
            .as_ref()
            .filter(|u| !u.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| output.clone()),
    };
    let format = reco_io::output::Format::for_output(&effective_output.to_string_lossy());
    if format.is_streaming() {
        log::info!("Streaming to {}", effective_output.display());
    }

    let mut job = reco_io::StitchJob::with_calibration(
        left.clone(),
        right.clone(),
        p.cal.clone(),
        effective_output.clone(),
    )
    .codec(codec)
    .quality(quality)
    .format(format)
    .resolution(width, height)
    .blend_width(p.blend)
    .sync_changes(p.autocam.sync_changes.clone())
    .decode(if p.fast_decode {
        reco_io::adapters::DecodeChoice::IntelQsv
    } else {
        reco_io::adapters::DecodeChoice::Standard
    })
    .on_progress(move |pr: &reco_core::session::types::FrameProgress| {
        let frames = pr.frames_completed;
        let elapsed = progress_start.elapsed().as_secs_f64();
        let fps = if elapsed > 0.0 {
            frames as f64 / elapsed
        } else {
            0.0
        };
        *progress_last_at.lock().unwrap() = Some(Instant::now());
        progress_report.progress(frames, fps, stage);
    });

    if let Some(config) = p.seam_match {
        job = job.on_session(move |session, _| {
            if let Err(e) = session.pipeline_mut().set_seam_match(Some(config)) {
                log::warn!("Seam color match: {e}");
            }
        });
    }
    if !p.image_adjust.is_neutral() {
        let adjust = p.image_adjust;
        job = job.on_session(move |session, _| {
            if let Err(e) = session.pipeline_mut().set_image_adjust(adjust) {
                log::warn!("Image adjustment: {e}");
            }
        });
    }
    // Black edges allowed (constrained look off for this match): the
    // export renders the camera's pose as it is.
    if !p.autocam.camera_framing.fits_coverage() {
        job = job.on_session(|session, _| session.set_constrained_look(false));
    }
    if p.vertical_scale != 1.0 {
        let scale = p.vertical_scale;
        job = job.on_session(move |session, _| {
            if let Err(e) = session.pipeline_mut().set_vertical_scale(scale) {
                log::warn!("Vertical scale: {e}");
            }
        });
    }

    // Scoreboard from the game log, drawn over the rendered video (pass 1's
    // throwaway video needs none).
    if let Some((style, entry)) = p.scoreboard.as_ref()
        && !matches!(pass, Pass::Analyze { .. })
    {
        match crate::scoreboard::overlay_track(style, entry, width, height) {
            Ok(track) => {
                log::info!("Export: scoreboard with {} score state(s)", track.len());
                job = job.on_session(move |session, _| {
                    session.set_overlay_track(Some(track.clone()));
                });
            }
            Err(e) => log::warn!("Scoreboard not drawn: {e}"),
        }
    }

    if let Some(segments) = p.keep_segments.clone() {
        // Start/end window minus the timeline cuts.
        if let Some(&(first, _)) = segments.first()
            && first > 0.0
        {
            post_status(format!("{stage}Seeking to {first:.0}s..."));
        }
        job = job.segments(
            segments
                .into_iter()
                .map(|(a, b)| reco_io::TimeRange::new(a as f64, b as f64))
                .collect(),
        );
    } else {
        if start_secs > 0.0 {
            let skip_frames = (start_secs as f64 * fps) as u64;
            post_status(format!(
                "{stage}Seeking to {start_secs:.0}s (skipping ~{skip_frames} frames)..."
            ));
            job = job.start_time(start_secs as f64);
        }
        if end_secs > 0.0 {
            job = job.end_time(end_secs as f64);
        }
    }

    if p.replay_enabled && !matches!(pass, Pass::Analyze { .. }) {
        let replay_path = effective_output.with_extension("replay.mkv");
        log::info!("Replay recording: {}", replay_path.display());
        job = job.with_replay_recording(&replay_path);
    }

    if let Some(ref ep) = p.events_path
        && !matches!(pass, Pass::Analyze { .. })
    {
        log::info!("Pipeline events: {}", ep.display());
        job = job.events(ep);
    }

    let finalizing_report = Arc::clone(report);
    job = job.on_finalizing(move || {
        finalizing_report.status(format!("{stage}Finalizing output file..."));
    });

    let telem_report = Arc::clone(report);
    job = job.on_session(move |session, _source| {
        let sink = ExportTelemetrySink {
            report: Arc::clone(&telem_report),
        };
        session.telemetry_mut().set_sink(Box::new(sink), 30);
    });

    // Tripod sway: replay the saved sway when it covers this export (it
    // does in two-pass pass 2), else measure it on CPU-decoded frames and
    // save it beside the left video.
    #[cfg(feature = "autocam")]
    let sway_corrections = if autocam.planned.stabilize {
        let (config, settings) = stabilizer_setup(left, right, &p.cal, autocam, fps);
        let path = sway_path_for(left);
        match saved_sway_covering(p, fps) {
            Some(file) => {
                log::info!("Export: replaying saved sway from {}", path.display());
                let corrections = file.corrections(&config);
                let shared = Arc::new(corrections.clone());
                job = job.on_session(move |session, source| {
                    session.set_saved_sway(corrections.clone(), source.info().fps);
                });
                Some(shared)
            }
            None => {
                log::info!(
                    "Export: measuring tripod sway, saving it to {}",
                    path.display()
                );
                job = job.force_cpu_decode();
                job = job.on_session(move |session, source| {
                    session.set_stabilizer(
                        config.clone(),
                        source.info().fps,
                        Some(reco_core::stabilize::SwaySave {
                            path: path.clone(),
                            settings: settings.clone(),
                        }),
                    );
                });
                None
            }
        }
    } else {
        None
    };

    // Lookahead: the light planned camera plans over it; the standard
    // camera centred-smooths its poses with it. Pass 1 and pass 2 of a
    // two-pass export need none.
    #[cfg(feature = "autocam")]
    {
        let lookahead = match (pass, autocam.plan_mode()) {
            (Pass::Single, Some(reco_autocam::planner::PlanMode::Light)) => {
                f64::from(autocam.planned.light_lookahead_secs)
            }
            (Pass::Single, None) => autocam.lookahead_secs,
            _ => 0.0,
        };
        if autocam.enabled && lookahead > 0.0 {
            job = job.lookahead(lookahead);
        }
    }

    // A pass 1 that only measures the sway runs no AI.
    #[cfg(feature = "autocam")]
    if autocam.enabled
        && !autocam.model_path.is_empty()
        && !matches!(pass, Pass::Analyze { ai: false })
    {
        let mut ac = autocam.clone();
        if matches!(pass, Pass::Analyze { .. }) {
            // Pass 1 only gathers detections: no planning.
            ac.planned.camera_mode = "standard".into();
        }
        let force_record = matches!(pass, Pass::Analyze { .. });
        // Pass 1 exists to save detections for pass 2, whatever the setting
        // (its camera mode was just switched off above).
        let save = force_record || ac.uses_saved_detections();
        // Pass 2 plans from what pass 1 just saved: never re-run the AI.
        let rerun = ac.rerun_ai && pass != Pass::Render;
        let status_report = Arc::clone(report);
        job = job.on_session(move |session, source| {
            let info = source.info();
            let is_10bit =
                source.gpu_pixel_format() == reco_core::render::renderer::GpuPixelFormat::P010;
            let mut autocam_config = autocam_config(&ac, is_10bit, field_roi.as_ref());
            autocam_config.sway_corrections = sway_corrections.clone();
            let mut cache_note = "";
            if save {
                let (left, right, ranges) = &cache_inputs;
                let mut choice = crate::detections::choose(
                    &autocam_config,
                    left,
                    right,
                    info.fps as f32,
                    ranges,
                    rerun || force_record,
                );
                if force_record {
                    choice.cache.mode = reco_autocam::detections_cache::CacheMode::Record;
                    choice.replay = false;
                }
                log::info!("Export: {}", choice.text);
                cache_note = if choice.replay {
                    " (saved detections, AI skipped)"
                } else {
                    " (saving detections)"
                };
                autocam_config = autocam_config.with_detections(choice.cache);
            }
            let result = reco_autocam::setup_autocam(
                session,
                &autocam_config,
                info.fps as f32,
                source.is_gpu_resident(),
            );
            let banner: String = match result {
                Ok(true) => format!("{stage}AI tracking: active{cache_note}"),
                Ok(false) => {
                    "AI tracking unavailable - build with --features tensorrt, or use CPU decode"
                        .into()
                }
                Err(e) => format!("AI tracking failed: {e}"),
            };
            log::info!("Export: {banner}");
            // Banner goes to the export status only, never the main status
            // bar: it can land after the export completion handler and
            // would otherwise clobber the final outcome shown there.
            status_report.status(banner);
        });
    }
    // Defense in depth: the GUI blocks Start when AI is on with no model,
    // but if that guard is ever bypassed, say so rather than silently
    // producing a tracking-free export.
    #[cfg(feature = "autocam")]
    if autocam.enabled && autocam.model_path.is_empty() {
        log::warn!("AI tracking enabled but no model selected; exporting WITHOUT tracking");
    }
    #[cfg(not(feature = "autocam"))]
    let _ = (&autocam, &stabilizer_setup, &saved_sway_covering);

    let result = job.run(p.interrupted);
    if matches!(pass, Pass::Analyze { .. }) {
        let _ = std::fs::remove_file(&throwaway);
    }
    match result {
        Ok(r) => ExportOutcome::Ok(r.frames_processed, p.output.clone()),
        Err(e) => {
            if p.interrupted.load(Ordering::Relaxed) {
                ExportOutcome::Cancelled
            } else {
                ExportOutcome::Failed(e.into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn style_presets_and_defaults() {
        let d = PlannedUi::default();
        assert_eq!(d.camera_mode, "two_pass");
        assert!(d.stabilize && d.planned());
        assert_eq!(PlannedUi::style_values("balanced"), Some((0.5, 0.5)));
        assert_eq!(PlannedUi::style_values("custom"), None);
    }

    #[cfg(feature = "autocam")]
    #[test]
    fn balanced_planner_matches_the_tested_defaults() {
        let cfg = PlannedUi::default().planner_config(&CameraFraming::default(), 20.0);
        let def = reco_autocam::planner::PlannerConfig::default();
        assert!((cfg.still_weight - def.still_weight).abs() < 1e-9);
        assert!((cfg.zoom_still_weight - def.zoom_still_weight).abs() < 1e-9);
        assert!((cfg.smooth_weights[1] - def.smooth_weights[1]).abs() < 1e-9);
        assert!((cfg.smooth_weights[2] - def.smooth_weights[2]).abs() < 1e-9);
        assert_eq!(cfg.preferred_fov_deg, Some(DEFAULT_PREFERRED_FOV));
        assert!(cfg.validate().is_ok());
        // A framing narrower than the default preferred view clamps it.
        let framing = CameraFraming {
            tightest_fov_deg: Some(20.0),
            widest_fov_deg: Some(30.0),
            ..Default::default()
        };
        let cfg = PlannedUi::default().planner_config(&framing, 20.0);
        assert_eq!(cfg.preferred_fov_deg, Some(30.0));
        // Half-court views are off unless chosen.
        assert_eq!(cfg.half_court_weight, 0.0);
        let on = PlannedUi {
            half_court: true,
            ..Default::default()
        };
        let cfg = on.planner_config(&framing, 20.0);
        assert!(cfg.half_court_weight > 0.0 && cfg.validate().is_ok());
        // Steadier = a higher moving cost.
        let steady = PlannedUi {
            steady: 1.0,
            ..Default::default()
        }
        .planner_config(&CameraFraming::default(), 20.0);
        assert!(steady.still_weight > def.still_weight * 3.9);
        // The match's constrained look decides whether the zoom fits the
        // coverage (on unless turned off).
        assert!(def.fit_coverage);
        let black_ok = CameraFraming {
            constrained_look: Some(false),
            ..Default::default()
        };
        assert!(
            !PlannedUi::default()
                .planner_config(&black_ok, 20.0)
                .fit_coverage
        );
    }
}
