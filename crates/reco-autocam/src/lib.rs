//! Automatic camera control for reco.
//!
//! The intelligence layer. [`trackers`] turn noisy per-frame detections
//! into a clean [`WorldState`](reco_core::detect::tracker::WorldState) with
//! stable identities and lifecycle flags; [`panners`] turn that world
//! state into a virtual-camera [`ViewportPosition`](reco_core::detect::director::ViewportPosition).
//! Detector backends live in [`reco_detect`] and are re-exported at
//! crate root for convenience but are not owned here.
//!
//! # What this crate owns
//!
//! - [`trackers::BallTracker`] (stateful singleton) / [`trackers::ClassProvider`]
//!   (stateless per-class projector) - the two shapes of
//!   [`Tracker`](reco_core::detect::tracker::Tracker).
//! - [`panners::FieldPanner`] / [`panners::SweepPanner`] /
//!   [`panners::FilePanner`] - camera-motion policies implementing
//!   [`Panner`](reco_core::detect::panner::Panner).
//! - [`RoiFilteredDetector`] - polygonal-ROI mask wrapper over any
//!   `UnifiedDetector`, pre-filtering detections before they reach a
//!   tracker.
//! - [`StaticSpotFilter`] - drops ball detections that stay at one
//!   place (cones, spare balls, logos).
//! - [`crop_tracker::CropBallDetector`] - tracks the ball with a
//!   native-resolution crop and a small model instead of the whole,
//!   downscaled frame (see [`AutocamConfig::ball_crop_model_path`]).
//! - [`TrackingMode`] + [`AutocamConfig`] + [`setup_autocam`] -
//!   orchestration glue a consumer calls once per session.
//!
//! # Safety policy
//!
//! Zero `unsafe` code by construction. All platform / FFI boundaries
//! live in reco-core (wgpu, zero-copy) or reco-detect (ORT, CUDA), so
//! this crate stays in safe Rust. CI enforces via `#![forbid(unsafe_code)]`;
//! introducing `unsafe` here requires a lint override + an explicit
//! PR discussion.
//!
//! # Usage
//!
//! ```rust,no_run
//! use reco_autocam::{AutocamConfig, TrackingMode};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let mut session: reco_core::session::StitchSession = todo!();
//! let config = AutocamConfig::new("ball_v0.onnx")
//!     .with_tracking_mode(TrackingMode::Field);
//! reco_autocam::setup_autocam(&mut session, &config, 30.0, false)?;
//! # Ok(()) }
//! ```

#![forbid(unsafe_code)]

mod class_roles;
pub mod crop_tracker;
pub mod detections_cache;
pub mod hindsight;
pub mod panners;
pub mod planner;
pub mod review;
mod roi_filter;
mod static_spots;
pub mod trackers;
mod tracking_mode;

// Re-export detector types from reco-detect for backwards compatibility.
// Ort-backed detectors are only available when the `ort` feature is
// enabled on this crate (passed through to reco-detect). Builds that
// opt out of ort (e.g. Jetson with glibc-incompatible prebuilt ort-sys)
// and rely on tensorrt-native + .engine models don't see these
// re-exports.
#[cfg(feature = "ort")]
pub use reco_detect::CpuYoloDetector;
#[cfg(all(feature = "ort", target_os = "macos"))]
pub use reco_detect::MetalYoloDetector;
#[cfg(all(feature = "ort", any(target_os = "linux", target_os = "windows")))]
pub use reco_detect::OrtGpuDetector;
#[cfg(feature = "tensorrt-native")]
pub use reco_detect::TrtGpuDetector;

pub use class_roles::{
    BALL_CLASS, BALL_HOOP_CLASS, BALL_OUTSIDE_CLASS, ClassRoleDetector, PLAYER_CLASS,
    effective_player_interval,
};
pub use roi_filter::{
    FieldMask, HOOP_RADIUS, HoopAreas, HoopCircle, OutsideBand, RoiAnchor, RoiFilteredDetector,
};
pub use static_spots::{DEFAULT_STATIC_SPOT_SECS, StaticSpotConfig, StaticSpotFilter};
pub mod wgpu_detector;
pub use wgpu_detector::WgpuPreprocessingDetector;
// `RoiFilteredGpuDetector` and `RoiFilteredMetalDetector` were
// deleted: the unified `RoiFilteredDetector` covers every residency
// because it wraps `Box<dyn UnifiedDetector>`.
pub use tracking_mode::TrackingMode;

use reco_core::detect::detector::CameraId;
use std::io;
use std::path::Path;

/// Verify that an AI model file or model directory exists.
///
/// Call this at user-input boundaries before opening video sources. Regular
/// files cover ONNX, TensorRT, and CoreML models; directories cover NCNN.
pub fn validate_model_path(path: &Path) -> io::Result<()> {
    if path.as_os_str().is_empty() || !path.try_exists()? {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("AI model path does not exist: {}", path.display()),
        ));
    }
    Ok(())
}

/// Set up automatic camera control on any [`DetectionTarget`](reco_core::detect::DetectionTarget).
///
/// Configures the appropriate detector (CPU, GPU/CUDA, or Metal) based
/// on the current platform and zero-copy mode, then attaches the
/// tracker(s) and panner chain selected by [`TrackingMode`].
///
/// When `field_roi` is provided, the detector is wrapped in an ROI filter
/// that discards detections outside the playing field polygon before they
/// reach the director.
///
/// Configuration for the autocam pipeline.
///
/// All fields have sensible defaults. Only `model_path` is required.
///
/// # Example
///
/// ```rust,ignore
/// use reco_autocam::{AutocamConfig, TrackingMode};
///
/// let config = AutocamConfig::new("model.onnx")
///     .with_tracking_mode(TrackingMode::Field)
///     .with_detection_interval(3);
///
/// reco_autocam::setup_autocam(&mut session, &config, 30.0, false)?;
/// ```
#[derive(Debug, Clone)]
pub struct AutocamConfig {
    /// Path to a YOLO model file (.onnx, .engine, .mlmodelc, or NCNN dir).
    /// With [`player_model_path`](Self::player_model_path) set this is
    /// the ball model; otherwise it serves both the ball and players.
    pub model_path: std::path::PathBuf,
    /// Optional dedicated player model, loaded on the same backend as
    /// `model_path`. Only used in [`TrackingMode::Field`].
    pub player_model_path: Option<std::path::PathBuf>,
    /// Optional small ball model (typically 640 input) for crop tracking:
    /// while the ball is tracked it runs on a native-resolution crop
    /// around it, and `model_path` (typically 1280) searches the whole
    /// frame only when the ball is lost and on periodic checks. See
    /// [`crop_tracker`]. Needs CPU-resident frames, a model that only
    /// serves the ball (a player model, or no players wanted), and the
    /// `ort` feature; otherwise it is ignored with a warning.
    pub ball_crop_model_path: Option<std::path::PathBuf>,
    /// Tracking strategy (default: Field).
    pub tracking_mode: TrackingMode,
    /// Run the (ball) model every N frames (default: 1).
    pub detection_interval: u64,
    /// Run the player model every N frames (default:
    /// [`DEFAULT_PLAYER_INTERVAL`]). Rounded up to a multiple of
    /// `detection_interval`, see [`effective_player_interval`]. Ignored
    /// without a player model (one model finds both in the same run).
    pub player_interval: u64,
    /// Optional playing field ROI polygons for filtering.
    pub field_roi: Option<reco_core::calibration::FieldRoi>,
    /// Field masks that change during the video (e.g. the camera was
    /// moved at half-time). When non-empty this replaces `field_roi`;
    /// each mask applies from its `start_secs`, the earliest also before
    /// it. Needs a source that reports frame positions
    /// ([`FrameSource::frame_position`](reco_core::source::FrameSource::frame_position));
    /// otherwise the earliest mask is used throughout.
    pub field_roi_changes: Vec<reco_core::calibration::FieldRoiChange>,
    /// Whether the source produces P010 (10-bit NV12) frames.
    pub is_10bit: bool,
    /// Field panner tuning. Only used when tracking_mode is Field.
    pub field_panner_config: Option<crate::panners::FieldPannerConfig>,
    /// Minimum confidence for ball detections, `0..=1`. `None` uses the
    /// tracking mode's default (see [`default_ball_confidence`]).
    pub ball_confidence: Option<f32>,
    /// Minimum confidence for player detections, `0..=1` (default:
    /// [`DEFAULT_PLAYER_CONFIDENCE`]). Applies to a single model's
    /// player class as well as to a dedicated player model.
    pub player_confidence: f32,
    /// Ignore ball detections that stay at one place this long, seconds
    /// (cones, spare balls, logos; see [`StaticSpotFilter`]). `0`
    /// disables. Default: [`DEFAULT_STATIC_SPOT_SECS`].
    pub static_spot_secs: f64,
    /// Save the detector stack's output for later exports, or replay a
    /// saved file instead of running the models (see
    /// [`detections_cache`]). `None`: run the models, save nothing.
    pub detections: Option<detections_cache::DetectionCache>,
    /// With replayed detections, choose the ball's path over the whole
    /// saved run in hindsight (see [`hindsight`]) instead of the live
    /// tracker's frame-by-frame choice. Ignored without a replay.
    pub ball_hindsight: bool,
    /// Plan the camera path (see [`planner`]) instead of the live field
    /// panner, with these settings. Needs field tracking.
    pub planned_camera: Option<planner::PlannerConfig>,
    /// How the planned camera plans: [`Full`](planner::PlanMode::Full)
    /// over the whole run from replayed detections (the ball chosen in
    /// hindsight, as with [`ball_hindsight`](Self::ball_hindsight)), or
    /// [`Light`](planner::PlanMode::Light) during the export over the
    /// lookahead buffer.
    pub planned_camera_mode: planner::PlanMode,
    /// Saved tripod sway corrections by source frame (see
    /// [`reco_core::stabilize::SwayFile::corrections`]). The full planned
    /// camera removes them from saved detections, matching the stabilized
    /// view; live detections are corrected by the session.
    pub sway_corrections: Option<std::sync::Arc<std::collections::BTreeMap<u64, [f32; 3]>>>,
    /// Camera sync per recording, `(left input frame, offset)` (see
    /// [`reco_core::sync`]); empty for one offset over the whole match.
    /// Saved detections record it: the right camera's frames move with it.
    pub sync_changes: Vec<(u64, i64)>,
    /// Ball detections the user marked "not the ball". With saved
    /// detections replayed in hindsight (the full planned camera, or
    /// [`ball_hindsight`](Self::ball_hindsight)) each one and its track
    /// are left out of the ball path.
    pub not_ball: Vec<hindsight::NotBallMark>,
    /// The field masks' goal marks are basketball hoops: keep balls
    /// around them ([`HOOP_RADIUS`]), where shots and rebounds are outside
    /// the field outline, for the hindsight ball path to follow when they
    /// are connected to play (see [`hindsight::link_hoop_balls`]). The
    /// live tracker ignores them. The marks then don't set the ends the
    /// planned camera frames; the mask's corners do.
    pub hoop_areas: bool,
}

/// Default [`AutocamConfig::ball_confidence`] in field (and sweep) mode:
/// low, since the player cluster carries the framing and COCO models
/// often score a distant ball below 0.25.
pub const DEFAULT_BALL_CONFIDENCE: f32 = 0.10;
/// Default [`AutocamConfig::ball_confidence`] in ball mode, where a false
/// ball moves the camera directly.
pub const DEFAULT_BALL_MODE_CONFIDENCE: f32 = 0.25;

/// The ball confidence used for `mode` when none is set.
pub fn default_ball_confidence(mode: TrackingMode) -> f32 {
    match mode {
        TrackingMode::Ball => DEFAULT_BALL_MODE_CONFIDENCE,
        TrackingMode::Field | TrackingMode::Sweep => DEFAULT_BALL_CONFIDENCE,
    }
}
/// Default [`AutocamConfig::player_confidence`].
pub const DEFAULT_PLAYER_CONFIDENCE: f32 = 0.40;
/// How far outside the field outline (fraction of the frame) a point
/// still counts as inside, for masks drawn slightly tight.
const ROI_EDGE_TOLERANCE: f64 = 0.01;

/// How long the ball tracker holds the last position after the ball
/// disappears (a keeper holding it, a crowd in front of it), seconds of
/// video.
const BALL_HOLD_SECS: f32 = 2.0;
/// How fast the ball tracker's jump gate widens while holding, radians
/// per second, so a ball that reappears elsewhere is picked up again.
const BALL_HOLD_GATE_GROWTH: f32 = 0.5;
/// How long a ball outside the field mask (a throw-in held overhead)
/// must stay in place before it may start a track, seconds of video.
const OUTSIDE_START_SECS: f32 = 0.3;
/// Lowest score such a ball needs on every one of those frames.
const OUTSIDE_START_CONF: f32 = 0.4;

/// Default [`AutocamConfig::player_interval`].
pub const DEFAULT_PLAYER_INTERVAL: u64 = 3;

impl AutocamConfig {
    /// Create a new config with the given model path and sensible defaults.
    pub fn new(model_path: impl Into<std::path::PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            player_model_path: None,
            ball_crop_model_path: None,
            tracking_mode: TrackingMode::Field,
            detection_interval: 1,
            player_interval: DEFAULT_PLAYER_INTERVAL,
            field_roi: None,
            field_roi_changes: Vec::new(),
            is_10bit: false,
            field_panner_config: None,
            ball_confidence: None,
            player_confidence: DEFAULT_PLAYER_CONFIDENCE,
            static_spot_secs: DEFAULT_STATIC_SPOT_SECS,
            detections: None,
            ball_hindsight: false,
            planned_camera: None,
            planned_camera_mode: planner::PlanMode::Full,
            sway_corrections: None,
            sync_changes: Vec::new(),
            not_ball: Vec::new(),
            hoop_areas: false,
        }
    }

    /// Record to or replay from a detection cache (see
    /// [`detections`](Self::detections)).
    /// Plan the camera path in advance with these settings (see
    /// [`planned_camera`](Self::planned_camera)) in `mode`.
    pub fn with_planned_camera(
        mut self,
        planner: planner::PlannerConfig,
        mode: planner::PlanMode,
    ) -> Self {
        self.planned_camera = Some(planner);
        self.planned_camera_mode = mode;
        self
    }

    pub fn with_detections(mut self, cache: detections_cache::DetectionCache) -> Self {
        self.detections = Some(cache);
        self
    }

    /// Set the tracking mode.
    pub fn with_tracking_mode(mut self, mode: TrackingMode) -> Self {
        self.tracking_mode = mode;
        self
    }

    /// Set the detection interval (the ball model's, with two models).
    pub fn with_detection_interval(mut self, interval: u64) -> Self {
        self.detection_interval = interval;
        self
    }

    /// Use a dedicated player model alongside `model_path` (Field mode).
    pub fn with_player_model(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.player_model_path = Some(path.into());
        self
    }

    /// Track the ball with native-resolution crops using this small
    /// ball model (see [`ball_crop_model_path`](Self::ball_crop_model_path)).
    pub fn with_ball_crop_model(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.ball_crop_model_path = Some(path.into());
        self
    }

    /// Set the player model's interval in frames.
    pub fn with_player_interval(mut self, interval: u64) -> Self {
        self.player_interval = interval;
        self
    }

    /// Set the ball and player confidence thresholds.
    pub fn with_confidence(mut self, ball: f32, player: f32) -> Self {
        self.ball_confidence = Some(ball);
        self.player_confidence = player;
        self
    }

    /// Set the ball confidence threshold (`None`: the mode's default).
    pub fn with_ball_confidence(mut self, ball: Option<f32>) -> Self {
        self.ball_confidence = ball;
        self
    }

    /// Set the player confidence threshold.
    pub fn with_player_confidence(mut self, player: f32) -> Self {
        self.player_confidence = player;
        self
    }

    /// Set how long a ball detection may stay at one place before it is
    /// ignored (seconds, `0` disables; see
    /// [`static_spot_secs`](Self::static_spot_secs)).
    pub fn with_static_spot_secs(mut self, secs: f64) -> Self {
        self.static_spot_secs = secs;
        self
    }

    /// Treat the field masks' goal marks as basketball hoops (see
    /// [`hoop_areas`](Self::hoop_areas)).
    pub fn with_hoop_areas(mut self, on: bool) -> Self {
        self.hoop_areas = on;
        self
    }

    /// Set the field ROI for detection filtering.
    pub fn with_field_roi(mut self, roi: reco_core::calibration::FieldRoi) -> Self {
        self.field_roi = Some(roi);
        self
    }

    /// Set field masks that change during the video (see
    /// [`field_roi_changes`](Self::field_roi_changes)).
    pub fn with_field_roi_changes(
        mut self,
        changes: Vec<reco_core::calibration::FieldRoiChange>,
    ) -> Self {
        self.field_roi_changes = changes;
        self
    }

    /// Mark the source as P010 (10-bit NV12).
    ///
    /// When set, GPU detectors allocate scratch buffers to convert 10-bit
    /// samples to 8-bit before NPP color conversion.
    pub fn with_10bit(mut self, is_10bit: bool) -> Self {
        self.is_10bit = is_10bit;
        self
    }
}

/// Inputs every detector backend needs, gathered once per session.
#[cfg_attr(
    not(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn")),
    allow(dead_code)
)]
struct BuildOptions {
    input_width: u32,
    input_height: u32,
    use_zero_copy: bool,
    /// Only the CUDA (TensorRT, Linux ORT) backends read this.
    #[cfg_attr(
        not(any(feature = "tensorrt-native", target_os = "linux")),
        allow(dead_code)
    )]
    is_10bit: bool,
}

/// Load one model on the best available backend for this platform and
/// frame residency. `Ok(None)` when no backend could take it.
#[cfg_attr(
    not(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn")),
    allow(unused_variables)
)]
fn build_detector(
    target: &impl reco_core::detect::DetectionTarget,
    model_path: &Path,
    confidence: f32,
    opts: &BuildOptions,
) -> Result<Option<Box<dyn reco_core::detect::detector::UnifiedDetector>>, Box<dyn std::error::Error>>
{
    let model_path = model_path.to_str().unwrap_or("");
    let (input_width, input_height) = (opts.input_width, opts.input_height);
    let use_zero_copy = opts.use_zero_copy;

    // Native TensorRT path: if the model is a .engine file and the feature
    // is enabled, use TrtGpuDetector directly (no ORT dependency).
    #[cfg(feature = "tensorrt-native")]
    if use_zero_copy && model_path.ends_with(".engine") {
        // Read labels from sidecar file (e.g. model.engine -> model.labels).
        let labels_path = std::path::Path::new(model_path).with_extension("labels");
        let trt_labels = reco_detect::read_labels_file(&labels_path);
        if !trt_labels.is_empty() {
            log::info!(
                "Autocam: loaded {} class labels from {}",
                trt_labels.len(),
                labels_path.display()
            );
        }
        match reco_detect::TrtGpuDetector::try_new(
            model_path,
            input_width,
            input_height,
            confidence,
            trt_labels,
            opts.is_10bit,
        ) {
            Ok(Some(trt_det)) => {
                log::info!("Autocam: native TensorRT detection enabled (engine: {model_path})");
                return Ok(Some(Box::new(trt_det)));
            }
            Ok(None) => log::warn!("Autocam: NPP not available, TRT detection disabled"),
            Err(e) => log::warn!("Autocam: TRT detector init failed ({e})"),
        }
    }

    // ORT-based GPU detection (fallback for .onnx models or when tensorrt-native is not enabled).
    // Linux only: OrtGpuDetector accepts DetectorFrame::Cuda (CUDA NV12 pointers from V4L2/VAAPI).
    // On Windows, D3D11VA zero-copy produces WgpuNv12 frames instead — use the wgpu preprocessing
    // path below which wraps CpuYoloDetector (still gets TensorRT EP for inference).
    #[cfg(all(feature = "ort", target_os = "linux"))]
    if use_zero_copy {
        match OrtGpuDetector::try_new(
            model_path,
            input_width,
            input_height,
            confidence,
            Vec::new(),
            opts.is_10bit,
        ) {
            Ok(Some(gpu_det)) => {
                log::info!("Autocam: GPU YOLO detection enabled (model: {model_path})");
                return Ok(Some(Box::new(gpu_det)));
            }
            Ok(None) => {
                log::warn!("Autocam: NPP not available, ORT GPU detection disabled");
            }
            Err(e) => log::warn!("Autocam: GPU detector init failed ({e})"),
        }
    }

    #[cfg(all(feature = "ort", target_os = "macos"))]
    if use_zero_copy {
        match MetalYoloDetector::try_new(
            model_path,
            target.gpu(),
            input_width,
            input_height,
            confidence,
            Vec::new(),
        ) {
            Ok(metal_det) => {
                log::info!("Autocam: Metal YOLO detection enabled (model: {model_path})");
                return Ok(Some(Box::new(metal_det)));
            }
            Err(e) => log::warn!("Autocam: Metal detector init failed ({e})"),
        }
    }

    // NCNN backend: use for _ncnn_model directories (Ultralytics NCNN export).
    // Fastest CPU inference on ARM (RPi5: ~67ms vs ORT ~130ms).
    #[cfg(feature = "ncnn")]
    if std::path::Path::new(model_path).is_dir() {
        match reco_detect::NcnnYoloDetector::new(
            model_path,
            640, // default NCNN input size
            input_width,
            input_height,
            confidence,
            Vec::new(), // labels loaded from sidecar if needed
        ) {
            Ok(ncnn_det) => {
                log::info!("Autocam: NCNN YOLO detection enabled (model: {model_path})");
                return Ok(Some(Box::new(ncnn_det)));
            }
            Err(e) => log::warn!("Autocam: NCNN detector init failed ({e}), trying ORT fallback"),
        }
    }

    // wgpu preprocessing path: when GPU detection backends failed but we
    // have wgpu texture views from D3D11VA staging. Uses the compute shader
    // preprocessor (NV12 → float32 CHW) + CpuYoloDetector with DirectML EP.
    // Works on any DX12 GPU including Pascal, AMD, and Intel.
    #[cfg(feature = "ort")]
    if use_zero_copy {
        let gpu = target.gpu();
        let yolo = CpuYoloDetector::with_config(model_path, confidence, Vec::new())?;
        let input_size = yolo.input_size();
        let wrapper = WgpuPreprocessingDetector::new(
            Box::new(yolo),
            gpu.device().clone(),
            gpu.queue().clone(),
            input_size,
            input_width,
            input_height,
        );
        log::info!(
            "Autocam: wgpu preprocessing + DirectML detection enabled (model: {model_path})"
        );
        return Ok(Some(Box::new(wrapper)));
    }

    // ORT CPU fallback for .onnx files. (`return` keeps this valid
    // whichever of the cfg blocks below is compiled in.)
    #[cfg(feature = "ort")]
    #[allow(clippy::needless_return)]
    {
        let yolo = CpuYoloDetector::with_config(model_path, confidence, Vec::new())?;
        log::info!("Autocam: YOLO detection enabled (model: {model_path})");
        return Ok(Some(Box::new(yolo)));
    }

    // Without ort, detection only activates via the tensorrt-native or
    // ncnn branches above. Log so the user understands why.
    #[cfg(not(feature = "ort"))]
    {
        log::warn!(
            "Autocam: no detector attached. Build has `ort` disabled; only `.engine` \
             (tensorrt-native) and NCNN `_ncnn_model` directories are supported. \
             Received model_path={model_path}"
        );
        Ok(None)
    }
}

/// Wrap the ball model `ball` in a [`crop_tracker::CropBallDetector`]
/// when [`AutocamConfig::ball_crop_model_path`] is set and crop tracking
/// can work here; otherwise return `ball` unchanged (with a warning
/// saying why). `serves_players`: `ball` also provides the players,
/// which a crop tracker (reporting only the ball) would drop.
#[cfg_attr(not(feature = "ort"), allow(unused_variables))]
fn with_crop_tracking(
    target: &impl reco_core::detect::DetectionTarget,
    ball: Box<dyn reco_core::detect::detector::UnifiedDetector>,
    config: &AutocamConfig,
    ball_conf: f32,
    opts: &BuildOptions,
    serves_players: bool,
) -> Result<Box<dyn reco_core::detect::detector::UnifiedDetector>, Box<dyn std::error::Error>> {
    let Some(crop_path) = config
        .ball_crop_model_path
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
    else {
        return Ok(ball);
    };
    if opts.use_zero_copy {
        log::warn!(
            "Autocam: crop ball tracking needs CPU-decoded frames; this source decodes on the \
             GPU, so {} is not used",
            crop_path.display()
        );
        return Ok(ball);
    }
    if serves_players {
        log::warn!(
            "Autocam: crop ball tracking needs a ball model that does not also find the players \
             (add a player model); {} is not used",
            crop_path.display()
        );
        return Ok(ball);
    }

    #[cfg(not(feature = "ort"))]
    {
        log::warn!(
            "Autocam: crop ball tracking needs the `ort` feature; {} is not used",
            crop_path.display()
        );
        Ok(ball)
    }

    #[cfg(feature = "ort")]
    {
        let crop = CpuYoloDetector::with_config(crop_path, ball_conf, Vec::new())?;
        let crop_size = crop.input_size();
        let full_names = ball
            .class_names()
            .map(<[String]>::to_vec)
            .unwrap_or_default();
        let (Some(full_ball), Some(crop_ball)) = (
            class_roles::dedicated_ball_class(&full_names),
            class_roles::dedicated_ball_class(crop.class_names()),
        ) else {
            log::warn!(
                "Autocam: no ball class in the ball or crop model; crop ball tracking is off"
            );
            return Ok(ball);
        };

        let calibration = target.pipeline().calibration().clone();
        let aspect = calibration.left.width as f32 / calibration.left.height.max(1) as f32;
        let scene = reco_core::render::scene::SceneGeometry::from_layout_with_aspect(
            &calibration.layout,
            aspect,
        );
        let mapper: crop_tracker::CameraMapper = Box::new(move |camera, x, y| {
            use reco_core::detect::detector::CameraId;
            let pos =
                reco_core::projection::camera_to_panorama(camera, x, y, &calibration, &scene)?;
            let other = match camera {
                CameraId::Left => CameraId::Right,
                CameraId::Right => CameraId::Left,
            };
            reco_core::projection::panorama_to_camera(
                pos.yaw,
                pos.pitch,
                other,
                &calibration,
                &scene,
            )
        });

        let cfg = crop_tracker::CropTrackerConfig {
            track_conf: ball_conf,
            ..Default::default()
        };
        log::info!(
            "Autocam: crop ball tracking - {} on {crop_size}x{crop_size} native crops while the \
             ball is tracked, {} on the whole frame to find it (whole-frame check every {} \
             steps; every {} steps in the camera without the ball; static objects learned)",
            crop_path.display(),
            config.model_path.display(),
            cfg.check_every,
            cfg.idle_check_every
        );
        Ok(Box::new(crop_tracker::CropBallDetector::new(
            ball,
            full_ball,
            Box::new(crop),
            crop_ball,
            crop_size,
            cfg,
            Some(mapper),
        )))
    }
}

/// The field masks to filter with: `field_roi_changes` when given,
/// else `field_roi` from the start. A mask only filters if at least one
/// polygon has 3 or more points (a camera with fewer is not filtered).
/// Replay `file` with the ball chosen in hindsight over the whole run
/// (see [`hindsight`]): detections are mapped to panorama angles with the
/// target's calibration, the best ball path is found, and only the ball
/// on it is reported.
fn hindsight_replay(
    calibration: &reco_core::calibration::MatchCalibration,
    file: detections_cache::CacheFile,
    sway: Option<&std::collections::BTreeMap<u64, [f32; 3]>>,
    not_ball: &[hindsight::NotBallMark],
    hoops: Option<&HoopAreas>,
) -> (
    detections_cache::Replay,
    detections_cache::BallSteps,
    Vec<Option<usize>>,
) {
    if let Some(m) = sway {
        log::info!(
            "Autocam: saved detections corrected for tripod sway ({} frames of sway)",
            m.len()
        );
    }
    let t0 = std::time::Instant::now();
    let steps = hindsight_replay_steps(calibration, &file, sway, not_ball, hoops);
    let path = hindsight::choose_ball_path(&steps.steps, &hindsight::BallPathConfig::default());
    let on_path = path.iter().filter(|p| p.is_some()).count();
    let cands: usize = steps.steps.iter().map(|s| s.cands.len()).sum();
    log::info!(
        "Autocam: hindsight ball path - ball chosen on {on_path} of {} detection steps \
         ({cands} candidates), {:.0} ms",
        steps.steps.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    let replay = detections_cache::Replay::new(file).with_ball_path(
        &steps,
        &path,
        vec![BALL_CLASS, BALL_OUTSIDE_CLASS, BALL_HOOP_CLASS],
        BALL_CLASS,
    );
    (replay, steps, path)
}

/// The saved detections laid out as hindsight steps in panorama angles,
/// with the tripod sway (when given) taken out and the `not_ball` marks'
/// tracks marked rejected, and the balls near `hoops` linked to play.
fn hindsight_replay_steps(
    calibration: &reco_core::calibration::MatchCalibration,
    file: &detections_cache::CacheFile,
    sway: Option<&std::collections::BTreeMap<u64, [f32; 3]>>,
    not_ball: &[hindsight::NotBallMark],
    hoops: Option<&HoopAreas>,
) -> detections_cache::BallSteps {
    let base = panorama_map(calibration);
    let unsway = reco_core::stabilize::Unsway::from_calibration(calibration);
    let map = |f: u64, cam, x, y| {
        base(cam, x, y).map(|(yaw, pitch)| match sway.and_then(|m| m.get(&f)) {
            Some(c) => unsway.apply(yaw, pitch, *c),
            None => (yaw, pitch),
        })
    };
    let mut steps = file.ball_steps(map, BALL_CLASS, BALL_OUTSIDE_CLASS, PLAYER_CLASS, hoops);
    if !not_ball.is_empty() {
        // Each mark in the step's own (sway-corrected) angles; one that
        // can't be placed stays (as nowhere) to keep the marks' indices.
        let nowhere = (f32::NAN, f32::NAN);
        let marks: Vec<(f64, (f32, f32))> = not_ball
            .iter()
            .map(|m| {
                let i = steps.steps.partition_point(|s| s.t < m.secs);
                let j = [i.checked_sub(1), Some(i)]
                    .into_iter()
                    .flatten()
                    .filter(|&j| j < steps.steps.len())
                    .min_by(|&a, &b| {
                        (steps.steps[a].t - m.secs)
                            .abs()
                            .total_cmp(&(steps.steps[b].t - m.secs).abs())
                    });
                let pos = j.and_then(|j| map(steps.origin[j].0, m.camera, m.x, m.y));
                (m.secs, pos.unwrap_or(nowhere))
            })
            .collect();
        let n = hindsight::reject_tracks(&mut steps.steps, &marks);
        log::info!(
            "Autocam: {} \"not the ball\" marks leave out {n} ball detections",
            not_ball.len()
        );
    }
    if hoops.is_some() {
        let n = hindsight::link_hoop_balls(&mut steps.steps, &hindsight::BallPathConfig::default());
        log::info!("Autocam: {n} ball detections near the hoops are connected to play");
    }
    steps
}

/// Map a camera point (normalized) to panorama (yaw, pitch) radians with
/// the target's calibration.
fn panorama_map(
    calibration: &reco_core::calibration::MatchCalibration,
) -> impl Fn(CameraId, f32, f32) -> Option<(f32, f32)> + use<> {
    let calibration = calibration.clone();
    let aspect = calibration.left.width as f32 / calibration.left.height.max(1) as f32;
    let scene = reco_core::render::scene::SceneGeometry::from_layout_with_aspect(
        &calibration.layout,
        aspect,
    );
    move |camera, x, y| {
        reco_core::projection::camera_to_panorama(camera, x, y, &calibration, &scene)
            .map(|p| (p.yaw, p.pitch))
    }
}

/// What the planned camera needs: the chosen ball and the players per
/// saved detection step, the goals and the held level pitch.
struct PlanInputs {
    samples: Vec<planner::PlanSample>,
    goals_deg: Vec<f64>,
    level_pitch_rad: f32,
}

/// Lay the hindsight ball path and the players out as planner samples;
/// goals come from the field mask's ends (measured in the frame rendered
/// with true view aspect `aspect`, see [`EndFit`]), the level pitch from the
/// config or the players' median height against the horizon.
fn plan_inputs(
    calibration: &reco_core::calibration::MatchCalibration,
    config: &AutocamConfig,
    planner: &planner::PlannerConfig,
    aspect: f32,
    steps: &detections_cache::BallSteps,
    path: &[Option<usize>],
) -> PlanInputs {
    let level = reco_core::lens::rig_correction::RigLevel::from_calibration(calibration);
    let mut pitches = Vec::new();
    let samples = steps
        .steps
        .iter()
        .zip(path)
        .map(|(st, k)| {
            pitches.extend(st.players.iter().map(|p| level.to_level(p.0, p.1).1));
            planner::PlanSample {
                secs: st.t,
                ball_yaw_deg: k.map(|k| f64::from(st.cands[k].yaw).to_degrees()),
                players_yaw_deg: (!st.players.is_empty()).then(|| {
                    st.players
                        .iter()
                        .map(|p| f64::from(p.0).to_degrees())
                        .collect()
                }),
            }
        })
        .collect();
    let level_pitch_rad = match planner.pitch_deg {
        Some(p) => {
            log::info!("Planned camera: tilt held at {p:.1} deg against the horizon");
            (p as f32).to_radians()
        }
        None if !pitches.is_empty() => {
            pitches.sort_by(f32::total_cmp);
            let bias = crate::panners::FieldPannerConfig::default().pitch_bias;
            let p = pitches[pitches.len() / 2] + bias;
            log::info!(
                "Planned camera: tilt held at {:.1} deg against the horizon \
                 (median player height + {:.1} deg)",
                p.to_degrees(),
                bias.to_degrees()
            );
            p
        }
        None => {
            log::warn!("Planned camera: no players to set the pitch from; using 0 deg");
            0.0
        }
    };
    let times: Vec<f64> = steps.steps.iter().map(|s| s.t).collect();
    let fit = EndFit::new(calibration, aspect, planner, level_pitch_rad);
    let (goals_deg, how) = field_end_yaws(
        calibration,
        config,
        &times,
        planner.goal_inset_deg,
        fit.as_ref(),
    );
    match goals_deg.as_slice() {
        [a, b] => log::info!("Planned camera: field ends (goals) at {a:.0} and {b:.0} deg ({how})"),
        _ => log::info!("Planned camera: no field mask, so no goal-ahead framing"),
    }
    PlanInputs {
        samples,
        goals_deg,
        level_pitch_rad,
    }
}

/// The field ends (degrees) the planner frames toward in "goal ahead" and
/// half-court views, and where they came from (for the log). They come
/// from the field mask in effect over most of `times` (source seconds of
/// the planned steps; empty: the last mask). Goals marked on that mask
/// give the ends, each moved `inset` degrees outward so a goal the frame
/// reaches for sits that far inside its edge; a side without a marked
/// goal uses the mask's outermost corner, as do both without marks. Empty
/// without a mask.
fn field_end_yaws(
    calibration: &reco_core::calibration::MatchCalibration,
    config: &AutocamConfig,
    times: &[f64],
    inset: f64,
    fit: Option<&EndFit>,
) -> (Vec<f64>, String) {
    let mut schedule = field_mask_schedule(config);
    if schedule.is_empty() {
        return (Vec::new(), String::new());
    }
    schedule.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));
    let idx = main_mask(&schedule, times);
    let roi = &schedule[idx].roi;
    let map = panorama_map(calibration);
    // Each point as (the low end, the high end) it makes; NaN for an end
    // it can't make. A point no aim puts on the frame's edge is one by
    // the cameras' feet (nearly under the rig, where its yaw means
    // nothing), not a field end.
    let yaw = |cam: CameraId, x: f64, y: f64| {
        map(cam, x as f32, y as f32).map(|(yaw, pitch)| match fit {
            Some(f) => (
                f.edge_yaw(yaw, pitch, false).unwrap_or(f64::NAN),
                f.edge_yaw(yaw, pitch, true).unwrap_or(f64::NAN),
            ),
            None => {
                let d = f64::from(yaw).to_degrees();
                (d, d)
            }
        })
    };
    let corners: Vec<(f64, f64)> = [(CameraId::Left, &roi.left), (CameraId::Right, &roi.right)]
        .into_iter()
        .flat_map(|(cam, pts)| pts.iter().map(move |p| (cam, p)))
        .filter_map(|(cam, p)| yaw(cam, p[0], p[1]))
        .collect();
    // Hoops hang inside the court's ends, so the corners set the ends.
    let marks: &[_] = if config.hoop_areas { &[] } else { &roi.goals };
    let goals: Vec<(f64, f64)> = marks
        .iter()
        .filter_map(|g| {
            let cam = match g.camera {
                reco_core::calibration::MarkCamera::Left => CameraId::Left,
                reco_core::calibration::MarkCamera::Right => CameraId::Right,
            };
            yaw(cam, g.x, g.y)
        })
        .filter(|g| g.0.is_finite() && g.1.is_finite())
        .collect();
    let from = format!(
        "mask from {:.1} s{}",
        schedule[idx].start_secs,
        if fit.is_some() {
            ", measured in the rendered frame"
        } else {
            ""
        }
    );
    match field_ends(&corners, &goals, inset) {
        Some(((lo, hi), how)) => (vec![lo, hi], format!("{how}, {from}")),
        // Nothing measurable in the frame: the plain panorama yaws.
        None if fit.is_some() => field_end_yaws(calibration, config, times, inset, None),
        None => (Vec::new(), String::new()),
    }
}

/// Measures field points against the frame the planned camera renders.
///
/// The planner works in panorama yaw and takes a frame to span its centre
/// yaw plus and minus a half-width. The rendered frame differs: the rig's
/// tilt and roll and the picture height move points sideways, most of
/// all toward the panorama ends. So a field end is placed where the
/// planner's frame edge must be for the end to be on the rendered edge.
struct EndFit {
    proj: reco_core::render::view_projection::ViewProjector,
    level: reco_core::lens::rig_correction::RigLevel,
    level_pitch: f32,
    fov_deg: f32,
    half_deg: f64,
}

impl EndFit {
    /// For frames of true view aspect `aspect` (the output's, narrowed
    /// by a picture height below 1; see
    /// [`view_aspect`](reco_core::render::pipeline::StitchPipeline::view_aspect)),
    /// held at `level_pitch` (radians against the horizon) and measured
    /// at the widest zoom, where the ends are framed. `None` (and a
    /// warning) when the shape is invalid.
    fn new(
        calibration: &reco_core::calibration::MatchCalibration,
        aspect: f32,
        planner: &planner::PlannerConfig,
        level_pitch: f32,
    ) -> Option<Self> {
        // Sideways, a picture height below 1 is the same as a narrower
        // output at full height (and above 1 changes only the height), so
        // the true view aspect at full height measures x exactly.
        let proj = match reco_core::render::view_projection::ViewProjector::from_calibration(
            calibration,
            aspect,
            1.0,
        ) {
            Ok(p) => p,
            Err(e) => {
                log::warn!("Planned camera: field ends not fitted to the frame: {e}");
                return None;
            }
        };
        Some(Self {
            proj,
            level: reco_core::lens::rig_correction::RigLevel::from_calibration(calibration),
            level_pitch,
            fov_deg: planner.fov_wide_deg as f32,
            half_deg: planner::half_width_from_fov(planner.fov_wide_deg, f64::from(aspect)),
        })
    }

    /// The yaw (degrees) the planner's frame edge must reach for the
    /// panorama direction (`yaw`, `pitch`, radians) to be on the rendered
    /// frame's edge: the high (left on screen) edge when `high`, else the
    /// low (right) one. `None` when no aim puts it there.
    fn edge_yaw(&self, yaw: f32, pitch: f32, high: bool) -> Option<f64> {
        let target = if high { 0.0 } else { 1.0 };
        // Inside the frame, short of the edge, with the camera aimed at
        // `aim` (degrees); behind the view counts as past it.
        let inside = |aim: f64| {
            let a = (aim as f32).to_radians();
            let p = self.level.world_pitch_for_level(a, self.level_pitch);
            self.proj
                .project(a, p, self.fov_deg, yaw, pitch)
                .is_some_and(|(x, _)| if high { x > target } else { x < target })
        };
        // Aiming away from the point moves it toward that edge.
        let away = if high { -1.0 } else { 1.0 };
        let mut near = f64::from(yaw).to_degrees();
        let mut far = near + away * 90.0;
        if !inside(near) || inside(far) {
            return None;
        }
        for _ in 0..40 {
            let mid = 0.5 * (near + far);
            if inside(mid) {
                near = mid;
            } else {
                far = mid;
            }
        }
        // The planner's edge for that aim.
        Some(near - away * self.half_deg)
    }
}

/// Index of the mask (in `schedule`, sorted by start) in effect over the
/// most of `times`, the later on a tie; the last mask without times.
/// `schedule` must not be empty.
fn main_mask(schedule: &[reco_core::calibration::FieldRoiChange], times: &[f64]) -> usize {
    if times.is_empty() {
        return schedule.len() - 1;
    }
    let mut counts = vec![0usize; schedule.len()];
    for &t in times {
        if let Some((i, _)) = reco_core::calibration::active_field_roi(schedule, t) {
            counts[i] += 1;
        }
    }
    (0..schedule.len())
        .max_by_key(|&i| (counts[i], i))
        .unwrap_or(0)
}

/// The field ends (low, high yaw, degrees) from a mask's corners and its
/// marked goals, each given as (the low end, the high end) it makes (see
/// [`EndFit::edge_yaw`]; the same yaw twice without one; NaN for an end a
/// corner can't make, which the other corners then set), and how they
/// were found: two goals give both ends, moved `inset` outward; one goal
/// replaces the nearer corner end; without goals the outermost corners.
/// `None` when there is not enough.
fn field_ends(
    corners: &[(f64, f64)],
    goals: &[(f64, f64)],
    inset: f64,
) -> Option<((f64, f64), &'static str)> {
    let span = |v: &[(f64, f64)]| {
        // `min` and `max` pass over NaN.
        let lo = v.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let hi = v.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        (v.len() >= 2 && lo.is_finite() && hi.is_finite()).then_some((lo, hi))
    };
    let ends = match (span(goals), span(corners), goals) {
        (Some((lo, hi)), _, _) => ((lo - inset, hi + inset), "marked goals"),
        (None, Some((lo, hi)), &[(g_lo, g_hi)]) => (
            if (g_lo + g_hi) * 0.5 - lo < hi - (g_lo + g_hi) * 0.5 {
                (g_lo - inset, hi)
            } else {
                (lo, g_hi + inset)
            },
            "one marked goal and the mask's far corner",
        ),
        (None, Some(c), _) => (c, "the mask's outermost corners"),
        (None, None, _) => return None,
    };
    (ends.0.0 < ends.0.1).then_some(ends)
}

/// The name of [`BALL_OUTSIDE_CLASS`] in the detector's class names.
const BALL_OUTSIDE_NAME: &str = "ball_outside";
/// The name of [`BALL_HOOP_CLASS`] in the detector's class names.
pub(crate) const BALL_HOOP_NAME: &str = "ball_hoop";

/// How detections are tested against the field masks `schedule` (not
/// empty), live or on saved detections. Players count when their feet
/// are on the field (far-side bodies rise above the outline). The ball
/// is tested at its center; outside the field but near it (a high ball,
/// a throw-in) it is kept as [`BALL_OUTSIDE_CLASS`], which the tracker
/// only uses to continue a track. With `hoops`, one near a marked hoop
/// is kept as [`BALL_HOOP_CLASS`].
fn field_mask(
    schedule: Vec<reco_core::calibration::FieldRoiChange>,
    hoops: Option<HoopCircle>,
) -> FieldMask {
    let mask = FieldMask::scheduled(schedule)
        .with_class_anchor(PLAYER_CLASS, RoiAnchor::Feet)
        .with_edge_tolerance(ROI_EDGE_TOLERANCE)
        .with_outside_class(BALL_CLASS, BALL_OUTSIDE_CLASS, OutsideBand::default());
    match hoops {
        Some(circle) => mask.with_hoop_class(BALL_CLASS, BALL_HOOP_CLASS, circle),
        None => mask,
    }
}

/// The circle to keep balls in around marked hoops, when `config` asks
/// for it; `aspect` is the camera frames' width / height.
fn hoop_circle(config: &AutocamConfig, aspect: f64) -> Option<HoopCircle> {
    config.hoop_areas.then(|| HoopCircle::for_aspect(aspect))
}

/// Camera frame width / height of `calibration`.
pub(crate) fn camera_aspect(calibration: &reco_core::calibration::MatchCalibration) -> f64 {
    f64::from(calibration.left.width) / f64::from(calibration.left.height.max(1))
}

/// The hoops `config` follows the ball around, or `None` when that is
/// off or none are marked (with a warning).
pub(crate) fn hoop_areas(config: &AutocamConfig, aspect: f64) -> Option<HoopAreas> {
    let circle = hoop_circle(config, aspect)?;
    let areas = HoopAreas::new(field_mask_schedule(config), circle);
    if areas.is_none() {
        log::warn!(
            "Autocam: following the ball around the hoops is on, but no hoops are marked on \
             the field mask"
        );
    }
    areas
}

/// Make saved detections `file` what an export with `config` (detecting
/// with `want`) would replay: leave out those below its confidence and,
/// for detections saved without field masks, apply its masks. Call only
/// when [`DetectionSettings::replay_mismatch`](detections_cache::DetectionSettings::replay_mismatch)
/// found none.
pub(crate) fn fit_replay(
    file: &mut detections_cache::CacheFile,
    want: &detections_cache::DetectionSettings,
    config: &AutocamConfig,
    aspect: f64,
) {
    if file.header.settings.lacks_hoops(want) {
        log::warn!(
            "Autocam: these detections were saved without the balls around the marked hoops; \
             run the AI again to include them"
        );
    }
    let dropped = file.keep_confident(want.ball_confidence, want.player_confidence);
    if dropped > 0 {
        log::info!(
            "Autocam: {dropped} saved detections are below this export's confidence              (ball {:.2}, players {:.2}) and left out",
            want.ball_confidence,
            want.player_confidence
        );
    }
    if file.header.settings.field_masks != want.field_masks {
        let schedule = field_mask_schedule(config);
        if !schedule.is_empty() {
            let dropped = file.apply_field_mask(
                &field_mask(schedule, hoop_circle(config, aspect)),
                BALL_OUTSIDE_CLASS,
                BALL_OUTSIDE_NAME,
            );
            log::info!(
                "Autocam: saved detections were made without the field mask;                  applied it now ({dropped} outside the field left out)"
            );
        }
        file.header.settings.field_masks = want.field_masks.clone();
        file.header.settings.hoops = want.hoops.clone();
    }
}

fn field_mask_schedule(config: &AutocamConfig) -> Vec<reco_core::calibration::FieldRoiChange> {
    let usable =
        |roi: &reco_core::calibration::FieldRoi| roi.left.len() >= 3 || roi.right.len() >= 3;
    if !config.field_roi_changes.is_empty() {
        let mut changes = config.field_roi_changes.clone();
        changes.retain(|c| c.start_secs.is_finite());
        if changes.iter().any(|c| usable(&c.roi)) {
            return changes;
        }
        return Vec::new();
    }
    config
        .field_roi
        .as_ref()
        .filter(|roi| usable(roi))
        .map(|roi| {
            vec![reco_core::calibration::FieldRoiChange {
                start_secs: 0.0,
                roi: roi.clone(),
            }]
        })
        .unwrap_or_default()
}

/// Check a confidence threshold at the API boundary.
fn validate_confidence(name: &str, value: f32) -> Result<(), Box<dyn std::error::Error>> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(format!("{name} confidence must be between 0 and 1, got {value}").into())
    }
}

/// Set up the autocam pipeline (detection + tracking + panning) on a stitch session.
///
/// Infers input dimensions, GPU capabilities, and fps from the session and
/// source. Returns `true` if detection was successfully activated, `false`
/// if no detector backend is available (the session remains usable without
/// autocam).
///
/// Detections are presented to the trackers through a
/// [`ClassRoleDetector`], so a model's own label names (`"sports ball"`,
/// `"player"`, ...) and the optional second model don't matter past this
/// point.
#[cfg_attr(
    not(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn")),
    allow(unused_variables, unreachable_code)
)]
pub fn setup_autocam(
    target: &mut impl reco_core::detect::DetectionTarget,
    config: &AutocamConfig,
    fps: f32,
    source_is_gpu_resident: bool,
) -> Result<bool, Box<dyn std::error::Error>> {
    let tracking_mode = config.tracking_mode;
    if tracking_mode != TrackingMode::Sweep {
        validate_model_path(&config.model_path)?;
    }
    let ball_conf = config
        .ball_confidence
        .unwrap_or_else(|| default_ball_confidence(tracking_mode));
    validate_confidence("Ball", ball_conf)?;
    validate_confidence("Player", config.player_confidence)?;
    // Players matter only in field mode; ball mode follows the ball alone.
    let wants_players = tracking_mode == TrackingMode::Field;
    let player_model = config
        .player_model_path
        .as_deref()
        .filter(|p| wants_players && !p.as_os_str().is_empty());
    if let Some(p) = player_model {
        validate_model_path(p)?;
    }
    if let Some(p) = config
        .ball_crop_model_path
        .as_deref()
        .filter(|p| tracking_mode != TrackingMode::Sweep && !p.as_os_str().is_empty())
    {
        validate_model_path(p)?;
    }

    #[cfg(not(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn")))]
    {
        let _ = (target, config, fps);
        log::warn!(
            "Autocam: no detector backend compiled in (enable ort, tensorrt-native, or ncnn). \
             Session will run without AI camera control."
        );
        return Ok(false);
    }

    let (input_width, input_height) = target.pipeline().source_info();
    let opts = BuildOptions {
        input_width,
        input_height,
        use_zero_copy: source_is_gpu_resident,
        is_10bit: config.is_10bit,
    };
    let detection_interval = config.detection_interval.max(1);
    let player_conf = config.player_confidence;

    if let Some(planner) = &config.planned_camera {
        planner.validate()?;
        if tracking_mode != TrackingMode::Field {
            return Err("the planned camera needs field tracking".into());
        }
    }
    // Replay saved detections instead of loading and running the models.
    let mut plan: Option<PlanInputs> = None;
    let replay = match config
        .detections
        .as_ref()
        .filter(|c| c.mode == detections_cache::CacheMode::Replay)
    {
        Some(cache) if tracking_mode != TrackingMode::Sweep => {
            let want = detections_cache::DetectionSettings::for_config(config, &cache.videos, fps)?;
            let mut file = detections_cache::CacheFile::read(&cache.path).map_err(|e| {
                format!("can't read saved detections {}: {e}", cache.path.display())
            })?;
            if let Some(why) = file.header.settings.replay_mismatch(&want) {
                return Err(format!(
                    "saved detections {} don't fit this export: {why}",
                    cache.path.display()
                )
                .into());
            }
            let camera_aspect = camera_aspect(target.pipeline().calibration());
            let hoops = hoop_areas(config, camera_aspect);
            fit_replay(&mut file, &want, config, camera_aspect);
            log::info!(
                "Autocam: replaying saved detections from {} ({} frames) - no models are run",
                cache.path.display(),
                file.frame_count()
            );
            let full_plan = config
                .planned_camera
                .as_ref()
                .filter(|_| config.planned_camera_mode == planner::PlanMode::Full);
            let replay = if let Some(planner) = full_plan {
                let calibration = target.pipeline().calibration().clone();
                let (replay, steps, path) = hindsight_replay(
                    &calibration,
                    file,
                    config.sway_corrections.as_deref(),
                    &config.not_ball,
                    hoops.as_ref(),
                );
                let aspect = target.pipeline().view_aspect_ratio();
                plan = Some(plan_inputs(
                    &calibration,
                    config,
                    planner,
                    aspect,
                    &steps,
                    &path,
                ));
                replay
            } else if config.ball_hindsight {
                hindsight_replay(
                    target.pipeline().calibration(),
                    file,
                    config.sway_corrections.as_deref(),
                    &config.not_ball,
                    hoops.as_ref(),
                )
                .0
            } else {
                detections_cache::Replay::new(file)
            };
            Some(replay)
        }
        _ => None,
    };
    if config.planned_camera.is_some()
        && config.planned_camera_mode == planner::PlanMode::Full
        && plan.is_none()
    {
        return Err("the full planned camera needs saved detections to replay \
                    (save them with one export, then use them in the next), \
                    or use the light mode"
            .into());
    }

    let has_model = !config.model_path.as_os_str().is_empty() && replay.is_none();
    let detector = match player_model {
        _ if !has_model => None,
        Some(player_path) => {
            let ball = build_detector(target, &config.model_path, ball_conf, &opts)?
                .map(|b| with_crop_tracking(target, b, config, ball_conf, &opts, false))
                .transpose()?;
            let players = build_detector(target, player_path, player_conf, &opts)?;
            match (ball, players) {
                (Some(ball), Some(players)) => {
                    let every =
                        effective_player_interval(detection_interval, config.player_interval)
                            / detection_interval;
                    log::info!(
                        "Autocam: two models - ball {} (conf {ball_conf:.2}, every {detection_interval} \
                         frame(s)), players {} (conf {player_conf:.2}, every {} frame(s))",
                        config.model_path.display(),
                        player_path.display(),
                        every * detection_interval
                    );
                    if config.player_interval != every * detection_interval {
                        log::info!(
                            "Autocam: player interval {} rounded up to {} (a multiple of the \
                             ball interval {detection_interval})",
                            config.player_interval,
                            every * detection_interval
                        );
                    }
                    Some(ClassRoleDetector::dual(
                        ball,
                        ball_conf,
                        players,
                        player_conf,
                        every,
                    ))
                }
                (Some(ball), None) => {
                    log::warn!(
                        "Autocam: player model {} could not be loaded; using {} alone",
                        player_path.display(),
                        config.model_path.display()
                    );
                    Some(ClassRoleDetector::single(
                        ball,
                        ball_conf,
                        Some(player_conf),
                    ))
                }
                (None, _) => None,
            }
        }
        None => {
            // One model serves both roles: run it at the lower threshold
            // and let the wrapper apply each role's own.
            let model_conf = if wants_players {
                ball_conf.min(player_conf)
            } else {
                ball_conf
            };
            match build_detector(target, &config.model_path, model_conf, &opts)? {
                Some(d) => {
                    let serves_players =
                        wants_players && d.class_names().is_some_and(class_roles::has_player_class);
                    let d =
                        with_crop_tracking(target, d, config, ball_conf, &opts, serves_players)?;
                    Some(ClassRoleDetector::single(
                        d,
                        ball_conf,
                        wants_players.then_some(player_conf),
                    ))
                }
                None => None,
            }
        }
    };

    let hindsight_active = replay.is_some() && (config.ball_hindsight || plan.is_some());
    let mut has_players = detector
        .as_ref()
        .is_some_and(ClassRoleDetector::has_players);
    let mut detection_active = detector.is_some();
    if let Some(replay) = replay {
        has_players = wants_players && replay.has_players();
        detection_active = true;
        target.set_detector(Box::new(replay));
    } else if let Some(detector) = detector {
        let schedule = field_mask_schedule(config);
        let detector: Box<dyn reco_core::detect::detector::UnifiedDetector> = if schedule.is_empty()
        {
            Box::new(detector)
        } else {
            if schedule.len() > 1 {
                let starts: Vec<String> = schedule
                    .iter()
                    .map(|c| format!("{:.1}s", c.start_secs))
                    .collect();
                log::info!(
                    "Autocam: field ROI filtering enabled, {} masks starting at {}",
                    schedule.len(),
                    starts.join(", ")
                );
            } else {
                log::info!("Autocam: field ROI filtering enabled");
            }
            let hoops = hoop_circle(config, camera_aspect(target.pipeline().calibration()));
            let mut filtered =
                RoiFilteredDetector::with_mask(Box::new(detector), field_mask(schedule, hoops))
                    .with_outside_class(
                        BALL_CLASS,
                        BALL_OUTSIDE_CLASS,
                        BALL_OUTSIDE_NAME,
                        OutsideBand::default(),
                    );
            if hoops.is_some() {
                filtered = filtered.with_class_name(BALL_HOOP_CLASS, BALL_HOOP_NAME);
            }
            Box::new(filtered)
        };
        let detector: Box<dyn reco_core::detect::detector::UnifiedDetector> =
            if config.static_spot_secs > 0.0 {
                log::info!(
                    "Autocam: ignoring ball detections that stay in one place for {:.0}s",
                    config.static_spot_secs
                );
                Box::new(StaticSpotFilter::new(
                    detector,
                    &[BALL_CLASS, BALL_OUTSIDE_CLASS, BALL_HOOP_CLASS],
                    StaticSpotConfig {
                        min_secs: config.static_spot_secs,
                        ..StaticSpotConfig::default()
                    },
                ))
            } else {
                detector
            };
        // Save what the whole stack reports, for later replays.
        let detector: Box<dyn reco_core::detect::detector::UnifiedDetector> = match config
            .detections
            .as_ref()
            .filter(|c| c.mode == detections_cache::CacheMode::Record)
        {
            Some(cache) => {
                match detections_cache::DetectionSettings::for_config(config, &cache.videos, fps) {
                    Ok(settings) => Box::new(detections_cache::Recorder::new(
                        detector,
                        cache.path.clone(),
                        settings,
                    )),
                    Err(e) => {
                        log::warn!("Detection cache: not saving detections ({e})");
                        detector
                    }
                }
            }
            None => detector,
        };
        target.set_detector(detector);
    }

    // Sweep panner doesn't need detection - attach it regardless.
    if tracking_mode == TrackingMode::Sweep {
        log::info!("Tracking mode: sweep (debug, no AI)");
        let panner =
            Box::new(crate::panners::SweepPanner::new(0.8, 10.0).with_zoom(30.0, 90.0, 7.0));
        target.set_panner(panner);
        return Ok(true);
    }

    if detection_active {
        if detection_interval > 1 {
            target.set_detection_interval(detection_interval);
            log::info!("Detection interval: every {detection_interval} frames");
        }

        let ball_id = BALL_CLASS;
        match tracking_mode {
            TrackingMode::Field => {
                // The hindsight path already decided where the ball goes,
                // including restarts far away: no jump limit on top.
                let max_jump = if hindsight_active {
                    std::f32::consts::PI
                } else {
                    0.8
                };
                let ball_tracker = crate::trackers::BallTracker::new(ball_id)
                    .with_max_jump_rad(max_jump)
                    .with_continuation_class(BALL_OUTSIDE_CLASS)
                    .with_coast(BALL_HOLD_SECS, BALL_HOLD_GATE_GROWTH, fps)
                    .with_outside_start(OUTSIDE_START_SECS, OUTSIDE_START_CONF, fps);
                target.set_ball_tracker(Box::new(ball_tracker));

                // Attach the player provider only when a model actually
                // provides players. With a ball-only model there are no
                // players to cluster, so the panner runs on the ball alone.
                if has_players {
                    target.set_player_tracker(Box::new(crate::trackers::ClassProvider::new(
                        PLAYER_CLASS,
                    )));
                    log::info!(
                        "Tracking mode: field with player cluster (ball conf {ball_conf:.2}, \
                         player conf {player_conf:.2})"
                    );
                } else {
                    log::info!(
                        "Tracking mode: field, but no model provides players - the panner \
                         will follow the ball alone"
                    );
                }

                let fp_config = config.field_panner_config.clone().unwrap_or(
                    crate::panners::FieldPannerConfig {
                        ball_weight: 0.20,
                        ..Default::default()
                    },
                );
                log::info!(
                    "FieldPanner: framing={:?}, confidence_weighted={}, lock_pitch={}",
                    fp_config.framing,
                    fp_config.confidence_weighted,
                    fp_config.lock_pitch,
                );
                if let (Some(planner), planner::PlanMode::Light) =
                    (&config.planned_camera, config.planned_camera_mode)
                {
                    // The tilt is only known up front when set; otherwise
                    // the ends are the mask's panorama yaws.
                    let fit = planner.pitch_deg.and_then(|p| {
                        EndFit::new(
                            target.pipeline().calibration(),
                            target.pipeline().view_aspect_ratio(),
                            planner,
                            (p as f32).to_radians(),
                        )
                    });
                    let (goals, _) = field_end_yaws(
                        target.pipeline().calibration(),
                        config,
                        &[],
                        planner.goal_inset_deg,
                        fit.as_ref(),
                    );
                    log::info!(
                        "Tracking mode: planned camera, light (re-planned every {:.1} s over \
                         the lookahead; goals {})",
                        planner.replan_secs,
                        if goals.is_empty() {
                            "off".to_string()
                        } else {
                            format!("at {:.0} and {:.0} deg", goals[0], goals[1])
                        }
                    );
                    target.set_panner(Box::new(crate::panners::LivePlannedPanner::new(
                        fps,
                        goals,
                        planner.clone(),
                    )));
                } else if let (Some(inputs), Some(planner)) = (plan, &config.planned_camera) {
                    log::info!(
                        "Tracking mode: planned camera ({} detection steps; planned on the \
                         first frame)",
                        inputs.samples.len()
                    );
                    target.set_panner(Box::new(crate::panners::PlannedPanner::new(
                        inputs.samples,
                        inputs.goals_deg,
                        inputs.level_pitch_rad,
                        planner.clone(),
                    )));
                } else {
                    let field_panner = crate::panners::FieldPanner::with_config(fps, fp_config);
                    target.set_panner(Box::new(field_panner));
                }
            }
            TrackingMode::Ball => {
                let ball_tracker = crate::trackers::BallTracker::new(ball_id)
                    .with_max_jump_rad(0.5)
                    .with_continuation_class(BALL_OUTSIDE_CLASS)
                    .with_coast(BALL_HOLD_SECS, BALL_HOLD_GATE_GROWTH, fps)
                    .with_outside_start(OUTSIDE_START_SECS, OUTSIDE_START_CONF, fps);
                // No player provider - ball-only mode, even if the model
                // has a player class (the user asked to track the ball).
                target.set_ball_tracker(Box::new(ball_tracker));

                // No player provider means no cluster, so the ball must
                // drive the frame fully: force ball_weight=1.0 even when a
                // config is supplied (there is nothing to blend against).
                // Owning this here is what lets consumers pass a panner
                // config without re-deriving the mode default themselves.
                // All other tuning (dead-zone / reactivity / lead / fov)
                // still comes from the supplied override.
                let mut fp_config = config.field_panner_config.clone().unwrap_or_default();
                fp_config.ball_weight = 1.0;
                let panner = crate::panners::FieldPanner::with_config(fps, fp_config);

                log::info!(
                    "Tracking mode: ball-only (BallTracker + FieldPanner, ball conf {ball_conf:.2})"
                );
                target.set_panner(Box::new(panner));
            }
            TrackingMode::Sweep => unreachable!("handled before detection block"),
        }
    }

    Ok(detection_active)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_ends_prefer_marked_goals() {
        let same = |v: &[f64]| v.iter().map(|&y| (y, y)).collect::<Vec<_>>();
        // Skewed view: the far corner is well past the goal.
        let corners = same(&[-80.0, -40.0, 30.0, 70.0]);
        assert_eq!(
            field_ends(&corners, &[], 10.0),
            Some(((-80.0, 70.0), "the mask's outermost corners"))
        );
        assert_eq!(
            field_ends(&corners, &same(&[-62.0, 60.0]), 10.0),
            Some(((-72.0, 70.0), "marked goals"))
        );
        // One goal: it replaces the nearer end only.
        assert_eq!(
            field_ends(&corners, &same(&[-62.0]), 10.0).unwrap().0,
            (-72.0, 70.0)
        );
        assert_eq!(
            field_ends(&corners, &same(&[55.0]), 10.0).unwrap().0,
            (-80.0, 65.0)
        );
        assert_eq!(field_ends(&[], &same(&[-62.0]), 10.0), None);
        assert_eq!(
            field_ends(&[], &same(&[-62.0, 60.0]), 0.0).unwrap().0,
            (-62.0, 60.0)
        );
        // Points measured in the frame: the low end takes each point's
        // low-edge yaw, the high end its high-edge yaw.
        let fitted = [(-85.0, -75.0), (60.0, 72.0)];
        assert_eq!(field_ends(&fitted, &[], 0.0).unwrap().0, (-85.0, 72.0));
        // A corner that makes no end (by the cameras' feet) is passed over.
        let nan = f64::NAN;
        let feet = [(-85.0, -75.0), (nan, nan), (60.0, 72.0), (nan, 50.0)];
        assert_eq!(field_ends(&feet, &[], 0.0).unwrap().0, (-85.0, 72.0));
        assert_eq!(field_ends(&[(nan, nan), (nan, nan)], &[], 0.0), None);
    }

    #[test]
    fn main_mask_is_the_one_in_effect_longest() {
        use reco_core::calibration::{FieldRoi, FieldRoiChange};
        let at = |start_secs| FieldRoiChange {
            start_secs,
            roi: FieldRoi::default(),
        };
        // Re-drawn twice in the first half minute, then left alone.
        let schedule = [at(1.0), at(28.0), at(31.7)];
        let times: Vec<f64> = (0..3000).map(f64::from).collect();
        assert_eq!(main_mask(&schedule, &times), 2);
        assert_eq!(main_mask(&schedule, &times[..20]), 0);
        assert_eq!(main_mask(&schedule, &[]), 2, "no times: the last");
    }

    #[test]
    fn model_path_validation_accepts_files_and_directories() {
        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(validate_model_path(crate_dir).is_ok());
        assert!(validate_model_path(&crate_dir.join("Cargo.toml")).is_ok());
    }

    #[test]
    fn model_path_validation_rejects_empty_and_missing_paths() {
        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let missing = crate_dir.join("model-that-does-not-exist.onnx");
        assert_eq!(
            validate_model_path(&missing).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        assert_eq!(
            validate_model_path(Path::new("")).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
    }
}
