//! Reco CLI — panoramic video stitching from the command line.
//!
//! ```text
//! reco stitch left.mp4 right.mp4 --calibration match.json -o output.mp4
//! ```

mod calibrate;
#[cfg(feature = "gstreamer")]
mod camera;
mod helpers;
#[cfg(feature = "libcamera")]
mod libcamera_cmd;
mod preview;
mod stitch;

use clap::{Parser, Subcommand};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Initialize the tracing profiler. Returns a guard that must be held
/// until the end of `main()` — the trace file is written on drop.
#[cfg(feature = "profiling")]
fn init_profiling() -> tracing_chrome::FlushGuard {
    use tracing_subscriber::prelude::*;
    let (chrome_layer, guard) = tracing_chrome::ChromeLayerBuilder::new()
        .file("reco-trace.json")
        .include_args(true)
        .build();
    tracing_subscriber::registry().with(chrome_layer).init();
    eprintln!("Profiling enabled — trace will be written to reco-trace.json");
    guard
}

/// Install the standard tracing subscriber for the non-profiling path.
///
/// Routes legacy `log::*` macro calls from reco-core / reco-io /
/// reco-calibrate into the tracing pipeline so a single structured
/// source of truth carries every event. Reads `RUST_LOG` for level
/// filtering; defaults to `info` if unset.
///
/// M2 migration: replaces the previous `env_logger::init()`.
#[cfg(not(feature = "profiling"))]
fn init_tracing() {
    use tracing_subscriber::{EnvFilter, fmt, prelude::*};

    // Bridge legacy `log::*` calls into tracing. Ignores "already set"
    // errors so tests that construct multiple CLIs don't panic.
    let _ = tracing_log::LogTracer::init();

    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,ort::logging=warn"));
    let fmt_layer = fmt::layer().with_target(true).with_level(true);

    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(fmt_layer)
        .try_init();
}

#[cfg(target_os = "linux")]
fn quiet_libva_info_by_default() {
    if std::env::var_os("LIBVA_MESSAGING_LEVEL").is_none() {
        // SAFETY: This runs at CLI process startup, before we install the
        // Ctrl-C handler or start decode/encode worker threads. Callers can
        // still opt back into libva info logs by setting the env var.
        unsafe {
            std::env::set_var("LIBVA_MESSAGING_LEVEL", "1");
        }
    }
}

/// Install a panic hook that captures the panic context (location,
/// payload) as a structured `tracing::error!` event before the default
/// hook runs. When a user reports a bug post-deployment with a log
/// file, the panic context is immediately searchable alongside regular
/// log lines.
///
/// M2 addition: required for the post-deployment diagnostic story the
/// user flagged during the plan iteration on 2026-04-18.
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

#[derive(Parser)]
#[command(
    name = "reco",
    version,
    about = "GPU-accelerated panoramic video stitching",
    long_about = "Reco stitches two camera feeds into a seamless panoramic sports view.\n\
                  Designed for sports filming with open-source hardware flexibility."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
// CLI subcommand variants are inherently size-imbalanced (Stitch carries
// many optional args); boxing individual fields would only obscure the
// flag mapping. The enum is constructed once at startup, so the size gap
// is irrelevant.
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Stitch two video files into a panoramic output.
    Stitch {
        /// Path to the left camera video file.
        left: String,

        /// Path to the right camera video file.
        right: String,

        /// Path to the calibration JSON file (v1-compatible match format).
        #[arg(short, long)]
        calibration: String,

        /// Output file path.
        #[arg(short, long, default_value = "output.mp4")]
        output: String,

        /// Output width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,

        /// Output height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,

        /// Start processing at this time offset (seconds).
        #[arg(long)]
        start_time: Option<f64>,

        /// Stop processing at this time offset (seconds).
        #[arg(long)]
        end_time: Option<f64>,

        /// Keep only this part of the input: START-END, each as seconds,
        /// m:ss or h:mm:ss (e.g. --keep 5:00-47:30). Repeat to keep several
        /// parts back to back and cut the downtime between them (half-time,
        /// stoppages). Parts must be in order and not overlap. Video and
        /// audio are cut together.
        #[arg(long = "keep", value_name = "START-END", conflicts_with_all = ["start_time", "end_time"])]
        keep: Vec<reco_io::TimeRange>,

        /// Hard cap on the number of output frames.
        #[arg(long)]
        max_frames: Option<u64>,

        /// Force a specific encoder (e.g., h264_nvenc, hevc_nvenc, libx264). Auto-detects by default.
        #[arg(long)]
        encoder: Option<String>,

        /// Output codec: h264, hevc, av1. Default: h264.
        #[arg(long, default_value = "h264")]
        codec: String,

        /// Quality preset: fast, balanced, high.
        #[arg(long, default_value = "balanced")]
        quality: String,

        /// Seam blend width (0.0–1.0). Controls how much the two camera views
        /// are blended at the seam. 0 = hard edge, 0.15 = smooth transition.
        #[arg(long, default_value_t = 0.15, value_parser = parse_blend)]
        blend: f32,

        /// Frame offset for temporal sync between cameras.
        /// Positive: skip N right frames (right started first).
        /// Negative: skip N left frames (left started first).
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        sync_offset: i64,

        /// Path to a YOLO ONNX model for ball detection and auto-panning.
        /// When provided, enables automatic camera direction that follows the ball.
        #[arg(long)]
        model: Option<String>,

        /// Run detection every N frames (default: 1 = every frame).
        /// Higher values reduce detection overhead. The director uses
        /// the last known detections on skipped frames.
        #[arg(long, default_value_t = 1)]
        detection_interval: u64,

        #[command(flatten)]
        detection: DetectionArgs,

        /// Lookahead buffer in seconds. Decodes N frames ahead so the
        /// panner can lead the play and the loop can centered-smooth the
        /// pose lag-free. The validated dead-zone/reactivity defaults
        /// assume this is on, so it defaults to 1.5. Only engages with AI
        /// tracking (needs --model, non-sweep); ignored for a plain
        /// stitch. Held in a VRAM pool, not the decode slots. 0 = off.
        #[arg(long, default_value_t = 1.5)]
        lookahead: f64,

        /// Tracking mode: "field" (ball + players, default), "ball"
        /// (ball only), "sweep" (no AI, debug pan). field is robust with
        /// COCO models; ball-only follows the weak COCO ball alone.
        #[arg(long, default_value = "field")]
        tracking: String,

        /// Encoder quality on a 0-100 scale (higher = better). Overrides the
        /// quality preset with a precise value. Converted per encoder:
        /// CRF-style encoders map to `crf = 40 - (quality/100)*28`,
        /// VideoToolbox passes through as `global_quality`. Examples:
        /// 80 = high quality, 65 = balanced, 50 = smaller files.
        #[arg(long = "quality-value")]
        quality_value: Option<u8>,

        /// Override encoder preset (e.g. ultrafast, veryfast, fast for x264; p1-p7 for NVENC).
        #[arg(long)]
        preset: Option<String>,

        /// Output container format. One of: `mp4` (default,
        /// finalized at close), `fmp4` (fragmented MP4, readable
        /// mid-write), `mkv` (Matroska, crash-safe + streamable).
        /// Pick `mkv` or `fmp4` if you plan to tee the output to
        /// RTMP via a second ffmpeg with `-c copy` while the
        /// stitch is still running.
        #[arg(long)]
        container: Option<String>,

        /// Record pre-stitch source frames to this path as a
        /// stacked-video file for later replay or cloud upload.
        /// Requires building with `--features replay`.
        #[arg(long)]
        replay: Option<String>,

        /// Downscale replay tiles to `WIDTHxHEIGHT` (e.g.
        /// `1280x720`, `854x480`). Reduces replay file size and
        /// CPU encode cost (libx264 at 1080p stacked crawls on
        /// ARM / Jetson). GPU pack path only: CPU-resident
        /// sources log a warn and record at source dims. Width
        /// must be divisible by 4; height must be even. Requires
        /// `--replay`.
        #[arg(long, value_parser = parse_wxh)]
        replay_scale: Option<(u32, u32)>,

        /// Continue without tracking if detection cannot run (e.g.
        /// zero-copy mode without TensorRT). By default the CLI
        /// errors out when --model is given but detection fails to
        /// initialize, since silent fallback hides a broken setup.
        #[arg(long, default_value_t = false)]
        allow_no_tracking: bool,

        /// Force CPU video decode instead of GPU zero-copy (NVDEC).
        /// Needed when AI tracking uses ORT CPU detection without
        /// TensorRT. Slower but lets the detector see the frames.
        #[arg(long, default_value_t = false)]
        no_zero_copy: bool,

        /// Video decoder: `standard` (default) or `qsv` (Intel Quick
        /// Sync to system memory, Windows; often faster on Intel laptops,
        /// falls back to standard when QSV can't decode the input).
        #[arg(long, default_value = "standard", value_parser = ["standard", "qsv"])]
        decode: String,

        /// Record pipeline events (detections, filter decisions, pan
        /// decisions) to a JSONL file for offline analysis.
        #[arg(long)]
        events: Option<String>,

        /// Precomputed trajectory CSV (frame,yaw,pitch,fov). Overrides
        /// AI tracking with poses read from the file.
        #[arg(long)]
        trajectory: Option<String>,

        /// Cancel tripod sway (wind wobble): measured from static
        /// background above the far edge of the field mask (--field-masks
        /// or the calibration's), applied to the view and to detections.
        /// Needs CPU-decoded frames (e.g. with --no-zero-copy).
        #[arg(long)]
        stabilize: bool,

        /// With --stabilize: a sway file (e.g. next to the left video) to
        /// reuse. When it was made for these videos, calibration and field
        /// mask and covers the export, the saved sway is replayed instead
        /// of measured; otherwise it is measured and saved there. A
        /// two-pass planned camera also uses it to correct saved
        /// detections.
        #[arg(long, requires = "stabilize")]
        sway_file: Option<String>,

        /// FieldPanner tuning as a JSON file (field mode). Only the keys
        /// present override the base, e.g. {"framing":"frame_all",
        /// "dead_zone_rad":0.087}. Overlays on --panner-preset if both set.
        #[arg(long = "panner-config")]
        panner_config: Option<String>,

        /// Named panner preset: broadcast (default), action, frame_all, ball_led, ball_framed.
        #[arg(long = "panner-preset")]
        panner_preset: Option<String>,

        /// Field masks that change during the video (e.g. the camera was
        /// moved at half-time), replacing the calibration's field_roi.
        /// A JSON list of {"start_secs", "left", "right"} entries, or a
        /// GUI `<left video>_edit.json` (its "field_masks" are used).
        /// Times are seconds on the clip timeline.
        #[arg(long = "field-masks")]
        field_masks: Option<String>,

        /// Camera sync per recording, as `reco sync` prints it:
        /// `LEFT_FRAME:OFFSET,...` (frames on the joined left input; an
        /// entry at 0 replaces the base sync offset).
        #[arg(long = "sync-changes", value_parser = parse_sync_changes)]
        sync_changes: Option<SyncChanges>,

        /// Even out the two cameras' brightness and saturation near the
        /// seam. The value is how far from the seam, in degrees, the
        /// correction reaches before fading out (e.g. 20). Off when not set.
        #[arg(long = "seam-match", value_name = "DEGREES")]
        seam_match: Option<f32>,

        /// Overall brightness: added to luma, -0.5 to 0.5 (0 = unchanged,
        /// 0.05 = 5% of full white brighter).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        brightness: f32,

        /// Overall contrast around mid-grey, 0 to 3 (1 = unchanged).
        #[arg(long, default_value_t = 1.0)]
        contrast: f32,

        /// Overall saturation, 0 to 3 (1 = unchanged, 0 = black and white).
        #[arg(long, default_value_t = 1.0)]
        saturation: f32,

        /// Picture height relative to width, 0.5 to 2 (1 = unchanged,
        /// 0.9 = people 10% shorter). Zooms in one axis, so the shot gets
        /// slightly tighter.
        #[arg(long, default_value_t = 1.0)]
        vertical_scale: f32,
    },

    /// Open an interactive preview window to debug the stitch.
    Preview {
        /// Path to the left camera video file.
        left: String,

        /// Path to the right camera video file.
        right: String,

        /// Path to the calibration JSON file (v1-compatible match format).
        #[arg(short, long)]
        calibration: String,

        /// Window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,

        /// Window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,

        /// Frame offset to sync left/right videos.
        /// Positive: skip N right frames (right started first).
        /// Negative: skip N left frames (left started first).
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        sync_offset: i64,

        /// Seam blend width (0.0 = hard cut, 0.15 = default smooth blend).
        #[arg(long, default_value_t = 0.15)]
        blend: f32,

        /// Rig tilt in degrees. Rotates the entire scene to compensate for
        /// a tilted camera rig, straightening vertical lines at the edges.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        rig_tilt: f32,
    },

    /// Stitch live camera feeds in real time.
    #[cfg(feature = "gstreamer")]
    Camera {
        /// Left camera device (sensor ID on Jetson, e.g. "0"; device path on Linux, e.g. "/dev/video0").
        #[arg(long)]
        left_device: String,

        /// Right camera device.
        #[arg(long)]
        right_device: String,

        /// Path to the calibration JSON file.
        #[arg(short, long)]
        calibration: String,

        /// Output file path.
        #[arg(short, long)]
        output: String,

        /// Capture width in pixels.
        #[arg(long, default_value_t = 3840)]
        capture_width: u32,

        /// Capture height in pixels.
        #[arg(long, default_value_t = 2160)]
        capture_height: u32,

        /// Capture frame rate.
        #[arg(long, default_value_t = 30)]
        capture_fps: u32,

        /// Output width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,

        /// Output height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,

        /// Force a specific encoder (e.g. "libx264", "h264_nvenc").
        #[arg(long)]
        encoder: Option<String>,

        /// Output codec: h264, hevc, av1.
        #[arg(long, default_value = "h264")]
        codec: String,

        /// Quality preset: fast, balanced, high.
        #[arg(long, default_value = "fast")]
        quality: String,

        /// Seam blend width (0.0-1.0).
        #[arg(long, default_value_t = 0.15, value_parser = parse_blend)]
        blend: f32,

        /// Maximum number of frames to capture.
        #[arg(long)]
        max_frames: Option<u64>,

        /// Stop after this many seconds.
        #[arg(long)]
        end_time: Option<f64>,

        /// Path to a YOLO ONNX model for ball detection and auto-tracking.
        #[arg(long)]
        model: Option<String>,

        /// Detection interval: run detection every N frames (default: 1).
        #[arg(long, default_value_t = 1)]
        detection_interval: u64,

        #[command(flatten)]
        detection: DetectionArgs,

        /// Encoder quality on a 0-100 scale (higher = better). Overrides the
        /// quality preset. See `stitch --help` for the full mapping table.
        #[arg(long = "quality-value")]
        quality_value: Option<u8>,

        /// Override encoder preset (e.g. ultrafast, veryfast, fast for x264; p1-p7 for NVENC).
        #[arg(long)]
        preset: Option<String>,

        /// Output container format. One of: `mp4` (default, needs
        /// close-time finalize), `fmp4` (fragmented MP4, streamable
        /// mid-write), `mkv` (Matroska, crash-safe + streamable).
        /// Use `mkv` for live recording (survives mid-session kills).
        #[arg(long)]
        container: Option<String>,

        /// RTMP stream URL for simultaneous file + stream output.
        /// The encoder writes the same packets to both the local
        /// file and this URL in a single encode pass (zero extra
        /// CPU). A silent audio track is added automatically for
        /// YouTube RTMP compatibility.
        #[arg(long)]
        stream_url: Option<String>,

        /// Tracking mode: `field` (ball + players, default), `ball`
        /// (ball only), `sweep` (no AI, slow pan; no --model needed).
        #[arg(long, default_value = "field")]
        tracking: String,

        /// Disable the constrained-look coverage clamp
        /// (FRICTION A13). When off, the viewport can pan into
        /// black panorama edges — useful for sweeping the full
        /// coverage or debugging the coverage boundary itself.
        #[arg(long, default_value_t = false)]
        unconstrained: bool,

        /// Record pre-stitch source frames to this path as a
        /// stacked-video file. Same M7 replay feature as
        /// `stitch --replay`. Requires `--features replay`.
        #[arg(long)]
        replay: Option<String>,

        /// Downscale replay tiles to `WIDTHxHEIGHT` (e.g.
        /// `1280x720`, `856x480`). GPU pack path only; width
        /// divisible by 4, height even. Requires `--replay`.
        #[arg(long, value_parser = parse_wxh)]
        replay_scale: Option<(u32, u32)>,

        /// Capture raw Bayer via V4L2 direct (bypasses NVIDIA ISP).
        /// Requires a custom camera driver and devices specified as
        /// V4L2 paths (e.g. `/dev/video0`). Runs GPU demosaic +
        /// ISP pipeline on the raw sensor data.
        #[arg(long, default_value_t = false)]
        v4l2_direct: bool,

        /// Sensor exposure time in microseconds (V4L2 direct only).
        /// Lower = darker. Outdoor daylight: 2000-8000. Indoor: 15000-30000.
        #[arg(long, default_value_t = 780)]
        exposure: u32,

        /// Sensor analog gain (V4L2 direct only, 16-357 for IMX477).
        /// Higher = brighter but noisier.
        #[arg(long, default_value_t = 16)]
        sensor_gain: u32,

        /// Run live calibration instead of stitching. Captures frame
        /// pairs from the cameras, runs AKAZE feature matching, and
        /// writes the result to the --calibration path.
        #[arg(long, default_value_t = false)]
        live_calibrate: bool,

        /// Number of frame pairs to sample for live calibration.
        #[arg(long, default_value_t = 8)]
        calibrate_frames: usize,

        /// Left camera lens profile JSON (for calibration).
        /// Falls back to ~/imx477_profile.json if not specified.
        #[arg(long)]
        left_lens_profile: Option<String>,
    },

    /// Stitch live RPi CSI camera feeds via libcamera (rpicam-vid).
    #[cfg(feature = "libcamera")]
    Libcamera {
        /// Left camera index (e.g. 0).
        #[arg(long, default_value_t = 0)]
        left_camera: u32,

        /// Right camera index (e.g. 1).
        #[arg(long, default_value_t = 1)]
        right_camera: u32,

        /// Path to the calibration JSON file.
        #[arg(short, long)]
        calibration: String,

        /// Output file path.
        #[arg(short, long)]
        output: String,

        /// Capture width in pixels.
        #[arg(long, default_value_t = 1920)]
        capture_width: u32,

        /// Capture height in pixels.
        #[arg(long, default_value_t = 1080)]
        capture_height: u32,

        /// Capture frame rate.
        #[arg(long, default_value_t = 30)]
        capture_fps: u32,

        /// Output width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,

        /// Output height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,

        /// Force a specific encoder (e.g. "libx264", "h264_v4l2m2m").
        #[arg(long)]
        encoder: Option<String>,

        /// Output codec: h264, hevc, av1.
        #[arg(long, default_value = "h264")]
        codec: String,

        /// Quality preset: fast, balanced, high.
        #[arg(long, default_value = "fast")]
        quality: String,

        /// Seam blend width (0.0-1.0).
        #[arg(long, default_value_t = 0.15, value_parser = parse_blend)]
        blend: f32,

        /// Maximum number of frames to capture.
        #[arg(long)]
        max_frames: Option<u64>,

        /// Stop after this many seconds.
        #[arg(long)]
        end_time: Option<f64>,

        /// Path to a YOLO model for ball detection and auto-tracking.
        #[arg(long)]
        model: Option<String>,

        /// Detection interval: run detection every N frames (default: 1).
        #[arg(long, default_value_t = 1)]
        detection_interval: u64,

        /// Encoder quality on a 0-100 scale (higher = better). Overrides the
        /// quality preset. See `stitch --help` for the full mapping table.
        #[arg(long = "quality-value")]
        quality_value: Option<u8>,

        /// Override encoder preset (e.g. ultrafast, veryfast, fast for x264).
        #[arg(long)]
        preset: Option<String>,
    },

    /// Calibrate two cameras: detect features and compute placement parameters.
    Calibrate {
        /// Path to the left camera video file.
        left: String,

        /// Path to the right camera video file.
        right: String,

        /// Path to the left camera lens profile JSON.
        /// If omitted, auto-detects from video metadata using the
        /// bundled Gyroflow lens profile database (4200+ profiles).
        #[arg(long)]
        left_profile: Option<String>,

        /// Path to the right camera lens profile JSON.
        /// If omitted, uses the same profile as --left-profile, or
        /// auto-detects from video metadata.
        #[arg(long)]
        right_profile: Option<String>,

        /// How to calibrate:
        /// - features: match AKAZE features and fit the two-plane layout
        ///   (needs lens profiles).
        /// - direct: fit lenses and a shared-viewpoint rig from the image
        ///   overlap itself (upstream Reco's calibrator, no lens profiles).
        ///   Fits on the first frame pair and checks the fit on the others.
        #[arg(long, default_value = "features", value_parser = ["features", "direct"], verbatim_doc_comment)]
        method: String,

        /// Number of frame pairs to sample from the video
        /// (default: 2 for features, 8 for direct).
        #[arg(long)]
        frames: Option<usize>,

        /// Direct method: save a fit its checks could not confirm (after
        /// looking at it). Without this an unconfirmed fit is not saved.
        #[arg(long, default_value_t = false)]
        accept_unconfirmed: bool,

        /// Disable IMU telemetry extraction (sync offset, rig tilt/roll,
        /// rotation seeds). Use when IMU data is unavailable or unreliable.
        #[arg(long, default_value_t = false)]
        no_auto_imu: bool,

        /// Auto-detect sync offset from audio cross-correlation.
        /// Used as fallback when IMU sync fails. Enabled by default;
        /// use --no-auto-sync to disable.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        auto_sync: bool,

        /// Frame offset for temporal sync between cameras.
        /// Positive: right video is ahead by N frames.
        /// Negative: left video is ahead by N frames.
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        sync_offset: i64,

        /// Seconds to skip from the start of the video (e.g. camera setup).
        #[arg(long, default_value_t = 0.0)]
        skip_start: f64,

        /// Seconds to skip from the end of the video (e.g. teardown).
        #[arg(long, default_value_t = 0.0)]
        skip_end: f64,

        /// AKAZE detector threshold. Lower = more features.
        /// Default 0.0001 (sensitive). Try 0.001 for fewer but stronger features.
        #[arg(long, default_value_t = 0.0001)]
        akaze_threshold: f64,

        /// Lowe's ratio test threshold. Higher = more matches pass.
        /// Default 0.75. Try 0.6 for stricter matching.
        #[arg(long, default_value_t = 0.75)]
        lowe_ratio: f64,

        /// Detection region x threshold (fraction). Left detects in [x, 1.0],
        /// right in [0.0, 1-x]. Lower = wider detection. Default 0.5.
        #[arg(long, default_value_t = 0.5)]
        detect_x: f64,

        /// Detection region y minimum (fraction). Skip top N% of image.
        /// Default 0.25 (skip top 25% to avoid sky and undistortion edges).
        #[arg(long, default_value_t = 0.25)]
        detect_y_min: f64,

        /// Detection region y maximum (fraction). Skip bottom N% of image.
        /// Default 0.85 (skip bottom 15% to avoid ground and undistortion edges).
        #[arg(long, default_value_t = 0.85)]
        detect_y_max: f64,

        /// Lock cam_d = half_offset (0.5 * (1 - intersect)).
        /// Reduces optimization to 4 parameters.
        #[arg(long, default_value_t = false)]
        lock_cam_d: bool,

        /// Lock z_rx = 0 (z-plane stays static, only translates).
        /// Reduces optimization by 1 parameter.
        #[arg(long, default_value_t = false)]
        lock_z_rx: bool,

        /// Drop the worst N% of points during optimization (0.0-1.0).
        /// E.g. 0.3 = ignore worst 30%. Makes optimizer robust to outliers.
        #[arg(long, default_value_t = 0.3)]
        trim: f64,

        /// Seam proximity weighting sigma. Lower = focus more on seam center.
        /// Default 0.08. Try 0.12 for wider weighting.
        #[arg(long, default_value_t = 0.08)]
        seam_sigma: f64,

        /// Directory to write debug data (keypoints, matches as JSON + images).
        #[arg(long)]
        debug_dir: Option<String>,

        /// Output calibration JSON file path.
        #[arg(short, long, default_value = "match.json")]
        output: String,
    },

    /// Display information about the GPU and system capabilities.
    Info,

    /// Measure the cameras' sync for each recording of a match (each
    /// restart of the cameras) from sound and rig sway. Prints the sync
    /// offset per recording and a --sync-changes value for `stitch`.
    Sync {
        /// Left video(s); separate chained segments with ';'.
        left: String,
        /// Right video(s); separate chained segments with ';'.
        right: String,
        /// Field masks (a JSON list or a GUI `_edit.json`): the sway is
        /// watched in the background above the far touchline.
        #[arg(long = "field-masks")]
        field_masks: Option<String>,
        /// Calibration whose field_roi to use when no field masks are given.
        #[arg(short = 'c', long)]
        calibration: Option<String>,
    },

    /// Query a connected GoPro camera via USB or WiFi.
    #[cfg(feature = "gopro")]
    Gopro {
        /// GoPro serial number suffix (last 3 digits) for USB connection.
        /// Omit to use WiFi AP mode (10.5.5.9).
        #[arg(long)]
        serial: Option<String>,

        /// Connect via a custom URL instead of the default USB/WiFi address.
        #[arg(long)]
        url: Option<String>,

        /// Start recording on the camera.
        #[arg(long)]
        start: bool,

        /// Stop recording on the camera.
        #[arg(long)]
        stop: bool,

        /// Apply the sports stereo preset (disables HyperSmooth + horizon leveling).
        #[arg(long)]
        sports_preset: bool,
    },
}

/// AI detection options shared by `stitch` and `camera`: an optional
/// second model for players and a confidence threshold per class.
#[derive(clap::Args, Debug, Clone)]
pub(crate) struct DetectionArgs {
    /// Separate model for players (person class), used together with
    /// --model in field tracking: --model then only finds the ball.
    /// Both models run on the same backend. Ignored in ball/sweep mode.
    #[arg(long)]
    pub player_model: Option<String>,

    /// Small ball model (typically 640 input) for crop tracking: while
    /// the ball is tracked it runs on a native-resolution crop around it,
    /// and --model searches the whole frame only to find the ball and on
    /// periodic checks. Needs CPU decoding and a --model that finds only
    /// the ball (use --player-model in field mode).
    #[arg(long)]
    pub ball_crop_model: Option<String>,

    /// Run the player model every N frames. Rounded up to a multiple of
    /// --detection-interval (the ball model's). Only used with
    /// --player-model.
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u64).range(1..))]
    pub player_interval: u64,

    /// Minimum confidence (0-1) for ball detections. Default: 0.10 in
    /// field mode, 0.25 in ball mode.
    #[arg(long, value_parser = parse_confidence)]
    pub ball_conf: Option<f32>,

    /// Minimum confidence (0-1) for player detections, from --player-model
    /// or from --model's person/player class.
    #[arg(long, default_value_t = 0.40, value_parser = parse_confidence)]
    pub player_conf: f32,

    /// Ignore ball detections that stay at one place for this many
    /// seconds (cones, spare balls, logos). 0 disables.
    #[arg(long, default_value_t = 20.0, value_parser = parse_secs)]
    pub static_ball_secs: f64,

    /// Save what the detectors report to this file (added to it when it
    /// already holds detections made with the same models and settings),
    /// so later exports can skip the AI with --use-detections.
    #[arg(long, conflicts_with = "use_detections")]
    pub save_detections: Option<String>,

    /// Use detections saved with --save-detections instead of running the
    /// models. Refused when the file was made with other videos, models,
    /// confidences, intervals or field masks.
    #[arg(long)]
    pub use_detections: Option<String>,

    /// With --use-detections: choose the ball's path over the whole saved
    /// run in hindsight instead of frame by frame.
    #[arg(long, requires = "use_detections")]
    pub ball_hindsight: bool,

    /// Plan the camera path (pan and zoom, as little motion as keeps the
    /// play in view) instead of the live panner. `full` (the default):
    /// plan the whole run from --use-detections, the ball chosen in
    /// hindsight. `light`: plan during the export over the --lookahead
    /// buffer (use several seconds, ~10 s comes close to full). Zoom range
    /// and pan speed come from the panner preset/config.
    #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "full")]
    pub planned_camera: Option<PlannedCameraMode>,

    /// Camera tilt for --planned-camera, degrees against the horizon
    /// (held level as the camera pans). Default: from the players'
    /// height in the picture.
    #[arg(long, requires = "planned_camera", allow_hyphen_values = true)]
    pub plan_pitch: Option<f64>,

    /// JSON file with planner settings for --planned-camera (any fields
    /// of reco_autocam::planner::PlannerConfig; the rest keep defaults).
    #[arg(long, requires = "planned_camera")]
    pub plan_config: Option<String>,
}

/// How --planned-camera plans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum PlannedCameraMode {
    /// Whole run from saved detections (two passes).
    Full,
    /// During the export over the lookahead buffer (one pass).
    Light,
}

impl DetectionArgs {
    /// The planner settings and mode for --planned-camera, or `None`
    /// without it:
    /// zoom range and pan speed from `panner` (the field panner preset or
    /// config), then --plan-config, then --plan-pitch.
    #[cfg(feature = "autocam")]
    pub fn planner_config(
        &self,
        panner: Option<&reco_autocam::panners::FieldPannerConfig>,
    ) -> anyhow::Result<
        Option<(
            reco_autocam::planner::PlannerConfig,
            reco_autocam::planner::PlanMode,
        )>,
    > {
        let Some(mode) = self.planned_camera else {
            return Ok(None);
        };
        let mode = match mode {
            PlannedCameraMode::Full => reco_autocam::planner::PlanMode::Full,
            PlannedCameraMode::Light => reco_autocam::planner::PlanMode::Light,
        };
        let mut cfg = reco_autocam::planner::PlannerConfig::default();
        let base = panner.cloned().unwrap_or_default();
        cfg.fov_tight_deg = f64::from(base.fov_tight);
        cfg.fov_wide_deg = f64::from(base.fov_wide);
        cfg.max_pan_speed_deg_s = f64::from(base.max_velocity_rad_per_sec).to_degrees();
        if let Some(p) = &self.plan_config {
            let text = std::fs::read_to_string(p)
                .map_err(|e| anyhow::anyhow!("reading planner config {p}: {e}"))?;
            let mut v = serde_json::to_value(&cfg).expect("planner config serializes");
            let over: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| anyhow::anyhow!("parsing planner config {p}: {e}"))?;
            if let (Some(bm), serde_json::Value::Object(om)) = (v.as_object_mut(), over) {
                bm.extend(om);
            }
            cfg = serde_json::from_value(v)
                .map_err(|e| anyhow::anyhow!("applying planner config {p}: {e}"))?;
        }
        if let Some(p) = self.plan_pitch {
            cfg.pitch_deg = Some(p);
        }
        cfg.validate().map_err(|e| anyhow::anyhow!(e))?;
        Ok(Some((cfg, mode)))
    }

    /// Apply these options to an autocam config.
    #[cfg(feature = "autocam")]
    /// `videos` (left, right) go into a detection cache's settings.
    pub fn apply(
        &self,
        config: reco_autocam::AutocamConfig,
        videos: &[std::path::PathBuf],
    ) -> reco_autocam::AutocamConfig {
        use reco_autocam::detections_cache::{CacheMode, DetectionCache};
        let cache = |mode, path: &String| DetectionCache {
            mode,
            path: path.into(),
            videos: videos.to_vec(),
        };
        let mut config = config;
        config.ball_hindsight = self.ball_hindsight;
        let config = match (&self.save_detections, &self.use_detections) {
            (Some(p), _) => config.with_detections(cache(CacheMode::Record, p)),
            (None, Some(p)) => config.with_detections(cache(CacheMode::Replay, p)),
            (None, None) => config,
        };
        let config = config
            .with_player_interval(self.player_interval)
            .with_ball_confidence(self.ball_conf)
            .with_player_confidence(self.player_conf)
            .with_static_spot_secs(self.static_ball_secs);
        let config = match &self.ball_crop_model {
            Some(p) => config.with_ball_crop_model(p),
            None => config,
        };
        match &self.player_model {
            Some(p) => config.with_player_model(p),
            None => config,
        }
    }
}

/// Parse a detection confidence in `0.0..=1.0`.
fn parse_confidence(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("{e}"))?;
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{v} is not in 0.0..=1.0"))
    }
}

/// Parse a non-negative number of seconds.
fn parse_secs(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|e| format!("{e}"))?;
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(format!("{v} is not a time >= 0"))
    }
}

/// Parse and validate blend width to [0.0, 1.0].
fn parse_blend(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("{e}"))?;
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{v} is not in 0.0..=1.0"))
    }
}

/// Parse a `WIDTHxHEIGHT` string (e.g. `1280x720`, `854x480`) into
/// `(u32, u32)`. Used by `--replay-scale`. Validates YUV420P
/// alignment: width divisible by 4, height even.
fn parse_wxh(s: &str) -> Result<(u32, u32), String> {
    let (w, h) = s
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("expected WIDTHxHEIGHT, got {s:?}"))?;
    let w: u32 = w.parse().map_err(|e| format!("invalid width {w:?}: {e}"))?;
    let h: u32 = h
        .parse()
        .map_err(|e| format!("invalid height {h:?}: {e}"))?;
    if w == 0 || h == 0 {
        return Err(format!("dimensions must be > 0, got {w}x{h}"));
    }
    if !w.is_multiple_of(4) {
        return Err(format!(
            "width must be divisible by 4 (pack shader packs 4 pixels per u32 write), got {w}"
        ));
    }
    if !h.is_multiple_of(2) {
        return Err(format!(
            "height must be even (YUV420P chroma subsampling), got {h}"
        ));
    }
    Ok((w, h))
}

fn main() -> anyhow::Result<()> {
    #[cfg(target_os = "linux")]
    quiet_libva_info_by_default();

    // When profiling, tracing-subscriber is owned by the chrome layer
    // (one global subscriber per process). Otherwise, install our fmt
    // subscriber + log bridge for normal structured output.
    #[cfg(feature = "profiling")]
    let _profiling_guard = init_profiling();
    #[cfg(not(feature = "profiling"))]
    init_tracing();
    install_panic_hook();

    // Set up Ctrl-C handler so stitch can finalize the output file
    let interrupted = Arc::new(AtomicBool::new(false));
    {
        let interrupted = interrupted.clone();
        ctrlc::set_handler(move || {
            if interrupted.load(Ordering::Relaxed) {
                // Second Ctrl-C — force exit
                std::process::exit(1);
            }
            interrupted.store(true, Ordering::Relaxed);
            eprintln!("\nInterrupted — finishing output file...");
        })
        .expect("set Ctrl-C handler");
    }

    let cli = Cli::parse();

    match cli.command {
        Commands::Stitch {
            left,
            right,
            calibration,
            output,
            width,
            height,
            start_time,
            end_time,
            keep,
            max_frames,
            encoder,
            codec,
            quality,
            blend,
            sync_offset,
            model,
            detection_interval,
            detection,
            lookahead,
            tracking,
            quality_value,
            preset,
            container,
            replay,
            replay_scale,
            allow_no_tracking,
            no_zero_copy,
            decode,
            events,
            trajectory,
            stabilize,
            sway_file,
            panner_config,
            panner_preset,
            field_masks,
            sync_changes,
            seam_match,
            brightness,
            contrast,
            saturation,
            vertical_scale,
        } => stitch::run_stitch(
            stitch::StitchArgs {
                left: &left,
                right: &right,
                calibration: &calibration,
                output: &output,
                width,
                height,
                blend,
                start_time,
                end_time,
                keep,
                max_frames,
                encoder_name: encoder,
                codec: &codec,
                quality: &quality,
                sync_offset,
                model_path: model.as_deref(),
                detection_interval,
                detection: &detection,
                lookahead,
                tracking_mode: &tracking,
                quality_value,
                preset,
                container: container.as_deref(),
                replay_path: replay.as_deref(),
                replay_scale,
                allow_no_tracking,
                no_zero_copy,
                decode: if decode == "qsv" {
                    reco_io::adapters::DecodeChoice::IntelQsv
                } else {
                    reco_io::adapters::DecodeChoice::Standard
                },
                events_path: events.as_deref(),
                trajectory_path: trajectory.as_deref(),
                stabilize,
                sway_file: sway_file.as_deref(),
                panner_config_path: panner_config.as_deref(),
                panner_preset: panner_preset.as_deref(),
                field_masks_path: field_masks.as_deref(),
                sync_changes: sync_changes.map(|c| c.0).unwrap_or_default(),
                seam_match,
                image_adjust: reco_core::render::image_adjust::ImageAdjust {
                    brightness,
                    contrast,
                    saturation,
                },
                vertical_scale,
            },
            &interrupted,
        ),

        Commands::Preview {
            left,
            right,
            calibration,
            width,
            height,
            sync_offset,
            blend,
            rig_tilt,
        } => {
            const MAX_DIM: u32 = 8192;
            anyhow::ensure!(
                width > 0 && width <= MAX_DIM && height > 0 && height <= MAX_DIM,
                "Preview dimensions {}x{} out of range: width and height must be 1..={MAX_DIM}",
                width,
                height,
            );
            preview::run_preview(
                &preview::PreviewConfig {
                    left_path: &left,
                    right_path: &right,
                    calibration_path: &calibration,
                    width,
                    height,
                    sync_offset,
                    blend_width: blend,
                    rig_tilt_degrees: rig_tilt,
                },
                &interrupted,
            )
        }

        #[cfg(feature = "gstreamer")]
        Commands::Camera {
            left_device,
            right_device,
            calibration,
            output,
            capture_width,
            capture_height,
            capture_fps,
            width,
            height,
            encoder,
            codec,
            quality,
            blend,
            max_frames,
            end_time,
            model,
            detection_interval,
            detection,
            quality_value,
            preset,
            container,
            stream_url,
            tracking,
            unconstrained,
            replay,
            replay_scale,
            v4l2_direct,
            exposure,
            sensor_gain,
            live_calibrate,
            calibrate_frames,
            left_lens_profile,
        } => {
            use reco_io::gstreamer::camera::CameraConfig;

            const MAX_DIM: u32 = 8192;
            anyhow::ensure!(
                width > 0 && width <= MAX_DIM && height > 0 && height <= MAX_DIM,
                "Output dimensions {}x{} out of range: width and height must be 1..={MAX_DIM}",
                width,
                height,
            );

            log::info!("Camera capture: {left_device} + {right_device} -> {output}");

            let cam_config = CameraConfig {
                width: capture_width,
                height: capture_height,
                fps: capture_fps,
                left_device,
                right_device,
            };

            if live_calibrate {
                return camera::run_live_calibrate(
                    cam_config,
                    &calibration,
                    capture_width,
                    capture_height,
                    calibrate_frames,
                    left_lens_profile.as_deref(),
                    None,
                    &interrupted,
                );
            }

            camera::run_camera(
                camera::CameraRunConfig {
                    cam_config,
                    calibration: &calibration,
                    output: &output,
                    width,
                    height,
                    blend,
                    encoder_name: encoder,
                    codec: &codec,
                    quality: &quality,
                    end_time,
                    max_frames,
                    capture_fps,
                    model_path: model.as_deref(),
                    detection_interval,
                    detection: &detection,
                    quality_value,
                    preset,
                    container: container.as_deref(),
                    tracking: &tracking,
                    unconstrained,
                    replay_path: replay.as_deref(),
                    replay_scale,
                    stream_url: stream_url.as_deref(),
                    use_nvmm: !v4l2_direct && helpers::is_tegra() && {
                        #[cfg(target_os = "linux")]
                        {
                            reco_core::nvbuf_transform::is_available()
                        }
                        #[cfg(not(target_os = "linux"))]
                        {
                            false
                        }
                    },
                    v4l2_direct,
                    exposure,
                    sensor_gain,
                },
                &interrupted,
            )
        }

        #[cfg(feature = "libcamera")]
        Commands::Libcamera {
            left_camera,
            right_camera,
            calibration,
            output,
            capture_width,
            capture_height,
            capture_fps,
            width,
            height,
            encoder,
            codec,
            quality,
            blend,
            max_frames,
            end_time,
            model,
            detection_interval,
            quality_value,
            preset,
        } => {
            use reco_io::libcamera::LibcameraConfig;

            const MAX_DIM: u32 = 8192;
            anyhow::ensure!(
                width > 0 && width <= MAX_DIM && height > 0 && height <= MAX_DIM,
                "Output dimensions {}x{} out of range: width and height must be 1..={MAX_DIM}",
                width,
                height,
            );

            log::info!("libcamera capture: cam{left_camera} + cam{right_camera} -> {output}");

            let cam_config = LibcameraConfig {
                width: capture_width,
                height: capture_height,
                fps: capture_fps,
                left_camera,
                right_camera,
            };

            libcamera_cmd::run_libcamera(
                libcamera_cmd::LibcameraRunConfig {
                    cam_config,
                    calibration: &calibration,
                    output: &output,
                    width,
                    height,
                    blend,
                    encoder_name: encoder,
                    codec: &codec,
                    quality: &quality,
                    end_time,
                    max_frames,
                    capture_fps,
                    model_path: model.as_deref(),
                    detection_interval,
                    quality_value,
                    preset,
                },
                &interrupted,
            )
        }

        Commands::Calibrate {
            method,
            accept_unconfirmed,
            left,
            right,
            frames,
            no_auto_imu,
            auto_sync,
            sync_offset,
            skip_start,
            skip_end,
            output,
            ..
        } if method == "direct" => calibrate::run_calibrate_direct(
            &left,
            &right,
            frames.unwrap_or(8),
            no_auto_imu,
            auto_sync,
            sync_offset,
            skip_start,
            skip_end,
            accept_unconfirmed,
            &output,
        ),
        Commands::Calibrate {
            left,
            right,
            left_profile,
            right_profile,
            frames,
            no_auto_imu,
            auto_sync,
            sync_offset,
            skip_start,
            skip_end,
            akaze_threshold,
            lowe_ratio,
            detect_x,
            detect_y_min,
            detect_y_max,
            lock_cam_d,
            lock_z_rx,
            trim,
            seam_sigma,
            debug_dir,
            output,
            ..
        } => calibrate::run_calibrate(
            &left,
            &right,
            left_profile.as_deref(),
            right_profile.as_deref(),
            frames.unwrap_or(2),
            no_auto_imu,
            auto_sync,
            sync_offset,
            skip_start,
            skip_end,
            akaze_threshold,
            lowe_ratio,
            detect_x,
            detect_y_min,
            detect_y_max,
            lock_cam_d,
            lock_z_rx,
            trim,
            seam_sigma,
            debug_dir.as_deref(),
            &output,
        ),

        Commands::Sync {
            left,
            right,
            field_masks,
            calibration,
        } => sync_cmd(
            &left,
            &right,
            field_masks.as_deref(),
            calibration.as_deref(),
        ),

        Commands::Info => {
            let gpu = reco_core::gpu::GpuContext::new_blocking()?;
            println!("GPU: {}", gpu.gpu_name());
            println!("Backend: {}", gpu.backend_name());
            println!("Driver: {}", gpu.driver_info());

            println!("\nH.264 encoders:");
            let encoders = reco_io::ffmpeg::encoder::available_h264_encoders();
            if encoders.is_empty() {
                println!("  (none found)");
            } else {
                for enc in &encoders {
                    let tag = if enc.is_hardware { "HW" } else { "SW" };
                    println!("  {} [{}] — {}", enc.name, tag, enc.description);
                }
            }
            Ok(())
        }
        #[cfg(feature = "gopro")]
        Commands::Gopro {
            serial,
            url,
            start,
            stop,
            sports_preset,
        } => {
            use reco_control::gopro::GoProCamera;

            let cam = if let Some(url) = url {
                GoProCamera::connect_url(&url)?
            } else if let Some(serial) = serial {
                GoProCamera::connect_usb(&serial)?
            } else {
                println!("Trying WiFi AP mode (10.5.5.9)...");
                GoProCamera::connect_wifi()?
            };

            if let Some(info) = cam.info() {
                println!(
                    "Model:    {}",
                    info.model_name.as_deref().unwrap_or("unknown")
                );
                println!(
                    "Firmware: {}",
                    info.firmware_version.as_deref().unwrap_or("unknown")
                );
                println!(
                    "Serial:   {}",
                    info.serial_number.as_deref().unwrap_or("unknown")
                );
                println!("AP SSID:  {}", info.ap_ssid.as_deref().unwrap_or("unknown"));
            }

            let status = cam.status()?;
            println!("\nStatus:");
            if let Some(pct) = status.battery_percent {
                println!("  Battery:   {}%", pct);
            }
            if let Some(enc) = status.encoding {
                println!("  Recording: {}", if enc { "yes" } else { "no" });
            }
            if let Some(hot) = status.overheating {
                println!("  Overheat:  {}", if hot { "YES" } else { "no" });
            }

            if sports_preset {
                println!("\nApplying sports stereo preset...");
                cam.apply_sports_preset(
                    reco_control::gopro::VideoResolution::Res1080p,
                    reco_control::gopro::Fps::Fps30,
                    reco_control::gopro::VideoLens::Linear,
                )?;
                println!("Done.");
            }

            if start {
                cam.start_recording()?;
                println!("Recording started.");
            }

            if stop {
                cam.stop_recording()?;
                println!("Recording stopped.");
            }

            Ok(())
        }
    }
}

/// `reco sync`: measure and print each recording's sync.
fn sync_cmd(
    left: &str,
    right: &str,
    field_masks: Option<&str>,
    calibration: Option<&str>,
) -> anyhow::Result<()> {
    let split = |s: &str| -> Vec<std::path::PathBuf> {
        s.split(';')
            .filter(|p| !p.is_empty())
            .map(std::path::PathBuf::from)
            .collect()
    };
    let roi = match (field_masks, calibration) {
        (Some(p), _) => stitch::load_field_masks(p)?
            .into_iter()
            .next()
            .map(|c| c.roi),
        (None, Some(c)) => {
            reco_core::calibration::MatchCalibration::from_file(std::path::Path::new(c))?.field_roi
        }
        (None, None) => None,
    };
    let bands = reco_calibrate::recording_sync::SyncBands::from_field_roi(roi.as_ref());
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let results = reco_calibrate::recording_sync::measure_recordings(
        &split(left),
        &split(right),
        &bands,
        &mut |f, msg| eprintln!("[{:3.0}%] {msg}", f * 100.0),
        &cancel,
    )
    .map_err(|e| anyhow::anyhow!(e))?;
    let lag = |l: Option<reco_calibrate::stream_sync::LagEstimate>| {
        l.map_or("-".to_string(), |l| {
            format!("{:+.1} (score {:.2})", l.frames, l.score)
        })
    };
    let mut changes = Vec::new();
    for (k, r) in results.iter().enumerate() {
        println!(
            "Recording {} (files {}-{}, left frame {}): sound {}, sway {} -> offset {} ({})",
            k + 1,
            r.recording.files.start + 1,
            r.recording.files.end,
            r.recording.left_frame,
            lag(r.audio),
            lag(r.sway),
            r.offset.map_or("?".into(), |o| format!("{o:+}")),
            r.note
        );
        if let Some(o) = r.offset {
            changes.push(format!("{}:{o}", r.recording.left_frame));
        }
    }
    println!("--sync-changes {}", changes.join(","));
    Ok(())
}

/// `--sync-changes` value: `(left input frame, offset)` pairs.
#[derive(Debug, Clone)]
struct SyncChanges(Vec<(u64, i64)>);

/// Parse `--sync-changes`: `LEFT_FRAME:OFFSET` pairs, comma-separated.
fn parse_sync_changes(s: &str) -> Result<SyncChanges, String> {
    s.split(',')
        .filter(|p| !p.trim().is_empty())
        .map(|p| {
            let (f, o) = p
                .trim()
                .split_once(':')
                .ok_or_else(|| format!("'{p}': expected LEFT_FRAME:OFFSET"))?;
            Ok((
                f.parse().map_err(|e| format!("'{f}': {e}"))?,
                o.parse().map_err(|e| format!("'{o}': {e}"))?,
            ))
        })
        .collect::<Result<Vec<_>, String>>()
        .map(SyncChanges)
}
