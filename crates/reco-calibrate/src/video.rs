//! One-call calibration from video files.
//!
//! Available when the `io` feature is enabled. Wraps the full
//! calibration pipeline with reco-io's FFmpeg-based I/O into a
//! single function call.
//!
//! For live/in-memory calibration (Jetson cameras, mobile streams),
//! use [`calibrate()`](crate::calibrate) directly with pre-extracted
//! frame pairs instead.
//!
//! ```ignore
//! use std::sync::atomic::AtomicBool;
//! use reco_calibrate::video::{calibrate_videos, CalibrateVideosOptions};
//!
//! let interrupted = AtomicBool::new(false);
//! let result = calibrate_videos(
//!     "left.mp4".as_ref(),
//!     "right.mp4".as_ref(),
//!     CalibrateVideosOptions::default(),
//!     &mut |p| eprintln!("{}: {}", p.step, p.detail),
//!     &interrupted,
//! )?;
//! println!("Confidence: {:.1}%", result.confidence * 100.0);
//! ```

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use reco_core::calibration::CameraParams;
use reco_core::gpu::{GpuContext, GpuError};
use reco_core::source::YuvFrame;
use reco_io::ffmpeg::calibration_io::{self, CalibrationIoError};

use crate::error::CalibrateError;
use crate::pipeline::{CalibrationPipeline, VideoInfo};
use crate::types::{CalibrationConfig, CalibrationProgress, CalibrationResult, CalibrationStep};

/// Options for [`calibrate_videos`].
///
/// All fields are optional with sensible defaults.
///
/// Lens profile resolution order (first match wins):
/// 1. `left_params` + `right_params` (both must be set)
/// 2. `left_profile` path (+ optional `right_profile`)
/// 3. auto-detect from video metadata
#[derive(Debug, Clone, Default)]
pub struct CalibrateVideosOptions {
    /// Calibration algorithm config. Uses [`CalibrationConfig::default()`] if `None`.
    pub config: Option<CalibrationConfig>,
    /// Path to the left lens profile. Auto-detects from video metadata if `None`.
    pub left_profile: Option<PathBuf>,
    /// Path to the right lens profile. Uses left profile if `None`.
    pub right_profile: Option<PathBuf>,
    /// Pre-loaded left camera params. Wins over `left_profile` when both are
    /// set. Must be set together with `right_params`.
    ///
    /// Lets consumers that already resolved profiles (e.g. via
    /// `LensDatabase::candidates()`) skip the file round-trip.
    pub left_params: Option<CameraParams>,
    /// Pre-loaded right camera params. See [`Self::left_params`].
    pub right_params: Option<CameraParams>,
    /// Manual sync offset in frames. Auto-detects via IMU/audio if `None`.
    pub sync_offset: Option<i64>,
}

/// Errors from [`calibrate_videos`]. `Clone + Send + Sync` so a
/// calibration worker can post the typed result back to the UI
/// thread through an mpsc channel without stringifying.
#[derive(Debug, Clone, thiserror::Error)]
pub enum CalibrateVideosError {
    /// Video I/O error (probe, decode, audio extraction).
    #[error("I/O: {0}")]
    Io(#[from] CalibrationIoError),

    /// GPU initialization error.
    #[error("GPU: {0}")]
    Gpu(#[from] GpuError),

    /// Calibration error.
    #[error("calibration: {0}")]
    Calibrate(#[from] CalibrateError),

    /// No frames could be extracted from the videos.
    #[error("no frames extracted from videos")]
    NoFrames,

    /// Operation was cancelled via the interrupted flag.
    #[error("calibration cancelled")]
    Cancelled,
}

// Compile-time assertion (plan step 7 tail): `CalibrateVideosError`
// and its transitive inner types are `Clone + Send + Sync`. Regresses
// if a future variant introduces a non-Clone `#[from]` wrap.
const _: fn() = || {
    fn assert_clone_send_sync<T: Clone + Send + Sync + 'static>() {}
    assert_clone_send_sync::<CalibrateVideosError>();
    assert_clone_send_sync::<crate::error::CalibrateError>();
};

/// Check the interrupted flag and return `Cancelled` if set.
fn check_interrupted(interrupted: &AtomicBool) -> Result<(), CalibrateVideosError> {
    if interrupted.load(Ordering::Relaxed) {
        Err(CalibrateVideosError::Cancelled)
    } else {
        Ok(())
    }
}

/// Try audio cross-correlation sync, logging each failure reason.
///
/// N-1 (deep-review-2026-04-18): this used to swallow three distinct
/// error paths (extract_audio_pcm for left, for right, and
/// pipeline.audio_sync itself) via `let (Ok, Ok) = ...` +
/// `let _ = audio_sync`. A silent fall-through to sync_offset=0 made
/// calibration look blurry in the output without any hint in the
/// logs. Each path now logs a warn with specifics so post-deployment
/// diagnostic bundles carry the failure reason.
fn try_audio_sync(
    pipeline: &mut crate::pipeline::CalibrationPipeline,
    left_video: &std::path::Path,
    right_video: &std::path::Path,
) {
    let sample_rate = 44100;
    let left_audio = match calibration_io::extract_audio_pcm(left_video, sample_rate) {
        Ok(a) => a,
        Err(e) => {
            log::warn!(
                "sync: audio extraction failed for left={} ({e}); sync_offset stays at 0",
                left_video.display()
            );
            return;
        }
    };
    let right_audio = match calibration_io::extract_audio_pcm(right_video, sample_rate) {
        Ok(a) => a,
        Err(e) => {
            log::warn!(
                "sync: audio extraction failed for right={} ({e}); sync_offset stays at 0",
                right_video.display()
            );
            return;
        }
    };
    match pipeline.audio_sync(&left_audio, &right_audio, sample_rate) {
        Ok(offset) => {
            log::info!("sync: audio cross-correlation produced offset={offset} frames");
        }
        Err(e) => {
            log::warn!("sync: audio_sync failed ({e}); sync_offset stays at 0");
        }
    }
}

/// Emit a progress update for the given step.
fn emit_progress(
    on_progress: &mut dyn FnMut(&CalibrationProgress),
    step: CalibrationStep,
    detail: impl Into<String>,
) {
    on_progress(&CalibrationProgress {
        step,
        detail: detail.into(),
    });
}

/// Calibrate two video files with a single function call.
///
/// Handles the full workflow: video probing, lens profile detection,
/// sync estimation (IMU, then audio fallback), frame extraction, GPU
/// initialization, and calibration.
///
/// The `on_progress` callback is invoked before each major step so
/// callers can display status. The `interrupted` flag is checked
/// before each step and returns [`CalibrateVideosError::Cancelled`]
/// if set.
///
/// For advanced use cases (custom sync, debug output), use
/// [`CalibrationPipeline`] directly. For live/in-memory frames
/// (Jetson cameras, mobile streams), use
/// [`calibrate()`](crate::calibrate) directly.
pub fn calibrate_videos(
    left_video: &Path,
    right_video: &Path,
    options: CalibrateVideosOptions,
    on_progress: &mut dyn FnMut(&CalibrationProgress),
    interrupted: &AtomicBool,
) -> Result<CalibrationResult, CalibrateVideosError> {
    reco_io::init();

    let config = options.config.unwrap_or_default();
    let mut pipeline = probe_pipeline(left_video, right_video, config, on_progress, interrupted)?;

    // Lens profiles: direct params > path > auto-detect.
    match (options.left_params.clone(), options.right_params.clone()) {
        (Some(lp), Some(rp)) => pipeline.set_profiles(lp, rp),
        (left_params, right_params) => {
            if left_params.is_some() || right_params.is_some() {
                log::warn!(
                    "CalibrateVideosOptions: left_params/right_params must both \
                     be set (got left={}, right={}); falling back to path / auto-detect",
                    left_params.is_some(),
                    right_params.is_some(),
                );
            }
            if let Some(ref lp) = options.left_profile {
                pipeline.load_profiles(lp, options.right_profile.as_deref())?;
            } else {
                // Distinct step label - telemetry parse dominates here on
                // heavy sources (DJI Action 4, newer GoPro). Without this
                // the UI stays on "Probing video metadata" for 30-60s.
                check_interrupted(interrupted)?;
                emit_progress(
                    on_progress,
                    CalibrationStep::DetectingProfiles,
                    "Detecting lens profiles",
                );
                pipeline.detect_profiles()?;
            }
        }
    }

    let frame_pairs = synced_frame_pairs(
        &mut pipeline,
        left_video,
        right_video,
        options.sync_offset,
        on_progress,
        interrupted,
    )?;

    // GPU init + calibrate
    check_interrupted(interrupted)?;
    emit_progress(
        on_progress,
        CalibrationStep::FeatureMatching,
        "GPU init and feature matching",
    );
    let gpu = GpuContext::new_blocking()?;
    log::info!("GPU: {}", gpu.gpu_name());

    let result = pipeline.calibrate(&gpu, &frame_pairs)?;
    Ok(result)
}

/// Options for [`calibrate_videos_direct`].
#[cfg(feature = "direct")]
#[derive(Debug, Clone, PartialEq)]
pub struct DirectVideosOptions {
    /// Frame pairs to extract, 2-16: the first fits, the others check the fit.
    pub num_frames: usize,
    /// Seconds to skip at the start of the recording.
    pub skip_start_secs: f64,
    /// Seconds to skip at the end of the recording.
    pub skip_end_secs: f64,
    /// Manual sync offset in frames. Auto-detects via IMU/audio if `None`.
    pub sync_offset: Option<i64>,
}

/// Calibrate two video files with the direct (shared-viewpoint) method.
///
/// Same probing, sync and frame extraction as [`calibrate_videos`], then
/// [`crate::direct::calibrate_direct`] instead of feature matching. No lens
/// profiles are needed. The returned calibration carries the measured
/// `sync_offset`; its rig tilt and roll are 0 unless upstream could level
/// the rig, so the caller has to level the picture.
///
/// # Errors
///
/// [`CalibrateError::InvalidConfig`] (as [`CalibrateVideosError::Calibrate`])
/// when `num_frames` is outside 2-16, plus the I/O, sync and calibration
/// errors of [`calibrate_videos`].
#[cfg(feature = "direct")]
pub fn calibrate_videos_direct(
    left_video: &Path,
    right_video: &Path,
    options: DirectVideosOptions,
    on_progress: &mut dyn FnMut(&CalibrationProgress),
    interrupted: &AtomicBool,
) -> Result<crate::direct::DirectCalibration, CalibrateVideosError> {
    if !(2..=16).contains(&options.num_frames) {
        return Err(CalibrateError::InvalidConfig(format!(
            "the direct method needs 2-16 frame pairs, got {}",
            options.num_frames
        ))
        .into());
    }
    reco_io::init();
    let config = CalibrationConfig {
        num_frames: options.num_frames,
        skip_start_secs: options.skip_start_secs,
        skip_end_secs: options.skip_end_secs,
        ..Default::default()
    };
    let mut pipeline = probe_pipeline(left_video, right_video, config, on_progress, interrupted)?;
    let frame_pairs = synced_frame_pairs(
        &mut pipeline,
        left_video,
        right_video,
        options.sync_offset,
        on_progress,
        interrupted,
    )?;

    check_interrupted(interrupted)?;
    emit_progress(
        on_progress,
        CalibrationStep::Optimizing,
        format!(
            "Fitting the camera rig on {} frame pairs",
            frame_pairs.len()
        ),
    );
    let mut result = crate::direct::calibrate_direct(&frame_pairs, interrupted)?;
    result.calibration.sync_offset = pipeline.sync_offset();
    Ok(result)
}

/// Probe both videos and build a pipeline for them.
fn probe_pipeline(
    left_video: &Path,
    right_video: &Path,
    config: CalibrationConfig,
    on_progress: &mut dyn FnMut(&CalibrationProgress),
    interrupted: &AtomicBool,
) -> Result<CalibrationPipeline, CalibrateVideosError> {
    check_interrupted(interrupted)?;
    emit_progress(
        on_progress,
        CalibrationStep::Probing,
        "Probing video metadata",
    );
    let info = |path: &Path| -> Result<VideoInfo, CalibrateVideosError> {
        let probe = calibration_io::probe_video(path)?;
        Ok(VideoInfo {
            path: path.into(),
            width: probe.width,
            height: probe.height,
            fps: probe.fps,
            total_frames: probe.total_frames,
        })
    };
    Ok(CalibrationPipeline::new(
        info(left_video)?,
        info(right_video)?,
        config,
    ))
}

/// Sync the videos (manual, then IMU, then audio) and extract the frame
/// pairs at the pipeline's sample points.
fn synced_frame_pairs(
    pipeline: &mut CalibrationPipeline,
    left_video: &Path,
    right_video: &Path,
    sync_offset: Option<i64>,
    on_progress: &mut dyn FnMut(&CalibrationProgress),
    interrupted: &AtomicBool,
) -> Result<Vec<(YuvFrame, YuvFrame)>, CalibrateVideosError> {
    let fps = pipeline.left_info().fps;
    // Sync: manual > IMU > audio > default (0)
    check_interrupted(interrupted)?;
    emit_progress(
        on_progress,
        CalibrationStep::AudioSync,
        "Detecting sync offset",
    );
    if let Some(offset) = sync_offset {
        log::info!("sync: manual override {offset} frames");
        pipeline.set_sync_offset(offset);
    } else {
        // N-1 (deep-review-2026-04-18): the fallback used to drop every
        // error silently and leave sync_offset at 0, producing visibly
        // blurry calibration with no explanation in the logs. Surface
        // each failure so post-deployment diagnostic bundles carry the
        // reason.
        match pipeline.imu_sync() {
            Ok(Some(offset)) => {
                log::info!("sync: IMU produced offset={offset} frames");
            }
            Ok(None) => {
                log::warn!(
                    "sync: IMU returned no offset (one or both telemetry streams missing); trying audio"
                );
                try_audio_sync(pipeline, left_video, right_video);
            }
            Err(e) => {
                log::warn!("sync: IMU path failed ({e}); trying audio");
                try_audio_sync(pipeline, left_video, right_video);
            }
        }
    }

    // Extract frames at computed indices
    check_interrupted(interrupted)?;
    let (left_indices, right_indices) = pipeline.frame_indices();
    emit_progress(
        on_progress,
        CalibrationStep::ExtractingFrames,
        format!("Extracting {} frame pairs", left_indices.len()),
    );
    log::info!(
        "extracting {} frames (fps: {fps:.1}, sync_offset: {})",
        left_indices.len(),
        pipeline.sync_offset(),
    );

    let left_frames = calibration_io::extract_frames(left_video, &left_indices)?;
    let right_frames = calibration_io::extract_frames(right_video, &right_indices)?;

    let pair_count = left_frames.len().min(right_frames.len());
    if pair_count == 0 {
        return Err(CalibrateVideosError::NoFrames);
    }

    Ok(left_frames.into_iter().zip(right_frames).collect())
}
