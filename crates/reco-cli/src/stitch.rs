//! Stitch subcommand: encode two video files into a panoramic output.
//!
//! Uses `StitchJob` (Layer 3 API) for all cases, including autocam.
//! The `on_session` callback wires up detection and direction when a
//! YOLO model is provided.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Arguments for the stitch subcommand, collected from CLI parsing.
///
/// `detection_interval`, `lookahead`, and `tracking_mode` are only
/// consumed inside `#[cfg(feature = "autocam")]` blocks below, so
/// `--no-default-features` builds see them as dead. Silence the lint
/// here instead of per-field gating to keep the struct shape stable
/// across features.
#[allow(dead_code)]
pub struct StitchArgs<'a> {
    pub left: &'a str,
    pub right: &'a str,
    pub calibration: &'a str,
    pub output: &'a str,
    pub width: u32,
    pub height: u32,
    pub blend: f32,
    pub start_time: Option<f64>,
    pub end_time: Option<f64>,
    /// Keep-segments (`--keep`); empty = use the start/end window.
    pub keep: Vec<reco_io::TimeRange>,
    pub max_frames: Option<u64>,
    pub encoder_name: Option<String>,
    pub codec: &'a str,
    pub quality: &'a str,
    pub sync_offset: i64,
    pub model_path: Option<&'a str>,
    pub detection_interval: u64,
    /// Player model and per-class confidence (`--player-model`, ...).
    pub detection: &'a crate::DetectionArgs,
    pub lookahead: f64,
    pub tracking_mode: &'a str,
    pub quality_value: Option<u8>,
    pub preset: Option<String>,
    /// Output container selector (`mp4` / `fmp4` / `mkv`). None
    /// means default (plain MP4, finalized at close). `mkv` or
    /// `fmp4` for streamable tee use.
    pub container: Option<&'a str>,
    /// Optional replay-recording output path. When `Some`, the
    /// stitch job writes a stacked-video copy of the source frames
    /// alongside the stitched output (M6.5 feature, `replay`
    /// feature flag on reco-cli).
    pub replay_path: Option<&'a str>,
    /// Optional replay-tile downscale `(width, height)`. When
    /// `Some`, the GPU pack shader produces smaller replay tiles
    /// (FRICTION reco-obs A19). Has no effect without
    /// [`Self::replay_path`]. GPU path only — CPU-resident
    /// sources log a warn and record at source dims.
    pub replay_scale: Option<(u32, u32)>,
    /// When true, silently continue without tracking if detection
    /// cannot run (e.g. zero-copy mode without TensorRT). Default
    /// false: error out so the user knows tracking was requested but
    /// not delivered.
    pub allow_no_tracking: bool,
    /// Force CPU decode to enable ORT CPU detection without TensorRT.
    pub no_zero_copy: bool,
    /// Which video decoder to use.
    pub decode: reco_io::adapters::DecodeChoice,
    /// Path for pipeline event JSONL output.
    pub events_path: Option<&'a str>,
    /// Precomputed trajectory CSV (overrides AI panner).
    pub trajectory_path: Option<&'a str>,
    /// Cancel tripod sway (see `reco_core::stabilize`).
    pub stabilize: bool,
    /// Sway file to reuse or save to (with `stabilize`).
    pub sway_file: Option<&'a str>,
    /// FieldPanner tuning JSON (field mode); only present keys override.
    pub panner_config_path: Option<&'a str>,
    /// Named panner preset (base config); JSON overlays on top.
    pub panner_preset: Option<&'a str>,
    /// Field mask schedule JSON (`--field-masks`).
    pub field_masks_path: Option<&'a str>,
    /// Camera sync per recording (`--sync-changes`).
    pub sync_changes: Vec<(u64, i64)>,
    /// Seam color match reach in degrees (`None` = off).
    pub seam_match: Option<f32>,
    /// Brightness, contrast and saturation (`--brightness` etc.).
    pub image_adjust: reco_core::render::image_adjust::ImageAdjust,
    /// Picture height relative to width (`--vertical-scale`, 1 = unchanged).
    pub vertical_scale: f32,
}

/// Read a `--field-masks` file: a JSON list of mask changes, or a GUI
/// What the stabilizer measures with, and the sway file to reuse.
#[derive(Clone)]
struct SwaySetup {
    config: reco_core::stabilize::StabilizerConfig,
    videos: Vec<std::path::PathBuf>,
    calibration: reco_core::calibration::MatchCalibration,
    file: Option<std::path::PathBuf>,
    sync_changes: Vec<(u64, i64)>,
}

impl SwaySetup {
    fn settings(&self, fps: f64) -> reco_core::stabilize::SwaySettings {
        reco_core::stabilize::SwaySettings::new(&self.videos, &self.calibration, &self.config, fps)
            .with_sync(&self.sync_changes)
    }
}

/// edit file whose `field_masks` are used. Sorted by start time.
pub fn load_field_masks(path: &str) -> anyhow::Result<Vec<reco_core::calibration::FieldRoiChange>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("reading field masks {path}: {e}"))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let value: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| anyhow::anyhow!("parsing field masks {path}: {e}"))?;
    let list = match value {
        serde_json::Value::Object(mut obj) => obj
            .remove("field_masks")
            .ok_or_else(|| anyhow::anyhow!("{path} has no \"field_masks\" list"))?,
        other => other,
    };
    let mut masks: Vec<reco_core::calibration::FieldRoiChange> =
        serde_json::from_value(list).map_err(|e| anyhow::anyhow!("field masks in {path}: {e}"))?;
    anyhow::ensure!(!masks.is_empty(), "{path} lists no field masks");
    anyhow::ensure!(
        masks
            .iter()
            .all(|m| m.start_secs.is_finite() && m.start_secs >= 0.0),
        "{path}: every start_secs must be a time >= 0"
    );
    masks.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));
    Ok(masks)
}

/// Run the stitch subcommand.
pub fn run_stitch(args: StitchArgs<'_>, interrupted: &Arc<AtomicBool>) -> anyhow::Result<()> {
    const MAX_DIM: u32 = 8192;
    anyhow::ensure!(
        args.width > 0 && args.width <= MAX_DIM && args.height > 0 && args.height <= MAX_DIM,
        "Output dimensions {}x{} out of range: width and height must be 1..={MAX_DIM}",
        args.width,
        args.height,
    );

    #[cfg(feature = "autocam")]
    if args.tracking_mode != "sweep"
        && let Some(model_path) = args.model_path
    {
        reco_autocam::validate_model_path(Path::new(model_path))?;
        if args.tracking_mode == "field"
            && let Some(p) = &args.detection.player_model
        {
            reco_autocam::validate_model_path(Path::new(p))?;
        }
        if let Some(p) = &args.detection.ball_crop_model {
            reco_autocam::validate_model_path(Path::new(p))?;
        }
    }

    let progress = crate::helpers::ProgressReporter::new(30);

    // Load calibration up front so we can extract field_roi for autocam
    // and pass the pre-loaded calibration to StitchJob. `field_roi` is
    // only consumed under the autocam feature; a leading underscore
    // silences the unused-var lint on `--no-default-features` builds.
    let cal = reco_core::calibration::MatchCalibration::from_file(Path::new(args.calibration))?;
    #[cfg_attr(not(feature = "autocam"), allow(unused_variables))]
    let field_roi = cal.field_roi.clone();
    let sway_calibration = cal.clone();
    #[cfg_attr(not(feature = "autocam"), allow(unused_variables))]
    let field_masks = match args.field_masks_path {
        Some(p) => {
            let masks = load_field_masks(p)?;
            log::info!("{} field mask(s) from {p}", masks.len());
            masks
        }
        None => Vec::new(),
    };

    // Accept `a.mp4;b.mp4;c.mp4` to chain segments via the concat demuxer
    // (mirrors the GUI's multi-segment selection). A single path stays Single.
    let to_input = |s: &str| -> reco_io::stitch_job::InputPath {
        let parts: Vec<std::path::PathBuf> = s
            .split(';')
            .filter(|p| !p.is_empty())
            .map(std::path::PathBuf::from)
            .collect();
        if parts.len() > 1 {
            log::info!(
                "CLI input: {} segments, chaining via concat demuxer",
                parts.len()
            );
            reco_io::stitch_job::InputPath::Chained(parts)
        } else {
            reco_io::stitch_job::InputPath::Single(std::path::PathBuf::from(s))
        }
    };
    let mut job = reco_io::StitchJob::with_calibration(
        to_input(args.left),
        to_input(args.right),
        cal,
        args.output,
    )
    .codec(parse_codec(args.codec))
    .quality(parse_quality(args.quality))
    .resolution(args.width, args.height)
    .blend_width(args.blend)
    .on_progress(move |p: &reco_core::session::types::FrameProgress| {
        // Use the session's own elapsed clock so the reported
        // rate excludes one-time GPU / encoder / ORT init and
        // reflects only the decode → stitch → encode loop.
        progress.report_with_elapsed(p.frames_completed, p.elapsed);
    });

    if let Some(t) = args.start_time {
        job = job.start_time(t);
    }
    if let Some(t) = args.end_time {
        job = job.end_time(t);
    }
    if !args.keep.is_empty() {
        job = job.segments(args.keep.clone());
    }
    if let Some(n) = args.max_frames {
        job = job.max_frames(n);
    }
    if !args.sync_changes.is_empty() {
        job = job.sync_changes(args.sync_changes.clone());
    }
    if args.sync_offset != 0 {
        job = job.sync_offset(args.sync_offset);
    }
    if args.no_zero_copy {
        job = job.force_cpu_decode();
    }
    job = job.decode(args.decode);
    if let Some(reach_degrees) = args.seam_match {
        let config = reco_core::render::seam_match::SeamMatchConfig { reach_degrees };
        config
            .validate()
            .map_err(|e| anyhow::anyhow!("--seam-match: {e}"))?;
        job = job.on_session(move |session, _| {
            if let Err(e) = session.pipeline_mut().set_seam_match(Some(config)) {
                log::warn!("Seam color match: {e}");
            }
        });
        log::info!("Seam color match: reach {reach_degrees} degrees");
    }
    if !args.image_adjust.is_neutral() {
        let adjust = args.image_adjust;
        adjust.validate().map_err(|e| anyhow::anyhow!("--{e}"))?;
        job = job.on_session(move |session, _| {
            if let Err(e) = session.pipeline_mut().set_image_adjust(adjust) {
                log::warn!("Image adjustment: {e}");
            }
        });
        log::info!(
            "Image adjustment: brightness {:+}, contrast {}, saturation {}",
            adjust.brightness,
            adjust.contrast,
            adjust.saturation
        );
    }
    if args.vertical_scale != 1.0 {
        let scale = args.vertical_scale;
        reco_core::render::renderer::validate_vertical_scale(scale)
            .map_err(|e| anyhow::anyhow!("--vertical-scale: {e}"))?;
        job = job.on_session(move |session, _| {
            if let Err(e) = session.pipeline_mut().set_vertical_scale(scale) {
                log::warn!("Vertical scale: {e}");
            }
        });
        log::info!("Vertical scale: {scale}");
    }
    // Lookahead only helps when an AI panner drives the camera: it buffers
    // future frames so the panner can lead and the loop can centered-smooth.
    // For a plain stitch (no model) or sweep mode it would only add latency
    // and VRAM, so skip it and say why.
    let tracking_active = args.model_path.is_some() && args.tracking_mode != "sweep";
    if args.lookahead > 0.0 {
        if tracking_active {
            job = job.lookahead(args.lookahead);
            log::info!(
                "Lookahead: {:.1}s buffer enabled (AI tracking active)",
                args.lookahead
            );
        } else {
            log::debug!(
                "Lookahead {:.1}s ignored: no AI tracking (needs --model, non-sweep); \
                 a plain stitch needs none",
                args.lookahead
            );
        }
    }
    if let Some(path) = args.events_path {
        job = job.events(path);
    }
    if let Some(ref enc) = args.encoder_name {
        job = job.encoder_name(enc);
    }
    if let Some(qv) = args.quality_value {
        job = job.quality_value(qv);
    }
    if let Some(ref preset) = args.preset {
        job = job.preset(preset);
    }
    if let Some(container) = args.container {
        let fmt: reco_io::output::Format = container
            .parse()
            .map_err(|e: String| anyhow::anyhow!("{e} (expected mp4, fmp4, mkv, mov, or flv)"))?;
        job = job.format(fmt);
    }

    // Opt-in replay recording. The builder call is all the
    // consumer needs - StitchJob owns the encoder lifecycle, the
    // per-frame tap, and the finalize.
    #[cfg(feature = "replay")]
    if let Some(replay_path) = args.replay_path {
        job = job.with_replay_recording(replay_path);
        if let Some((w, h)) = args.replay_scale {
            job = job.with_replay_scale(w, h);
            println!("Replay recording: {replay_path} (scaled to {w}x{h} per tile)");
        } else {
            println!("Replay recording: {replay_path}");
        }
    }
    #[cfg(feature = "replay")]
    if args.replay_scale.is_some() && args.replay_path.is_none() {
        log::warn!("--replay-scale specified without --replay; ignoring.");
    }
    #[cfg(not(feature = "replay"))]
    if args.replay_path.is_some() {
        log::warn!(
            "--replay specified but `replay` feature is disabled. \
             Build with --features replay to enable."
        );
    }

    // Tripod sway: patches above the far edge of the (first) field mask.
    #[cfg_attr(not(feature = "autocam"), allow(unused_mut, unused_variables))]
    let mut sway_setup: Option<SwaySetup> = None;
    if args.stabilize {
        let roi = field_masks
            .first()
            .map(|c| c.roi.clone())
            .or_else(|| field_roi.clone());
        if roi.is_none() {
            log::warn!(
                "Stabilization: no field mask; searching a default band for background \
                 (pass --field-masks for better patches)"
            );
        }
        let config = reco_core::stabilize::StabilizerConfig::from_field_roi(roi.as_ref());
        let setup = SwaySetup {
            config,
            videos: vec![first_segment(args.left), first_segment(args.right)],
            calibration: sway_calibration,
            file: args.sway_file.map(std::path::PathBuf::from),
            sync_changes: args.sync_changes.clone(),
        };
        let start_secs = args.start_time.unwrap_or(0.0);
        let max_frames = args.max_frames;
        sway_setup = Some(setup.clone());
        job = job.on_session(move |session, source| {
            let fps = source.info().fps;
            let start = (start_secs * fps).round().max(0.0) as u64;
            let Some(path) = setup.file.clone() else {
                session.set_stabilizer(setup.config.clone(), fps, None);
                return;
            };
            let settings = setup.settings(fps);
            match reco_core::stabilize::SwayFile::read(&path, &settings) {
                Ok(file) if max_frames.is_some_and(|n| file.covers(start, start + n)) => {
                    log::info!(
                        "Stabilization: replaying saved sway from {}",
                        path.display()
                    );
                    session.set_saved_sway(file.corrections(&setup.config), fps);
                }
                read => {
                    let why = match read {
                        Ok(_) => "it doesn't cover this export".to_string(),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            "there is none yet".to_string()
                        }
                        Err(e) => e.to_string(),
                    };
                    log::info!(
                        "Stabilization: measuring the sway and saving it to {} ({why})",
                        path.display()
                    );
                    session.set_stabilizer(
                        setup.config.clone(),
                        fps,
                        Some(reco_core::stabilize::SwaySave { path, settings }),
                    );
                }
            }
        });
    }

    // Precomputed trajectory file overrides all AI tracking.
    #[cfg(feature = "autocam")]
    if let Some(traj_path) = args.trajectory_path {
        let traj_path = traj_path.to_owned();
        job =
            job.on_session(
                move |session, _source| match reco_autocam::panners::FilePanner::from_csv(
                    std::path::Path::new(&traj_path),
                ) {
                    Ok(panner) => {
                        session.set_panner(Box::new(panner));
                        log::info!("Tracking mode: precomputed trajectory from {traj_path}");
                    }
                    Err(e) => {
                        log::error!("Failed to load trajectory {traj_path}: {e}");
                    }
                },
            );
    }

    // Sweep panner needs no model - attach it directly.
    #[cfg(feature = "autocam")]
    if args.trajectory_path.is_none() && args.tracking_mode == "sweep" {
        job = job.on_session(|session, _source| {
            // Use 80% of coverage max FOV so the viewport fits comfortably.
            let max_fov = session.coverage().map_or(50.0, |c| c.max_fov_degrees());
            let sweep_fov = (max_fov * 0.8).clamp(5.0, 50.0);
            let panner =
                Box::new(reco_autocam::panners::SweepPanner::new(0.8, 10.0).with_fov(sweep_fov));
            session.set_panner(panner);
            log::info!("Tracking mode: sweep (debug, FOV={sweep_fov:.1} deg)");
        });
    }

    // Flag set inside the on_session callback when tracking was requested
    // but couldn't be initialized. Checked after job.run() to produce a
    // clean error exit without segfaulting (process::exit inside a GPU
    // callback crashes NVDEC/Vulkan teardown).
    #[cfg(feature = "autocam")]
    let tracking_failed = Arc::new(std::sync::atomic::AtomicBool::new(false));

    // Wire up autocam via the on_session callback if a model is provided.
    #[cfg(feature = "autocam")]
    if args.trajectory_path.is_none()
        && args.tracking_mode != "sweep"
        && let Some(model_path) = args.model_path
    {
        let model_path = model_path.to_owned();
        let interval = args.detection_interval;
        let detection = args.detection.clone();
        let videos = vec![first_segment(args.left), first_segment(args.right)];
        let sync_changes = args.sync_changes.clone();
        let mode_str = args.tracking_mode.to_owned();
        let allow_fallback = args.allow_no_tracking;
        let tracking_failed = Arc::clone(&tracking_failed);
        // Resolve FieldPanner tuning up front so a bad preset/file fails
        // before rendering. Preset is the base; --panner-config overlays.
        let panner_cfg: Option<reco_autocam::panners::FieldPannerConfig> = {
            use reco_autocam::panners::{FieldPannerConfig, PRESET_NAMES};
            let base = match args.panner_preset {
                Some(name) => {
                    let c = FieldPannerConfig::from_preset_name(name).ok_or_else(|| {
                        anyhow::anyhow!(
                            "unknown --panner-preset '{name}' (expected: {})",
                            PRESET_NAMES.join(", ")
                        )
                    })?;
                    log::info!("FieldPanner preset: {name}");
                    Some(c)
                }
                None => None,
            };
            match args.panner_config_path {
                Some(p) => {
                    let contents = std::fs::read_to_string(p)
                        .map_err(|e| anyhow::anyhow!("reading panner config {p}: {e}"))?;
                    let cfg = if let Some(b) = base {
                        let mut v = serde_json::to_value(&b).expect("config serializes");
                        let over: serde_json::Value = serde_json::from_str(&contents)
                            .map_err(|e| anyhow::anyhow!("parsing panner config {p}: {e}"))?;
                        if let (Some(bm), serde_json::Value::Object(om)) = (v.as_object_mut(), over)
                        {
                            bm.extend(om);
                        }
                        serde_json::from_value(v)
                            .map_err(|e| anyhow::anyhow!("applying panner config {p}: {e}"))?
                    } else {
                        serde_json::from_str(&contents)
                            .map_err(|e| anyhow::anyhow!("parsing panner config {p}: {e}"))?
                    };
                    log::info!("FieldPanner config loaded from {p}");
                    Some(cfg)
                }
                None => base,
            }
        };
        let planner_cfg = detection.planner_config(panner_cfg.as_ref())?;
        job = job.on_session(move |session, source| {
            let info = source.info();
            let mode = match mode_str.as_str() {
                "sweep" => reco_autocam::TrackingMode::Sweep,
                "ball" => reco_autocam::TrackingMode::Ball,
                _ => reco_autocam::TrackingMode::Field,
            };
            let is_10bit =
                source.gpu_pixel_format() == reco_core::render::renderer::GpuPixelFormat::P010;
            let mut autocam_config = detection.apply(
                reco_autocam::AutocamConfig::new(&model_path)
                    .with_tracking_mode(mode)
                    .with_detection_interval(interval)
                    .with_10bit(is_10bit),
                &videos,
            );
            if let Some(ref cfg) = panner_cfg {
                autocam_config.field_panner_config = Some(cfg.clone());
            }
            if let Some((ref cfg, mode)) = planner_cfg {
                autocam_config = autocam_config.with_planned_camera(cfg.clone(), mode);
            }
            // Saved sway corrects saved detections for a two-pass plan.
            if let Some(setup) = sway_setup.as_ref()
                && let Some(path) = setup.file.as_ref()
                && let Ok(file) =
                    reco_core::stabilize::SwayFile::read(path, &setup.settings(info.fps))
            {
                autocam_config.sway_corrections =
                    Some(std::sync::Arc::new(file.corrections(&setup.config)));
            }
            autocam_config.sync_changes = sync_changes.clone();
            let autocam_config = autocam_config.with_field_roi_changes(field_masks.clone());
            let autocam_config = if let Some(roi) = field_roi.clone() {
                autocam_config.with_field_roi(roi)
            } else {
                autocam_config
            };
            match reco_autocam::setup_autocam(
                session,
                &autocam_config,
                info.fps as f32,
                source.is_gpu_resident(),
            ) {
                Ok(true) => println!("Autocam: tracking enabled (model: {model_path})"),
                Ok(false) => {
                    let msg = "Tracking requested but detection cannot run in zero-copy mode. \
                               Build with --features tensorrt for GPU detection, \
                               or use CPU decode (--no-zero-copy). \
                               Pass --allow-no-tracking to continue without tracking.";
                    if allow_fallback {
                        log::warn!("{msg}");
                    } else {
                        log::error!("{msg}");
                        tracking_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Err(e) => {
                    let msg = format!(
                        "Autocam setup failed: {e}. \
                                       Pass --allow-no-tracking to continue without tracking."
                    );
                    if allow_fallback {
                        log::warn!("{msg}");
                    } else {
                        log::error!("{msg}");
                        tracking_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        });
    }
    #[cfg(not(feature = "autocam"))]
    if args.model_path.is_some() {
        log::warn!(
            "--model specified but autocam feature is disabled. Build with --features autocam to enable AI tracking."
        );
    }

    let result = job.run(interrupted)?;

    #[cfg(feature = "autocam")]
    if tracking_failed.load(std::sync::atomic::Ordering::Relaxed) {
        anyhow::bail!(
            "Tracking was requested but could not run. \
             Pass --allow-no-tracking to continue without tracking."
        );
    }

    println!(
        "\nDone: {} frames in {:.1}s ({:.1} fps) -> {}",
        result.frames_processed,
        result.elapsed.as_secs_f64(),
        result.fps(),
        args.output
    );

    if let Some(snap) = &result.telemetry {
        let summary = reco_core::telemetry::SessionSummary {
            snapshot: snap.clone(),
        };
        println!("\n{summary}");
    }

    Ok(())
}

fn parse_codec(s: &str) -> reco_io::output::Codec {
    s.parse().unwrap_or_else(|_| {
        log::warn!("Unknown codec '{s}', defaulting to H.264");
        reco_io::output::Codec::H264
    })
}

fn parse_quality(s: &str) -> reco_io::output::Quality {
    s.parse().unwrap_or_else(|_| {
        log::warn!("Unknown quality '{s}', defaulting to balanced");
        reco_io::output::Quality::Balanced
    })
}

/// The first file of an input (`a.mp4;b.mp4` chains segments): saved
/// detections and sway are named by it, like the GUI does.
fn first_segment(input: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(input.split(';').find(|p| !p.is_empty()).unwrap_or(input))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chained_inputs_are_named_by_their_first_segment() {
        assert_eq!(
            first_segment("d/a.mp4;d/b.mp4"),
            std::path::PathBuf::from("d/a.mp4")
        );
        assert_eq!(first_segment("a.mp4"), std::path::PathBuf::from("a.mp4"));
    }
}
