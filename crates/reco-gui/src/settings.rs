//! GUI-specific persisted settings.
//!
//! Wraps `reco_io::settings` with a concrete `GuiSettings` struct that
//! captures the subset of user-facing state worth remembering across
//! sessions: recent file pairs, default export configuration, AI model
//! path, last window size.
//!
//! The split is deliberate: reco-io owns the generic load/save/MRU
//! machinery and doesn't know what a "codec" or "blend width" is,
//! while this module owns the GUI's specific schema. If reco-cli ever
//! wants its own persisted defaults it would define a separate
//! `CliSettings` struct in its own crate and use the `"cli"` namespace.

use std::path::PathBuf;

use reco_io::settings::RecentFiles;
use serde::{Deserialize, Serialize};

/// Reco-gui's on-disk settings. Stored at `<config>/reco/gui.json`.
///
/// All fields carry `#[serde(default)]` so adding new fields in future
/// releases does not invalidate existing settings files - missing
/// fields just fall back to the `Default` impl's value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuiSettings {
    /// Most recently opened left camera videos.
    #[serde(default)]
    pub recent_left: RecentFiles,
    /// Most recently opened right camera videos.
    #[serde(default)]
    pub recent_right: RecentFiles,
    /// Most recently loaded calibration JSON files.
    #[serde(default)]
    pub recent_calibration: RecentFiles,

    /// Default export codec (`"h264"`, `"hevc"`, `"av1"`).
    #[serde(default = "default_codec")]
    pub default_codec: String,
    /// Default export quality (`"fast"`, `"balanced"`, `"high"`).
    #[serde(default = "default_quality")]
    pub default_quality: String,
    /// Default seam blend width used when the export dialog opens.
    #[serde(default = "default_blend_width")]
    pub default_blend_width: f32,
    /// Even out the cameras' brightness and saturation near the seam
    /// (preview and export).
    #[serde(default)]
    pub seam_match_enabled: bool,
    /// How far from the seam, in degrees, the seam color match reaches.
    #[serde(default = "default_seam_match_reach")]
    pub seam_match_reach: f32,
    /// Picture height relative to width (1 = unchanged), for rigs that
    /// make players look too tall. Applies to preview and export.
    #[serde(default = "default_vertical_scale")]
    pub vertical_scale: f32,
    /// Which left pane sections are open.
    #[serde(default)]
    pub panel_sections: PanelSections,
    /// Width of the left panel, logical pixels.
    #[serde(default = "default_left_panel_width")]
    pub left_panel_width: f32,
    /// Draw the game log's scoreboard over exports.
    #[serde(default = "default_true")]
    pub show_scoreboard: bool,
    /// How the scoreboard looks.
    #[serde(default)]
    pub scoreboard: crate::scoreboard::ScoreboardStyle,

    /// Last chosen AI model path (YOLOv26n, RF-DETR, etc.) so the
    /// export dialog doesn't force the user to pick it every time.
    #[serde(default)]
    pub ai_model_path: Option<PathBuf>,

    /// Last chosen dedicated player model (two-model tracking); `None`
    /// when the main model finds players too.
    #[serde(default)]
    pub ai_player_model_path: Option<PathBuf>,

    /// Last chosen small ball model for crop tracking; `None` = off.
    #[serde(default)]
    pub ai_ball_crop_model_path: Option<PathBuf>,

    /// Ball model (or only model) detection interval, frames.
    #[serde(default = "default_ai_ball_interval")]
    pub ai_ball_interval: u32,

    /// The player model runs on every Nth ball-detection frame.
    #[serde(default = "default_ai_player_every")]
    pub ai_player_every: u32,

    /// Minimum ball detection confidence in field (and sweep) mode.
    #[serde(default = "default_ai_ball_confidence")]
    pub ai_ball_confidence: f32,

    /// Minimum ball detection confidence in ball mode.
    #[serde(default = "default_ai_ball_mode_confidence")]
    pub ai_ball_mode_confidence: f32,

    /// Minimum player detection confidence.
    #[serde(default = "default_ai_player_confidence")]
    pub ai_player_confidence: f32,

    /// Last window size, remembered across restarts. `None` means
    /// "use Slint's preferred-width / preferred-height defaults".
    #[serde(default)]
    pub window_size: Option<(u32, u32)>,

    /// Whether the window was maximized when last closed.
    #[serde(default)]
    pub window_maximized: bool,

    /// Recording codec preference (h264, hevc, av1).
    #[serde(default = "default_codec")]
    pub recording_codec: String,

    /// Recording quality preference (fast, balanced, high).
    #[serde(default = "default_quality")]
    pub recording_quality: String,

    /// Default folder for preview recordings. `None` means "same
    /// directory as the source video".
    #[serde(default)]
    pub recording_folder: Option<PathBuf>,

    /// Preview aspect ratio mode (fill, 16:9, 4:3, 21:9).
    #[serde(default = "default_preview_aspect")]
    pub preview_aspect: String,

    /// Opt-in anonymous telemetry. Default false - no data sent until
    /// the user explicitly enables it in preferences.
    #[serde(default)]
    pub telemetry_enabled: bool,

    /// Persistent anonymous client ID for telemetry. Generated once on
    /// first enable, never reset. UUID v4, no PII.
    #[serde(default)]
    pub telemetry_client_id: Option<String>,

    /// Dark mode preference. Default true.
    #[serde(default = "default_dark_mode")]
    pub dark_mode: bool,

    /// Planned camera mode, style and stabilization choices.
    #[serde(default)]
    pub planned: crate::export::PlannedUi,

    /// The export panel as last used (restored when the panel first
    /// opens in a session), including the planned camera's views.
    #[serde(default)]
    pub last_export: Option<crate::profiles::ExportProfile>,

    /// The folder flagged training frames were last exported to.
    #[serde(default)]
    pub training_frames_folder: Option<std::path::PathBuf>,

    /// The export profile last chosen (see [`crate::profiles`]).
    #[serde(default)]
    pub export_profile: Option<String>,

    /// Padding last used for cuts from a game log (see
    /// [`crate::game_log::Padding`]).
    #[serde(default)]
    pub game_log_padding: Option<crate::game_log::Padding>,
}

fn default_dark_mode() -> bool {
    true
}

fn default_ai_ball_interval() -> u32 {
    3
}
fn default_ai_player_every() -> u32 {
    3
}
fn default_ai_ball_confidence() -> f32 {
    reco_autocam_defaults::BALL_CONFIDENCE
}
fn default_ai_ball_mode_confidence() -> f32 {
    reco_autocam_defaults::BALL_MODE_CONFIDENCE
}

/// Detection defaults, matching reco-autocam's (which this crate only
/// links with the `autocam` feature).
mod reco_autocam_defaults {
    /// `reco_autocam::DEFAULT_BALL_CONFIDENCE`.
    pub const BALL_CONFIDENCE: f32 = 0.10;
    /// `reco_autocam::DEFAULT_BALL_MODE_CONFIDENCE`.
    pub const BALL_MODE_CONFIDENCE: f32 = 0.25;
}
fn default_ai_player_confidence() -> f32 {
    0.40
}

fn default_codec() -> String {
    "h264".into()
}
fn default_quality() -> String {
    "balanced".into()
}
/// Which left pane sections are open (Files is not remembered: it
/// closes by itself once a match loads).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PanelSections {
    /// Calibration: load, auto-calibrate, save.
    pub calibration: bool,
    /// Camera sync.
    pub sync: bool,
    /// Stitching: seam blend, seam color match, rig level.
    pub stitching: bool,
    /// Image: brightness, contrast, saturation.
    pub image: bool,
    /// Game log.
    pub game_log: bool,
    /// Field mask.
    pub field_mask: bool,
}

impl Default for PanelSections {
    /// Open where a new match needs a step (calibrate, sync, game log);
    /// closed where the defaults usually do.
    fn default() -> Self {
        Self {
            calibration: true,
            sync: true,
            stitching: false,
            image: false,
            game_log: true,
            field_mask: false,
        }
    }
}

fn default_blend_width() -> f32 {
    0.05
}
fn default_seam_match_reach() -> f32 {
    20.0
}
fn default_left_panel_width() -> f32 {
    320.0
}
fn default_true() -> bool {
    true
}
fn default_vertical_scale() -> f32 {
    1.0
}
fn default_preview_aspect() -> String {
    "auto".into()
}

impl Default for GuiSettings {
    fn default() -> Self {
        Self {
            recent_left: RecentFiles::default(),
            recent_right: RecentFiles::default(),
            recent_calibration: RecentFiles::default(),
            default_codec: default_codec(),
            default_quality: default_quality(),
            default_blend_width: default_blend_width(),
            seam_match_enabled: false,
            seam_match_reach: default_seam_match_reach(),
            vertical_scale: default_vertical_scale(),
            panel_sections: PanelSections::default(),
            left_panel_width: default_left_panel_width(),
            show_scoreboard: true,
            scoreboard: Default::default(),
            ai_model_path: None,
            ai_player_model_path: None,
            ai_ball_crop_model_path: None,
            ai_ball_interval: default_ai_ball_interval(),
            ai_player_every: default_ai_player_every(),
            ai_ball_confidence: default_ai_ball_confidence(),
            ai_ball_mode_confidence: default_ai_ball_mode_confidence(),
            ai_player_confidence: default_ai_player_confidence(),
            window_size: None,
            window_maximized: false,
            recording_codec: default_codec(),
            recording_quality: default_quality(),
            recording_folder: None,
            preview_aspect: default_preview_aspect(),
            telemetry_enabled: false,
            telemetry_client_id: None,
            dark_mode: true,
            planned: crate::export::PlannedUi::default(),
            last_export: None,
            training_frames_folder: None,
            export_profile: None,
            game_log_padding: None,
        }
    }
}

/// Namespace used under the reco config directory. All reco-gui
/// settings live at `<config>/reco/gui.json`.
pub const NAMESPACE: &str = "gui";

impl GuiSettings {
    /// Load settings from disk. Missing or malformed files fall back
    /// to defaults per `reco_io::settings::load_or_default` (the
    /// fallback is logged but never fatal - we never refuse to start
    /// because a settings file went bad).
    pub fn load() -> Self {
        reco_io::settings::load_or_default::<GuiSettings>(NAMESPACE)
    }

    /// Persist settings atomically. Errors are logged and swallowed -
    /// a failure to save preferences should never block user work
    /// (worst case: the user has to re-pick defaults next session).
    pub fn save(&self) {
        if let Err(e) = reco_io::settings::save(NAMESPACE, self) {
            log::warn!("failed to save GUI settings: {e}");
        }
    }

    /// Convenience: push a newly-picked left video into MRU and save.
    pub fn push_left(&mut self, path: PathBuf) {
        self.recent_left.push(path);
        self.save();
    }

    /// Convenience: push a newly-picked right video into MRU and save.
    pub fn push_right(&mut self, path: PathBuf) {
        self.recent_right.push(path);
        self.save();
    }

    /// Convenience: push a newly-loaded calibration file into MRU and save.
    pub fn push_calibration(&mut self, path: PathBuf) {
        self.recent_calibration.push(path);
        self.save();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "autocam")]
    #[test]
    fn detection_defaults_match_reco_autocam() {
        assert_eq!(
            reco_autocam_defaults::BALL_CONFIDENCE,
            reco_autocam::DEFAULT_BALL_CONFIDENCE
        );
        assert_eq!(
            reco_autocam_defaults::BALL_MODE_CONFIDENCE,
            reco_autocam::DEFAULT_BALL_MODE_CONFIDENCE
        );
    }

    #[test]
    fn default_values_are_sensible() {
        let s = GuiSettings::default();
        assert_eq!(s.default_codec, "h264");
        assert_eq!(s.default_quality, "balanced");
        assert!((s.default_blend_width - 0.05).abs() < 1e-6);
        assert!(s.recent_left.is_empty());
        // Seam color match is opt-in, with a 20 degree reach ready.
        assert!(!s.seam_match_enabled);
        assert!((s.seam_match_reach - 20.0).abs() < 1e-6);
        assert!((s.vertical_scale - 1.0).abs() < 1e-6);
        assert!(s.panel_sections.calibration && !s.panel_sections.image);
        // A settings file from before the sections keeps the defaults; a
        // partial entry fills in the rest.
        let partial: PanelSections = serde_json::from_str(r#"{"image": true}"#).unwrap();
        assert!(partial.image && partial.calibration && !partial.stitching);
    }

    #[test]
    fn missing_fields_roundtrip_via_defaults() {
        // Simulate loading an older-version settings JSON where new
        // fields don't exist yet; the serde defaults should fill in.
        let json = r#"{ "default_codec": "hevc" }"#;
        let s: GuiSettings = serde_json::from_str(json).unwrap();
        assert_eq!(s.default_codec, "hevc");
        assert_eq!(s.default_quality, "balanced");
        assert!(s.recent_left.is_empty());
    }
}
