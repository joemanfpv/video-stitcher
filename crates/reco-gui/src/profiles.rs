//! Export profiles: named sets of export settings to switch between, e.g.
//! one per sport (models, camera style, framing views, output).
//!
//! A profile holds what stays the same from match to match. What belongs
//! to one match (cuts, field masks, camera tilt, camera sync) stays in
//! the match's edit file. Profiles are JSON files in the settings folder
//! (`<config>/profiles/<name>.json`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::RecoApp;
use crate::edit_file::CameraFraming;
use crate::export::PlannedUi;

/// The planned camera's views (vertical FOV, degrees); `None`: default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewFovs {
    /// Most zoomed-in view allowed.
    pub tightest_fov_deg: Option<f64>,
    /// The view the camera aims for.
    pub preferred_fov_deg: Option<f64>,
    /// Most zoomed-out view allowed.
    pub widest_fov_deg: Option<f64>,
}

impl ViewFovs {
    /// The views of a framing.
    pub fn of(f: &CameraFraming) -> Self {
        Self {
            tightest_fov_deg: f.tightest_fov_deg,
            preferred_fov_deg: f.preferred_fov_deg,
            widest_fov_deg: f.widest_fov_deg,
        }
    }

    /// Put these views into a framing (its tilt stays).
    pub fn set_in(&self, f: &mut CameraFraming) {
        f.tightest_fov_deg = self.tightest_fov_deg;
        f.preferred_fov_deg = self.preferred_fov_deg;
        f.widest_fov_deg = self.widest_fov_deg;
    }

    /// True when no view is set.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// The export settings a profile holds.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportProfile {
    // Output.
    pub width: i32,
    pub height: i32,
    pub codec: String,
    pub quality: String,
    // AI tracking.
    pub autocam_enabled: bool,
    pub model_path: String,
    pub player_model_path: String,
    pub ball_crop_model_path: String,
    pub tracking_mode: String,
    pub detection_interval: i32,
    pub player_every: i32,
    pub ball_confidence_field: f32,
    pub ball_confidence_ball: f32,
    pub player_confidence: f32,
    pub save_detections: bool,
    /// Decode with Intel Quick Sync in an export worker process.
    pub fast_decode: bool,
    // Planned camera.
    pub planned: PlannedUi,
    pub max_pan_speed_deg: f32,
    pub views: ViewFovs,
    // Standard camera.
    pub panner_preset: String,
    pub lookahead_secs: f32,
    pub framing: String,
    pub lock_pitch: bool,
    pub cluster_mode: String,
    pub cluster_bandwidth_deg: f32,
    pub dead_zone_deg: f32,
    pub ball_weight: f32,
    pub ball_reach_deg: f32,
    pub fov_tight: f32,
    pub fov_wide: f32,
    pub fov_default: f32,
}

impl ExportProfile {
    /// The export panel's settings now, with the planned camera's `views`.
    pub fn capture(app: &RecoApp, views: ViewFovs) -> Self {
        Self {
            width: app.get_export_width(),
            height: app.get_export_height(),
            codec: app.get_export_codec().into(),
            quality: app.get_export_quality().into(),
            autocam_enabled: app.get_export_autocam_enabled(),
            model_path: app.get_export_model_path().into(),
            player_model_path: app.get_export_player_model_path().into(),
            ball_crop_model_path: app.get_export_ball_crop_model_path().into(),
            tracking_mode: app.get_export_tracking_mode().into(),
            detection_interval: app.get_export_detection_interval(),
            player_every: app.get_export_player_every(),
            ball_confidence_field: app.get_export_ball_confidence_field(),
            ball_confidence_ball: app.get_export_ball_confidence_ball(),
            player_confidence: app.get_export_player_confidence(),
            save_detections: app.get_export_save_detections(),
            fast_decode: app.get_export_fast_decode(),
            planned: crate::planned_ui(app),
            max_pan_speed_deg: app.get_export_max_pan_speed_deg(),
            views,
            panner_preset: app.get_export_panner_preset().into(),
            lookahead_secs: app.get_export_lookahead_secs(),
            framing: app.get_export_framing().into(),
            lock_pitch: app.get_export_lock_pitch(),
            cluster_mode: app.get_export_cluster_mode().into(),
            cluster_bandwidth_deg: app.get_export_cluster_bandwidth_deg(),
            dead_zone_deg: app.get_export_dead_zone_deg(),
            ball_weight: app.get_export_ball_weight(),
            ball_reach_deg: app.get_export_ball_reach_deg(),
            fov_tight: app.get_export_fov_tight(),
            fov_wide: app.get_export_fov_wide(),
            fov_default: app.get_export_fov_default(),
        }
    }

    /// Show this profile in the export panel; returns its views for the
    /// planned camera's framing.
    pub fn apply(&self, app: &RecoApp) -> ViewFovs {
        app.set_export_width(self.width);
        app.set_export_height(self.height);
        app.set_export_codec(self.codec.as_str().into());
        app.set_export_quality(self.quality.as_str().into());
        app.set_export_autocam_enabled(self.autocam_enabled);
        app.set_export_model_path(self.model_path.as_str().into());
        app.set_export_player_model_path(self.player_model_path.as_str().into());
        app.set_export_ball_crop_model_path(self.ball_crop_model_path.as_str().into());
        app.set_export_tracking_mode(self.tracking_mode.as_str().into());
        app.set_export_detection_interval(self.detection_interval.max(1));
        app.set_export_player_every(self.player_every.max(1));
        app.set_export_ball_confidence_field(self.ball_confidence_field);
        app.set_export_ball_confidence_ball(self.ball_confidence_ball);
        // The slider shows the value for the tracking mode in use.
        app.set_export_ball_confidence(if self.tracking_mode == "ball" {
            self.ball_confidence_ball
        } else {
            self.ball_confidence_field
        });
        app.set_export_player_confidence(self.player_confidence);
        app.set_export_save_detections(self.save_detections);
        app.set_export_fast_decode(self.fast_decode);
        crate::apply_planned_ui(app, &self.planned);
        app.set_export_max_pan_speed_deg(self.max_pan_speed_deg);
        app.set_export_panner_preset(self.panner_preset.as_str().into());
        app.set_export_lookahead_secs(self.lookahead_secs);
        app.set_export_framing(self.framing.as_str().into());
        app.set_export_lock_pitch(self.lock_pitch);
        app.set_export_cluster_mode(self.cluster_mode.as_str().into());
        app.set_export_cluster_bandwidth_deg(self.cluster_bandwidth_deg);
        app.set_export_dead_zone_deg(self.dead_zone_deg);
        app.set_export_ball_weight(self.ball_weight);
        app.set_export_ball_reach_deg(self.ball_reach_deg);
        app.set_export_fov_tight(self.fov_tight);
        app.set_export_fov_wide(self.fov_wide);
        app.set_export_fov_default(self.fov_default);
        self.views
    }
}

/// Characters a profile name may not use (they are file names).
const BAD_NAME_CHARS: &[char] = &['/', '\\', ':', '*', '?', '"', '<', '>', '|'];

/// A usable profile name, trimmed, or why not.
pub fn clean_name(name: &str) -> Result<String, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("Give the profile a name".into());
    }
    if name.len() > 60 {
        return Err("Keep the name under 60 characters".into());
    }
    if name.contains(BAD_NAME_CHARS) || name.starts_with('.') {
        return Err(format!(
            "A profile name can't contain {}",
            "/ \\ : * ? \" < > |"
        ));
    }
    Ok(name.to_string())
}

fn dir() -> Result<PathBuf, String> {
    reco_io::settings::config_dir()
        .map(|d| d.join("profiles"))
        .map_err(|e| format!("no settings folder: {e}"))
}

fn path_of(name: &str) -> Result<PathBuf, String> {
    Ok(dir()?.join(format!("{}.json", clean_name(name)?)))
}

/// Profile names, sorted.
pub fn list() -> Vec<String> {
    let Ok(dir) = dir() else {
        return Vec::new();
    };
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            (p.extension().and_then(|x| x.to_str()) == Some("json"))
                .then(|| p.file_stem()?.to_str().map(str::to_string))
                .flatten()
        })
        .collect();
    names.sort_by_key(|n| n.to_lowercase());
    names
}

/// Read a profile.
pub fn load(name: &str) -> Result<ExportProfile, String> {
    let path = path_of(name)?;
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("could not read {}: {e}", path.display()))?;
    serde_json::from_str(text.strip_prefix('\u{feff}').unwrap_or(&text))
        .map_err(|e| format!("{} is not a valid profile: {e}", path.display()))
}

/// Write a profile (replacing one with the same name).
pub fn save(name: &str, profile: &ExportProfile) -> Result<(), String> {
    let path = path_of(name)?;
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("could not create {}: {e}", d.display()))?;
    }
    let json = serde_json::to_string_pretty(profile).map_err(|e| format!("serialize: {e}"))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json).map_err(|e| format!("could not write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("could not write {}: {e}", path.display()))
}

/// Delete a profile.
pub fn delete(name: &str) -> Result<(), String> {
    let path = path_of(name)?;
    std::fs::remove_file(&path).map_err(|e| format!("could not delete {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_must_be_usable_file_names() {
        assert_eq!(clean_name("  Soccer U12 "), Ok("Soccer U12".into()));
        assert!(clean_name("").is_err());
        assert!(clean_name("a/b").is_err());
        assert!(clean_name(".hidden").is_err());
        assert!(clean_name(&"x".repeat(61)).is_err());
    }

    #[test]
    fn profiles_round_trip_and_old_files_fill_defaults() {
        let p = ExportProfile {
            width: 1920,
            codec: "h264".into(),
            views: ViewFovs {
                preferred_fov_deg: Some(32.0),
                ..Default::default()
            },
            ..Default::default()
        };
        let json = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<ExportProfile>(&json).unwrap(), p);
        // A profile saved before a setting existed still loads.
        let old: ExportProfile = serde_json::from_str(r#"{"width": 1280}"#).unwrap();
        assert_eq!(old.width, 1280);
        assert!(old.views.is_empty());
    }

    #[test]
    fn views_move_in_and_out_of_a_framing_keeping_its_tilt() {
        let mut f = CameraFraming {
            pitch_deg: Some(-9.5),
            ..Default::default()
        };
        let v = ViewFovs {
            tightest_fov_deg: Some(23.0),
            preferred_fov_deg: Some(32.0),
            widest_fov_deg: Some(39.0),
        };
        v.set_in(&mut f);
        assert_eq!(ViewFovs::of(&f), v);
        assert_eq!(f.pitch_deg, Some(-9.5));
    }
}
