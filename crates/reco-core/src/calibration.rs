//! Calibration data structures and JSON parsing.
//!
//! Defines the camera intrinsics and plane layout parameters used by the
//! stitching pipeline. These are loaded from calibration JSON files produced
//! by the v1 feature-matching and position-optimization pipeline.
//!
//! ## Data Format
//!
//! The calibration consists of two parts:
//! - [`CameraParams`]: per-camera intrinsics (focal length, principal point, distortion)
//! - [`PlaneLayout`]: relative positioning of the two camera planes in 3D space
//!
//! The distortion model is `fisheye_kb4` (Kannala-Brandt 4-coefficient):
//! ```text
//! θ_d = θ × (1 + k₁θ² + k₂θ⁴ + k₃θ⁶ + k₄θ⁸)
//! ```

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum allowed dimension (width or height) in pixels.
///
/// Values above this threshold indicate a malformed calibration file and would
/// cause the GPU allocator to request an unreasonably large texture.
pub const MAX_DIM: u32 = 8192;

/// Minimum positive value accepted for focal lengths and the camera axis offset.
///
/// Values at or below this threshold would cause division-by-zero or
/// zero-vector normalization in the stitching shaders.
const EPSILON: f64 = 1e-6;

/// Errors produced by [`MatchCalibration::validate`].
#[derive(Debug, Error)]
pub enum CalibrationError {
    /// A [`RigLayout`] needs both cameras at the same resolution.
    #[error("rig layout needs both cameras the same size, got {left:?} and {right:?}")]
    RigSizeMismatch {
        /// Left camera `(width, height)`.
        left: (u32, u32),
        /// Right camera `(width, height)`.
        right: (u32, u32),
    },

    /// A required dimension (width or height) is zero.
    #[error("{camera} camera {field} must be > 0, got {value}")]
    ZeroDimension {
        /// Which camera the error belongs to (`"left"` or `"right"`).
        camera: &'static str,
        /// Field name (`"width"` or `"height"`).
        field: &'static str,
        /// The offending value.
        value: u32,
    },

    /// A dimension exceeds [`MAX_DIM`] and would cause an excessive GPU allocation.
    #[error("{camera} camera {field} exceeds maximum allowed value of {max}, got {value}")]
    DimensionTooLarge {
        /// Which camera the error belongs to.
        camera: &'static str,
        /// Field name.
        field: &'static str,
        /// The offending value.
        value: u32,
        /// The limit that was exceeded.
        max: u32,
    },

    /// A float field contains a non-finite value (NaN or infinity).
    #[error("field '{field}' must be finite, got {value}")]
    NonFiniteFloat {
        /// Dotted field path, e.g. `"left.fx"` or `"params.d[2]"`.
        field: String,
        /// The string representation of the offending value.
        value: String,
    },

    /// A focal length is too small, which would cause division-by-zero in the shader.
    #[error("field '{field}' must be > {epsilon}, got {value}")]
    FocalLengthTooSmall {
        /// Field path.
        field: &'static str,
        /// The offending value.
        value: f64,
        /// The minimum threshold.
        epsilon: f64,
    },

    /// `camera_axis_offset` is too small, which would cause zero-vector normalization.
    #[error("params.cameraAxisOffset must be > {epsilon}, got {value}")]
    AxisOffsetTooSmall {
        /// The offending value.
        value: f64,
        /// The minimum threshold.
        epsilon: f64,
    },

    /// `intersect` is outside the valid `[0.0, 1.0]` range.
    #[error("params.intersect must be in [0.0, 1.0], got {value}")]
    IntersectOutOfRange {
        /// The offending value.
        value: f64,
    },

    /// `sync_offset` is outside a realistic range.
    ///
    /// Guards against pathological values (e.g. `i64::MIN`) that would
    /// hang the decode pairing loop by trying to skip an astronomical
    /// number of frames. Realistic values are at most a few thousand
    /// frames (a few minutes at 60fps); this limit is deliberately
    /// generous.
    #[error("params.sync_offset must be in [{min}, {max}] frames, got {value}")]
    SyncOffsetOutOfRange {
        /// The offending value.
        value: i64,
        /// The minimum allowed (negative).
        min: i64,
        /// The maximum allowed (positive).
        max: i64,
    },
}

/// Maximum realistic sync_offset in frames.
///
/// Chosen to be comfortably larger than any plausible physical offset
/// (100000 frames is ~28 minutes at 60fps) while rejecting values that
/// would hang the decode pairing loop. See [`CalibrationError::SyncOffsetOutOfRange`].
pub const MAX_SYNC_OFFSET_FRAMES: i64 = 100_000;

/// Camera intrinsic parameters from a lens profile.
///
/// Contains the focal length, principal point, and distortion coefficients
/// for a single camera. These values are derived from camera calibration
/// (e.g., using a checkerboard pattern) and stored in lens profile JSON files.
///
/// # Coordinate System
///
/// - `fx`, `fy`: focal lengths in pixel units
/// - `cx`, `cy`: principal point (optical center) in pixel coordinates
/// - `d`: four distortion coefficients for the fisheye KB4 model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraParams {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Focal length along the x-axis, in pixels.
    pub fx: f64,
    /// Focal length along the y-axis, in pixels.
    pub fy: f64,
    /// Principal point x-coordinate, in pixels.
    pub cx: f64,
    /// Principal point y-coordinate, in pixels.
    pub cy: f64,
    /// Fisheye KB4 distortion coefficients `[k1, k2, k3, k4]`.
    pub d: [f64; 4],
}

/// Plane layout parameters defining the 3D arrangement of two camera planes.
///
/// These parameters are computed by the position optimization algorithm, which
/// minimizes the angular error between matched feature points across the two
/// camera views.
///
/// # 3D Model
///
/// ```text
///        Z
///        │  ┌──────────┐ Left plane (X-Z)
///        │  │           │
///        │  │           │
///        └──┼───────────┼──── X
///           │           │
///           └──────────┘ Right plane (X-Y)
///
///   Camera at [camera_axis_offset, 0, camera_axis_offset]
/// ```
///
/// The `intersect` parameter controls how much the planes overlap at the corner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaneLayout {
    /// Distance of the virtual camera from the origin along both X and Z axes.
    ///
    /// The camera is placed at `[camera_axis_offset, 0, camera_axis_offset]`.
    /// Typical range: 0.1–0.35.
    #[serde(rename = "cameraAxisOffset")]
    pub camera_axis_offset: f64,

    /// Overlap ratio between the two planes.
    ///
    /// `0.0` = no overlap, `1.0` = full overlap.
    /// Each plane is translated by `(plane_width / 2) × (1 - intersect)`.
    /// Typical range: 0.2–0.8.
    pub intersect: f64,

    /// Y-axis translation of the right plane, correcting vertical misalignment.
    #[serde(rename = "xTy")]
    pub x_ty: f64,

    /// Z-axis rotation of the right plane (radians), correcting rotational misalignment.
    #[serde(rename = "xRz")]
    pub x_rz: f64,

    /// X-axis rotation of the left plane (radians), correcting tilt misalignment.
    #[serde(rename = "zRx")]
    pub z_rx: f64,

    /// X-axis rotation of the right plane (radians), correcting pitch misalignment.
    ///
    /// Together with xRz (roll), this fully describes the right camera's
    /// orientation. Defaults to 0.0 for backward compatibility with v1.
    #[serde(rename = "xRx", default)]
    pub x_rx: f64,

    /// Z-axis rotation of the left plane (radians), correcting pitch misalignment.
    ///
    /// Together with zRx (roll), this fully describes the left camera's
    /// orientation. Defaults to 0.0 for backward compatibility with v1.
    #[serde(rename = "zRz", default)]
    pub z_rz: f64,
}

/// Playing field region of interest for per-camera detection filtering.
///
/// Each camera has an optional polygon (normalized `[0,1]` coordinates)
/// defining the visible playing field boundary. Detections outside this
/// polygon are filtered before reaching the director, eliminating false
/// positives from stands, scoreboards, and other non-field areas.
///
/// # JSON Format
///
/// ```json
/// "field_roi": {
///     "left": [[0.49, 0.90], [0.33, 0.73], [0.42, 0.58]],
///     "right": [[0.63, 0.85], [0.78, 0.68], [0.55, 0.60]],
///     "goals": [{ "camera": "left", "x": 0.12, "y": 0.55 }]
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct FieldRoi {
    /// Polygon vertices for the left camera, in normalized `[0,1]` coordinates.
    #[serde(default)]
    pub left: Vec<[f64; 2]>,
    /// Polygon vertices for the right camera, in normalized `[0,1]` coordinates.
    #[serde(default)]
    pub right: Vec<[f64; 2]>,
    /// Where the goals are (up to two), marked on the camera images.
    /// Without them, consumers estimate the field ends from the polygons,
    /// which on a skewed view lands on the far corners instead.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub goals: Vec<FieldMark>,
}

impl FieldRoi {
    /// The outline alone, without the goal marks (which do not change
    /// what the mask lets through).
    pub fn outline(&self) -> Self {
        Self {
            goals: Vec::new(),
            ..self.clone()
        }
    }
}

/// Which camera's image a [`FieldMark`] is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MarkCamera {
    /// The left camera.
    Left,
    /// The right camera.
    Right,
}

/// A spot marked on one camera's image, in normalized `[0,1]` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FieldMark {
    /// The image it is on.
    pub camera: MarkCamera,
    /// Horizontal position, `0` left edge to `1` right edge.
    pub x: f64,
    /// Vertical position, `0` top to `1` bottom.
    pub y: f64,
}

/// A field mask that takes effect partway through a video, e.g. after
/// the camera was moved at half-time.
///
/// A list of these is a schedule: each mask applies from its
/// `start_secs` until the next one starts, and the earliest also covers
/// the time before it (see [`active_field_roi`]).
///
/// ```json
/// { "start_secs": 1830.0, "left": [[0.1, 0.9], ...], "right": [...] }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldRoiChange {
    /// Seconds on the source timeline from which this mask applies.
    pub start_secs: f64,
    /// The mask itself.
    #[serde(flatten)]
    pub roi: FieldRoi,
}

/// The mask in effect at `secs` in a schedule sorted by `start_secs`:
/// the last one starting at or before `secs`, or the first one when
/// `secs` is before all of them. `None` for an empty schedule.
pub fn active_field_roi(changes: &[FieldRoiChange], secs: f64) -> Option<(usize, &FieldRoi)> {
    if changes.is_empty() {
        return None;
    }
    let idx = changes
        .iter()
        .rposition(|c| c.start_secs <= secs)
        .unwrap_or(0);
    Some((idx, &changes[idx].roi))
}

/// Complete calibration data for a stereo match.
///
/// Combines per-camera intrinsics with the relative plane layout.
/// This is everything the stitching pipeline needs to render a panorama.
///
/// # JSON Format
///
/// Compatible with the v1 match JSON format:
/// ```json
/// {
///   "left_uniforms": { "width": 3840, "height": 2160, "fx": 1796.32, ... },
///   "right_uniforms": { "width": 3840, "height": 2160, "fx": 1796.32, ... },
///   "params": { "cameraAxisOffset": 0.24, "intersect": 0.54, ... }
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchCalibration {
    /// Left camera intrinsic parameters.
    #[serde(rename = "left_uniforms")]
    pub left: CameraParams,

    /// Right camera intrinsic parameters.
    #[serde(rename = "right_uniforms")]
    pub right: CameraParams,

    /// 3D plane layout parameters.
    #[serde(rename = "params")]
    pub layout: PlaneLayout,

    /// Rig tilt in radians (forward lean from vertical).
    ///
    /// Computed from IMU accelerometer during calibration. Applied in the
    /// renderer to straighten vertical lines at the panorama edges.
    /// Defaults to 0.0 for backward compatibility with older calibrations.
    #[serde(default)]
    pub rig_tilt: f64,

    /// Rig roll in radians (rotation around the camera axis).
    ///
    /// Corrects for a rig that is not level side-to-side.
    /// Defaults to 0.0 for backward compatibility.
    #[serde(default)]
    pub rig_roll: f64,

    /// Temporal sync offset in frames (positive = right video is ahead).
    ///
    /// Computed from IMU gyro or audio cross-correlation during calibration.
    /// Defaults to 0 for backward compatibility with older calibrations.
    #[serde(default)]
    pub sync_offset: i64,

    /// Optional playing field ROI polygons for per-camera detection filtering.
    ///
    /// When present, detections outside the polygon for their camera are
    /// discarded before reaching the director. This eliminates false positives
    /// from stands, scoreboards, and other non-field areas.
    #[serde(default)]
    pub field_roi: Option<FieldRoi>,

    /// Lens distortion-correction strength applied in the renderer.
    ///
    /// `1.0` = full correction (the modelled lens profile is applied),
    /// `0.0` = correction off (raw fisheye). Persisted so the GUI restores
    /// the user's choice on reload. Defaults to `1.0` for older
    /// calibrations that predate this field, matching prior behaviour.
    #[serde(default = "default_lens_correction_amount")]
    pub lens_correction_amount: f32,

    /// Seam blend width as a fraction of the panorama overlap.
    ///
    /// Controls how wide the feathered transition between the two cameras
    /// is. Persisted so a hand-tuned seam survives save/reload. Defaults to
    /// `0.05` for older calibrations that predate this field, matching the
    /// previous hard-coded renderer default.
    #[serde(default = "default_blend_width")]
    pub blend_width: f32,

    /// Shared-viewpoint camera layout. When present the renderer places
    /// the cameras by these rotations and ignores [`layout`](Self::layout).
    ///
    /// Absent in calibrations that use the two-plane layout, including all
    /// written before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rig: Option<RigLayout>,
}

/// Shared-viewpoint camera layout: both cameras treated as sitting at one
/// point, each turned its own way.
///
/// Each rotation is an axis-angle (Rodrigues) vector in radians taking
/// rig-frame rays into that camera's frame. Both frames are `+X` right,
/// `+Y` up, `-Z` forward, the convention of upstream Reco's `camera-rig`
/// projection, so its calibrations carry over unchanged (see
/// [`MatchCalibration::from_camera_rig_json`]). Rig tilt and roll
/// ([`MatchCalibration::rig_tilt`], [`MatchCalibration::rig_roll`]) level
/// the rig frame as they level the plane layout. Tilt has upstream's sign;
/// roll has the opposite sign of upstream's framing roll (checked on
/// footage: upstream's roll applied as is rolls the picture the wrong way).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigLayout {
    /// Left camera rotation, rig frame to camera frame.
    pub left_rotation: [f64; 3],
    /// Right camera rotation, rig frame to camera frame.
    pub right_rotation: [f64; 3],
}

impl RigLayout {
    /// Matrix of an axis-angle `rotation` (rig frame to camera frame).
    pub fn rotation_matrix(rotation: [f64; 3]) -> nalgebra::Matrix3<f64> {
        nalgebra::Rotation3::new(nalgebra::Vector3::from(rotation)).into_inner()
    }
}

/// Plane layout stored alongside a [`RigLayout`]. Unused while the rig is
/// set; it only keeps the file readable by builds without rig support.
const RIG_PLACEHOLDER_LAYOUT: PlaneLayout = PlaneLayout {
    camera_axis_offset: 0.25,
    intersect: 0.5,
    x_ty: 0.0,
    x_rz: 0.0,
    z_rx: 0.0,
    x_rx: 0.0,
    z_rz: 0.0,
};

/// Upstream Reco calibration document (schema v3), the parts read by
/// [`MatchCalibration::from_camera_rig_json`]. Unknown fields are ignored.
#[derive(Deserialize)]
struct RigFile {
    schema_version: u32,
    lenses: Vec<RigFileLens>,
    projection: RigFileProjection,
    #[serde(default)]
    framing: RigFileFraming,
    #[serde(default)]
    sync_offset: i64,
    #[serde(default)]
    sync_drift_ppm: f64,
}

#[derive(Deserialize)]
struct RigFileLens {
    width: u32,
    height: u32,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    distortion: [f64; 4],
    #[serde(default = "default_lens_correction_amount")]
    correction: f32,
}

#[derive(Deserialize)]
struct RigFileProjection {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    cameras: Vec<RigFileCamera>,
}

#[derive(Deserialize)]
struct RigFileCamera {
    rotation: [f64; 3],
    #[serde(default)]
    seam_bias_rad: f64,
}

#[derive(Deserialize, Default)]
struct RigFileFraming {
    #[serde(default)]
    yaw: f64,
    #[serde(default)]
    tilt: f64,
    #[serde(default)]
    roll: f64,
}

/// Backward-compatible default for [`MatchCalibration::lens_correction_amount`]
/// when loading a calibration written before the field existed.
fn default_lens_correction_amount() -> f32 {
    1.0
}

/// Backward-compatible default for [`MatchCalibration::blend_width`] when
/// loading a calibration written before the field existed.
fn default_blend_width() -> f32 {
    0.05
}

/// Maximum calibration file size (1 MB) to prevent loading unreasonably large files.
const MAX_CALIBRATION_FILE_SIZE: u64 = 1_048_576;

impl MatchCalibration {
    /// Load and validate a calibration from a JSON file.
    ///
    /// Checks file size (max 1 MB), parses JSON, and runs
    /// [`validate`](Self::validate). Returns a descriptive error on any failure.
    pub fn from_file(path: &std::path::Path) -> Result<Self, CalibrationLoadError> {
        use std::io::Read;

        let file = std::fs::File::open(path).map_err(|e| CalibrationLoadError::Io {
            path: path.display().to_string(),
            source: e,
        })?;

        // Read up to MAX+1 bytes atomically. If we get more than MAX bytes,
        // the file is too large. This avoids a TOCTOU race between a separate
        // metadata size check and the actual read.
        let mut json = String::new();
        file.take(MAX_CALIBRATION_FILE_SIZE + 1)
            .read_to_string(&mut json)
            .map_err(|e| CalibrationLoadError::Io {
                path: path.display().to_string(),
                source: e,
            })?;

        if json.len() as u64 > MAX_CALIBRATION_FILE_SIZE {
            return Err(CalibrationLoadError::TooLarge {
                size: json.len() as u64,
                max: MAX_CALIBRATION_FILE_SIZE,
            });
        }

        let value: serde_json::Value =
            serde_json::from_str(&json).map_err(CalibrationLoadError::Parse)?;
        let cal = if value.get("schema_version").is_some() {
            Self::from_camera_rig_json(&json)?
        } else {
            serde_json::from_value(value).map_err(CalibrationLoadError::Parse)?
        };
        cal.validate()?;
        Ok(cal)
    }

    /// Read an upstream Reco calibration (schema v3, two-camera
    /// `camera-rig` projection) as a calibration with a [`RigLayout`].
    ///
    /// Takes the lenses, camera rotations, rig tilt and roll, sync offset
    /// and lens correction. Not carried over, with a warning when set:
    /// per-camera seam bias (the seam is placed by
    /// [`projection::seam`](crate::projection::seam)) and clock drift.
    /// The seam blend width keeps this crate's default, since upstream's is
    /// in different units.
    ///
    /// # Errors
    ///
    /// [`CalibrationLoadError::Parse`] for malformed JSON and
    /// [`CalibrationLoadError::Unsupported`] for documents this layout
    /// can't represent (other schema versions or projections, camera
    /// counts other than two, a framing yaw, or per-lens correction
    /// amounts that differ). The result is validated.
    pub fn from_camera_rig_json(json: &str) -> Result<Self, CalibrationLoadError> {
        let file: RigFile = serde_json::from_str(json).map_err(CalibrationLoadError::Parse)?;
        let unsupported = |why: String| Err(CalibrationLoadError::Unsupported(why));
        if file.schema_version != 3 {
            return unsupported(format!(
                "schema version {} (only 3 is read)",
                file.schema_version
            ));
        }
        if file.projection.kind != "camera-rig" {
            return unsupported(format!(
                "projection '{}' (only 'camera-rig' is read)",
                file.projection.kind
            ));
        }
        if file.lenses.len() != 2 || file.projection.cameras.len() != 2 {
            return unsupported(format!(
                "{} lenses and {} cameras (two of each are needed)",
                file.lenses.len(),
                file.projection.cameras.len()
            ));
        }
        if file.framing.yaw != 0.0 {
            return unsupported(format!(
                "framing yaw {} (only 0 is supported)",
                file.framing.yaw
            ));
        }
        if file.lenses[0].correction != file.lenses[1].correction {
            return unsupported(format!(
                "different lens correction per camera ({} and {})",
                file.lenses[0].correction, file.lenses[1].correction
            ));
        }
        if file
            .projection
            .cameras
            .iter()
            .any(|c| c.seam_bias_rad != 0.0)
        {
            log::warn!(
                "calibration: per-camera seam bias is not used; the seam is placed automatically"
            );
        }
        if file.sync_drift_ppm != 0.0 {
            log::warn!(
                "calibration: clock drift ({} ppm) is not used",
                file.sync_drift_ppm
            );
        }
        let params = |l: &RigFileLens| CameraParams {
            width: l.width,
            height: l.height,
            fx: l.fx,
            fy: l.fy,
            cx: l.cx,
            cy: l.cy,
            d: l.distortion,
        };
        let cal = Self {
            left: params(&file.lenses[0]),
            right: params(&file.lenses[1]),
            layout: RIG_PLACEHOLDER_LAYOUT,
            rig_tilt: file.framing.tilt,
            // Upstream's roll turns the other way from ours (see RigLayout).
            rig_roll: -file.framing.roll,
            sync_offset: file.sync_offset,
            field_roi: None,
            lens_correction_amount: file.lenses[0].correction,
            blend_width: default_blend_width(),
            rig: Some(RigLayout {
                left_rotation: file.projection.cameras[0].rotation,
                right_rotation: file.projection.cameras[1].rotation,
            }),
        };
        cal.validate()?;
        Ok(cal)
    }

    /// Save calibration to a JSON file.
    ///
    /// Uses pretty-printed JSON for human readability.
    pub fn to_file(&self, path: &std::path::Path) -> Result<(), std::io::Error> {
        let json = self.to_json_pretty();
        std::fs::write(path, json)
    }

    /// Serialize to pretty-printed JSON string.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("MatchCalibration is always serializable")
    }

    /// Validates all calibration parameters before they are used by the GPU pipeline.
    ///
    /// Catches malformed values that would otherwise cause GPU hangs, shader
    /// division-by-zero, or excessive memory allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError`] describing the first invalid field found.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        validate_camera_params(&self.left, "left")?;
        validate_camera_params(&self.right, "right")?;
        validate_layout(&self.layout)?;
        if let Some(rig) = &self.rig {
            for (name, rotation) in [
                ("rig.left_rotation", rig.left_rotation),
                ("rig.right_rotation", rig.right_rotation),
            ] {
                if let Some(v) = rotation.iter().find(|v| !v.is_finite()) {
                    return Err(CalibrationError::NonFiniteFloat {
                        field: name.to_string(),
                        value: v.to_string(),
                    });
                }
            }
            if (self.left.width, self.left.height) != (self.right.width, self.right.height) {
                return Err(CalibrationError::RigSizeMismatch {
                    left: (self.left.width, self.left.height),
                    right: (self.right.width, self.right.height),
                });
            }
        }
        if !self.rig_tilt.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: "rig_tilt".to_string(),
                value: self.rig_tilt.to_string(),
            });
        }
        if !self.rig_roll.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: "rig_roll".to_string(),
                value: self.rig_roll.to_string(),
            });
        }
        // blend_width and lens_correction_amount feed the GPU shader; a
        // NaN/inf slipping in from a hand-edited JSON would corrupt the
        // render. Range is clamped at the GUI setters and re-validated by
        // the viewport, so a finiteness gate here matches rig_tilt/roll.
        if !self.blend_width.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: "blend_width".to_string(),
                value: self.blend_width.to_string(),
            });
        }
        if !self.lens_correction_amount.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: "lens_correction_amount".to_string(),
                value: self.lens_correction_amount.to_string(),
            });
        }
        // B-10: reject pathological sync_offset (e.g. i64::MIN) that would
        // hang the decode pairing loop. Bounds-check directly instead of
        // `.abs()` because `i64::MIN.abs()` itself overflows and panics in
        // debug builds.
        if self.sync_offset < -MAX_SYNC_OFFSET_FRAMES || self.sync_offset > MAX_SYNC_OFFSET_FRAMES {
            return Err(CalibrationError::SyncOffsetOutOfRange {
                value: self.sync_offset,
                min: -MAX_SYNC_OFFSET_FRAMES,
                max: MAX_SYNC_OFFSET_FRAMES,
            });
        }
        Ok(())
    }
}

/// Errors from loading a calibration file.
#[derive(Debug, Error)]
pub enum CalibrationLoadError {
    /// File I/O error.
    #[error("cannot read calibration file '{path}': {source}")]
    Io {
        /// Path that failed to read.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// File exceeds the maximum allowed size.
    #[error("calibration file too large ({size} bytes, max {max})")]
    TooLarge {
        /// Actual file size in bytes.
        size: u64,
        /// Maximum allowed size.
        max: u64,
    },
    /// JSON parse error.
    #[error("invalid calibration JSON: {0}")]
    Parse(#[from] serde_json::Error),
    /// Calibration values are invalid.
    #[error("calibration validation failed: {0}")]
    Invalid(#[from] CalibrationError),
    /// A calibration document this build can't represent.
    #[error("unsupported calibration: {0}")]
    Unsupported(String),
}

/// Validates a single camera's intrinsic parameters.
fn validate_camera_params(p: &CameraParams, camera: &'static str) -> Result<(), CalibrationError> {
    // Dimensions: non-zero and within the safe GPU allocation limit
    if p.width == 0 {
        return Err(CalibrationError::ZeroDimension {
            camera,
            field: "width",
            value: p.width,
        });
    }
    if p.height == 0 {
        return Err(CalibrationError::ZeroDimension {
            camera,
            field: "height",
            value: p.height,
        });
    }
    if p.width > MAX_DIM {
        return Err(CalibrationError::DimensionTooLarge {
            camera,
            field: "width",
            value: p.width,
            max: MAX_DIM,
        });
    }
    if p.height > MAX_DIM {
        return Err(CalibrationError::DimensionTooLarge {
            camera,
            field: "height",
            value: p.height,
            max: MAX_DIM,
        });
    }

    // Focal lengths: finite and large enough to avoid division-by-zero
    for (name, val) in [
        (
            if camera == "left" {
                "left.fx"
            } else {
                "right.fx"
            },
            p.fx,
        ),
        (
            if camera == "left" {
                "left.fy"
            } else {
                "right.fy"
            },
            p.fy,
        ),
    ] {
        if !val.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: name.to_owned(),
                value: format!("{val}"),
            });
        }
        if val <= EPSILON {
            return Err(CalibrationError::FocalLengthTooSmall {
                field: name,
                value: val,
                epsilon: EPSILON,
            });
        }
    }

    // Principal point: must be finite (zero is acceptable)
    for (name, val) in [
        (
            if camera == "left" {
                "left.cx"
            } else {
                "right.cx"
            },
            p.cx,
        ),
        (
            if camera == "left" {
                "left.cy"
            } else {
                "right.cy"
            },
            p.cy,
        ),
    ] {
        if !val.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: name.to_owned(),
                value: format!("{val}"),
            });
        }
    }

    // Distortion coefficients: must all be finite
    let d_prefix = if camera == "left" { "left" } else { "right" };
    for (i, coeff) in p.d.iter().enumerate() {
        if !coeff.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: format!("{d_prefix}.d[{i}]"),
                value: format!("{coeff}"),
            });
        }
    }

    Ok(())
}

/// Validates the plane layout parameters.
fn validate_layout(l: &PlaneLayout) -> Result<(), CalibrationError> {
    // camera_axis_offset: must be finite and large enough to avoid zero-vector normalisation
    if !l.camera_axis_offset.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: "params.cameraAxisOffset".to_owned(),
            value: format!("{}", l.camera_axis_offset),
        });
    }
    if l.camera_axis_offset <= EPSILON {
        return Err(CalibrationError::AxisOffsetTooSmall {
            value: l.camera_axis_offset,
            epsilon: EPSILON,
        });
    }

    // intersect: must be finite and within [0.0, 1.0]
    if !l.intersect.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: "params.intersect".to_owned(),
            value: format!("{}", l.intersect),
        });
    }
    if !(0.0..=1.0).contains(&l.intersect) {
        return Err(CalibrationError::IntersectOutOfRange { value: l.intersect });
    }

    // Remaining float fields: finite check only (no magnitude constraint)
    for (name, val) in [
        ("params.xTy", l.x_ty),
        ("params.xRz", l.x_rz),
        ("params.xRx", l.x_rx),
        ("params.zRx", l.z_rx),
        ("params.zRz", l.z_rz),
    ] {
        if !val.is_finite() {
            return Err(CalibrationError::NonFiniteFloat {
                field: name.to_owned(),
                value: format!("{val}"),
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_roi_goals_round_trip_and_stay_out_of_old_json() {
        let plain: FieldRoi = serde_json::from_str(r#"{"left":[[0.1,0.2]],"right":[]}"#).unwrap();
        assert!(plain.goals.is_empty());
        assert!(!serde_json::to_string(&plain).unwrap().contains("goals"));
        let marked: FieldRoi = serde_json::from_str(
            r#"{"left":[[0.1,0.2]],"right":[],"goals":[{"camera":"right","x":0.9,"y":0.7}]}"#,
        )
        .unwrap();
        assert_eq!(
            marked.goals,
            vec![FieldMark {
                camera: MarkCamera::Right,
                x: 0.9,
                y: 0.7
            }]
        );
        assert_eq!(marked.outline(), plain);
    }

    #[test]
    fn active_field_roi_follows_the_schedule() {
        let mask = |x: f64| FieldRoi {
            goals: Vec::new(),
            left: vec![[x, 0.0]],
            right: Vec::new(),
        };
        let changes = vec![
            FieldRoiChange {
                start_secs: 60.0,
                roi: mask(0.1),
            },
            FieldRoiChange {
                start_secs: 1800.0,
                roi: mask(0.2),
            },
        ];
        // Before the first change the first mask applies.
        assert_eq!(active_field_roi(&changes, 0.0).unwrap().0, 0);
        assert_eq!(active_field_roi(&changes, 1799.9).unwrap().0, 0);
        assert_eq!(active_field_roi(&changes, 1800.0).unwrap().0, 1);
        assert_eq!(active_field_roi(&[], 5.0), None);
        // Serialized flat: start_secs next to left/right.
        let json = serde_json::to_value(&changes[1]).unwrap();
        assert_eq!(json["start_secs"], 1800.0);
        assert_eq!(json["left"][0][0], 0.2);
        let back: FieldRoiChange = serde_json::from_value(json).unwrap();
        assert_eq!(back, changes[1]);
    }

    #[test]
    fn parse_v1_calibration_json() {
        let json = r#"{
            "left_uniforms": {
                "width": 3840, "height": 2160,
                "fx": 1796.32, "fy": 1797.22,
                "cx": 1919.37, "cy": 1063.17,
                "d": [0.0342, 0.0677, -0.0741, 0.0299]
            },
            "right_uniforms": {
                "width": 3840, "height": 2160,
                "fx": 1796.32, "fy": 1797.22,
                "cx": 1919.37, "cy": 1063.17,
                "d": [0.0342, 0.0677, -0.0741, 0.0299]
            },
            "params": {
                "cameraAxisOffset": 0.2398,
                "intersect": 0.5446,
                "xTy": 0.00476,
                "xRz": 0.00753,
                "zRx": -0.00431
            }
        }"#;

        let cal: MatchCalibration = serde_json::from_str(json).unwrap();

        assert_eq!(cal.left.width, 3840);
        assert_eq!(cal.left.d.len(), 4);
        assert!((cal.layout.camera_axis_offset - 0.2398).abs() < 1e-4);
        assert!((cal.layout.intersect - 0.5446).abs() < 1e-4);
        // v1 JSON has no field_roi, so it should default to None.
        assert!(cal.field_roi.is_none());
    }

    #[test]
    fn parse_calibration_with_field_roi() {
        let json = r#"{
            "left_uniforms": {
                "width": 3840, "height": 2160,
                "fx": 1796.32, "fy": 1797.22,
                "cx": 1919.37, "cy": 1063.17,
                "d": [0.0342, 0.0677, -0.0741, 0.0299]
            },
            "right_uniforms": {
                "width": 3840, "height": 2160,
                "fx": 1796.32, "fy": 1797.22,
                "cx": 1919.37, "cy": 1063.17,
                "d": [0.0342, 0.0677, -0.0741, 0.0299]
            },
            "params": {
                "cameraAxisOffset": 0.2398,
                "intersect": 0.5446,
                "xTy": 0.00476,
                "xRz": 0.00753,
                "zRx": -0.00431
            },
            "field_roi": {
                "left": [[0.49, 0.90], [0.33, 0.73], [0.42, 0.58]],
                "right": [[0.63, 0.85], [0.78, 0.68], [0.55, 0.60]]
            }
        }"#;

        let cal: MatchCalibration = serde_json::from_str(json).unwrap();
        let roi = cal.field_roi.as_ref().unwrap();
        assert_eq!(roi.left.len(), 3);
        assert_eq!(roi.right.len(), 3);
        assert!((roi.left[0][0] - 0.49).abs() < 1e-6);
        assert!((roi.right[1][1] - 0.68).abs() < 1e-6);
    }

    // --- validation tests ---

    fn valid_cal() -> MatchCalibration {
        MatchCalibration {
            left: CameraParams {
                width: 3840,
                height: 2160,
                fx: 1796.32,
                fy: 1797.22,
                cx: 1919.37,
                cy: 1063.17,
                d: [0.0342, 0.0677, -0.0741, 0.0299],
            },
            right: CameraParams {
                width: 3840,
                height: 2160,
                fx: 1796.32,
                fy: 1797.22,
                cx: 1919.37,
                cy: 1063.17,
                d: [0.0342, 0.0677, -0.0741, 0.0299],
            },
            layout: PlaneLayout {
                camera_axis_offset: 0.2398,
                intersect: 0.5446,
                x_ty: 0.00476,
                x_rz: 0.00753,
                z_rx: -0.00431,
                x_rx: 0.0,
                z_rz: 0.0,
            },
            rig_tilt: 0.0,
            rig_roll: 0.0,
            sync_offset: 0,
            field_roi: None,
            lens_correction_amount: 1.0,
            blend_width: 0.05,
            rig: None,
        }
    }

    #[test]
    fn validate_valid_calibration_passes() {
        assert!(valid_cal().validate().is_ok());
    }

    #[test]
    fn validate_zero_fx_fails() {
        let mut cal = valid_cal();
        cal.left.fx = 0.0;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(err, CalibrationError::FocalLengthTooSmall { .. }),
            "unexpected error variant: {err}"
        );
    }

    #[test]
    fn validate_negative_fx_fails() {
        let mut cal = valid_cal();
        cal.right.fy = -500.0;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(err, CalibrationError::FocalLengthTooSmall { .. }),
            "unexpected error variant: {err}"
        );
    }

    #[test]
    fn validate_nan_in_distortion_fails() {
        let mut cal = valid_cal();
        cal.left.d[2] = f64::NAN;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(err, CalibrationError::NonFiniteFloat { ref field, .. } if field.contains("left.d[2]")),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn validate_inf_in_distortion_fails() {
        let mut cal = valid_cal();
        cal.right.d[0] = f64::INFINITY;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(err, CalibrationError::NonFiniteFloat { .. }),
            "unexpected error variant: {err}"
        );
    }

    #[test]
    fn validate_intersect_above_one_fails() {
        let mut cal = valid_cal();
        cal.layout.intersect = 1.001;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(err, CalibrationError::IntersectOutOfRange { value } if (value - 1.001).abs() < 1e-9),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn validate_intersect_negative_fails() {
        let mut cal = valid_cal();
        cal.layout.intersect = -0.1;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(err, CalibrationError::IntersectOutOfRange { .. }),
            "unexpected error variant: {err}"
        );
    }

    #[test]
    fn validate_zero_width_fails() {
        let mut cal = valid_cal();
        cal.right.width = 0;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(
                err,
                CalibrationError::ZeroDimension {
                    camera: "right",
                    field: "width",
                    ..
                }
            ),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn validate_dimension_too_large_fails() {
        let mut cal = valid_cal();
        cal.left.height = MAX_DIM + 1;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(
                err,
                CalibrationError::DimensionTooLarge {
                    camera: "left",
                    field: "height",
                    ..
                }
            ),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn validate_zero_camera_axis_offset_fails() {
        let mut cal = valid_cal();
        cal.layout.camera_axis_offset = 0.0;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(err, CalibrationError::AxisOffsetTooSmall { .. }),
            "unexpected error variant: {err}"
        );
    }

    #[test]
    fn validate_nan_camera_axis_offset_fails() {
        let mut cal = valid_cal();
        cal.layout.camera_axis_offset = f64::NAN;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(err, CalibrationError::NonFiniteFloat { ref field, .. } if field == "params.cameraAxisOffset"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn validate_nan_blend_width_fails() {
        let mut cal = valid_cal();
        cal.blend_width = f32::NAN;
        let err = cal.validate().unwrap_err();
        assert!(
            matches!(err, CalibrationError::NonFiniteFloat { ref field, .. } if field == "blend_width"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn roundtrip_serialization() {
        let cal = MatchCalibration {
            left: CameraParams {
                width: 1920,
                height: 1080,
                fx: 1000.0,
                fy: 1000.0,
                cx: 960.0,
                cy: 540.0,
                d: [0.0, 0.0, 0.0, 0.0],
            },
            right: CameraParams {
                width: 1920,
                height: 1080,
                fx: 1000.0,
                fy: 1000.0,
                cx: 960.0,
                cy: 540.0,
                d: [0.0, 0.0, 0.0, 0.0],
            },
            field_roi: None,
            layout: PlaneLayout {
                camera_axis_offset: 0.25,
                intersect: 0.5,
                x_ty: 0.0,
                x_rz: 0.0,
                z_rx: 0.0,
                x_rx: 0.0,
                z_rz: 0.0,
            },
            rig_tilt: 0.3,
            rig_roll: -0.12,
            sync_offset: 67,
            // Deliberately non-default (correction off, wide seam) so a
            // dropped field would change the round-tripped value.
            lens_correction_amount: 0.0,
            blend_width: 0.123,
            rig: None,
        };

        let json = serde_json::to_string(&cal).unwrap();
        let parsed: MatchCalibration = serde_json::from_str(&json).unwrap();

        assert_eq!(parsed.left.width, cal.left.width);
        assert!((parsed.layout.intersect - cal.layout.intersect).abs() < f64::EPSILON);
        assert!((parsed.rig_tilt - cal.rig_tilt).abs() < f64::EPSILON);
        assert!((parsed.rig_roll - cal.rig_roll).abs() < f64::EPSILON);
        assert_eq!(parsed.sync_offset, cal.sync_offset);
        assert!((parsed.lens_correction_amount - cal.lens_correction_amount).abs() < f32::EPSILON);
        assert!((parsed.blend_width - cal.blend_width).abs() < f32::EPSILON);
    }

    #[test]
    fn old_calibration_json_without_new_fields_uses_safe_defaults() {
        // A calibration written before lens_correction_amount/blend_width
        // existed must load with the prior behaviour: full correction (1.0)
        // and the 0.05 seam, not 0.0/0.0.
        let mut value = serde_json::to_value(valid_cal()).unwrap();
        let obj = value.as_object_mut().unwrap();
        obj.remove("lens_correction_amount");
        obj.remove("blend_width");

        let parsed: MatchCalibration = serde_json::from_value(value).unwrap();
        assert!((parsed.lens_correction_amount - 1.0).abs() < f32::EPSILON);
        assert!((parsed.blend_width - 0.05).abs() < f32::EPSILON);
    }

    #[test]
    fn validate_rejects_sync_offset_i64_min() {
        // B-10: i64::MIN used to slip through; the validator must reject it.
        // Do NOT use `.abs()` in the implementation because i64::MIN.abs()
        // itself panics on overflow - test proves the bounds-check path works.
        let mut cal = valid_cal();
        cal.sync_offset = i64::MIN;
        let err = cal.validate().expect_err("i64::MIN must be rejected");
        assert!(matches!(err, CalibrationError::SyncOffsetOutOfRange { .. }));
    }

    #[test]
    fn validate_rejects_sync_offset_i64_max() {
        let mut cal = valid_cal();
        cal.sync_offset = i64::MAX;
        let err = cal.validate().expect_err("i64::MAX must be rejected");
        assert!(matches!(err, CalibrationError::SyncOffsetOutOfRange { .. }));
    }

    #[test]
    fn validate_accepts_plausible_sync_offsets() {
        for v in [-10_000_i64, -60, 0, 60, 10_000] {
            let mut cal = valid_cal();
            cal.sync_offset = v;
            cal.validate()
                .unwrap_or_else(|e| panic!("sync_offset={v} must be accepted: {e:?}"));
        }
    }

    #[test]
    fn validate_rejects_sync_offset_just_past_cap() {
        let mut cal = valid_cal();
        cal.sync_offset = 100_001;
        let err = cal.validate().unwrap_err();
        assert!(matches!(err, CalibrationError::SyncOffsetOutOfRange { .. }));
    }

    /// An upstream camera-rig document (trimmed from a real Game 2 file).
    const RIG_V3: &str = r#"{"schema_version": 3,
        "lenses": [
          {"width": 2688, "height": 1520, "fx": 1547.38, "fy": 1546.98, "cx": 1344.0, "cy": 766.8,
           "distortion": [-0.1177, -0.0212, 0.0193, -0.0054], "correction": 1.0},
          {"width": 2688, "height": 1520, "fx": 1523.68, "fy": 1523.28, "cx": 1344.0, "cy": 718.3,
           "distortion": [-0.0725, -0.0503, 0.0227, -0.0008], "correction": 1.0}],
        "projection": {"type": "camera-rig", "cameras": [
          {"rotation": [0.0, -0.6075, 0.0], "seam_bias_rad": 0.0},
          {"rotation": [0.0044, 0.6075, -0.0039], "seam_bias_rad": 0.0}], "blend_width_rad": 0.05},
        "framing": {"yaw": 0.0, "tilt": 0.52, "roll": -0.1486},
        "sync_offset": 3, "sync_drift_ppm": 0.0,
        "metadata": {"saved_at": "2026-12-19T16:03:01Z"}}"#;

    #[test]
    fn reads_upstream_camera_rig_calibration() {
        let cal = MatchCalibration::from_camera_rig_json(RIG_V3).unwrap();
        let rig = cal.rig.as_ref().unwrap();
        assert_eq!(rig.left_rotation, [0.0, -0.6075, 0.0]);
        assert_eq!(rig.right_rotation, [0.0044, 0.6075, -0.0039]);
        assert_eq!((cal.left.fx, cal.right.cy), (1547.38, 718.3));
        assert_eq!(
            (cal.rig_tilt, cal.rig_roll, cal.sync_offset),
            (0.52, 0.1486, 3)
        );
        // Round-trips through this crate's own format.
        let back: MatchCalibration = serde_json::from_str(&cal.to_json_pretty()).unwrap();
        assert_eq!(back.rig, cal.rig);
        // Files without the field keep the plane layout.
        let plain = serde_json::to_string(&MatchCalibration { rig: None, ..cal }).unwrap();
        assert!(!plain.contains("\"rig\""));
    }

    #[test]
    fn rejects_upstream_documents_it_cannot_represent() {
        let bad = [
            RIG_V3.replace("\"schema_version\": 3", "\"schema_version\": 2"),
            RIG_V3.replace("camera-rig", "panini"),
            RIG_V3.replace("\"yaw\": 0.0", "\"yaw\": 0.2"),
            RIG_V3.replacen("\"correction\": 1.0", "\"correction\": 0.5", 1),
            RIG_V3.replacen("\"width\": 2688", "\"width\": 1920", 1),
        ];
        for json in bad {
            assert!(
                MatchCalibration::from_camera_rig_json(&json).is_err(),
                "{json}"
            );
        }
    }
}
