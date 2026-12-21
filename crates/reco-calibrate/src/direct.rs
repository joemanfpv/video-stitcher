//! Direct (pixel-overlap) calibration for the shared-viewpoint rig.
//!
//! Wraps upstream Reco's direct calibrator (the `reco-calibrate` crate of
//! `reco-project/video-stitcher`, vendored unchanged in
//! `third_party/reco-upstream`). It fits both lenses and the camera rotations from overlapping
//! image content alone, with no lens profiles, and checks the fit on frame
//! pairs it did not train on. The result becomes a [`MatchCalibration`]
//! with a [`RigLayout`](reco_core::calibration::RigLayout), read through
//! [`MatchCalibration::from_camera_rig_json`] so there is one conversion
//! path for upstream calibrations.
//!
//! Rig leveling: upstream levels from IMU data or field corners. The fit
//! itself gets neither, so its tilt and roll come out 0;
//! [`level_from_corners`] levels a fitted rig afterwards from four floor
//! corners marked on the camera images, using upstream's closed-form
//! solution.

use std::sync::atomic::AtomicBool;

use reco_core::calibration::{MarkCamera, MatchCalibration};
use reco_core::detect::detector::CameraId;
use reco_core::projection::camera_ray_in_rig;
use reco_core::render::scene::SceneGeometry;
use reco_core::source::YuvFrame;

use crate::CalibrateError;

/// The fitted calibration and upstream's own verdict on it.
#[derive(Debug, Clone)]
pub struct DirectCalibration {
    /// Calibration with a shared-viewpoint rig layout. Tilt and roll are
    /// whatever upstream derived (0 without leveling data).
    pub calibration: MatchCalibration,
    /// `None` when the held-out checks confirmed the fit; otherwise why
    /// the fit needs a person to look at it before use.
    pub needs_review: Option<String>,
    /// Frame pairs used for fitting (the rest were held-out checks).
    pub frames_used: usize,
    /// Held-out pair checks: verified matches and median / 95th-percentile
    /// displacement in pixels at a 960-pixel longest edge.
    pub checks: Vec<OverlapCheck>,
}

/// One held-out pair check (see [`DirectCalibration::checks`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlapCheck {
    /// Bidirectionally verified patch matches.
    pub matches: usize,
    /// Median displacement in pixels (960-pixel longest edge).
    pub median_pixels: Option<f64>,
    /// 95th-percentile displacement in the same units.
    pub p95_pixels: Option<f64>,
}

/// Calibrate from synchronized frame pairs (left, right).
///
/// Upstream fits on the first pair and checks the fit on the others, so
/// several pairs spread across the recording are needed for a confirmed
/// result. Upstream bounds the work to 16 pairs and a 60-second deadline;
/// setting `interrupted` cancels it.
///
/// # Errors
///
/// [`CalibrateError::InvalidBuffer`] / [`CalibrateError::InvalidDimensions`]
/// for malformed frames, and [`CalibrateError::Direct`] when upstream
/// finds no alignment or its result can't be represented here.
pub fn calibrate_direct(
    frames: &[(YuvFrame, YuvFrame)],
    interrupted: &AtomicBool,
) -> Result<DirectCalibration, CalibrateError> {
    let luma = frames
        .iter()
        .map(|(l, r)| Ok((to_luma(l)?, to_luma(r)?)))
        .collect::<Result<Vec<_>, CalibrateError>>()?;

    let result = upstream_calibrate::calibrate(&luma, [None, None], None, interrupted)
        .map_err(|e| CalibrateError::Direct(e.to_string()))?;

    let calibration = MatchCalibration::from_camera_rig_json(&result.calibration.to_json_pretty())
        .map_err(|e| CalibrateError::Direct(format!("converting the result: {e}")))?;
    let needs_review = match result.assessment {
        upstream_calibrate::CalibrationAssessment::Confirmed => None,
        upstream_calibrate::CalibrationAssessment::NeedsReview { reason, .. } => Some(reason),
    };
    let checks = result
        .overlap_checks
        .iter()
        .map(|c| OverlapCheck {
            matches: c.matches,
            median_pixels: c.median_pixels,
            p95_pixels: c.p95_pixels,
        })
        .collect();
    Ok(DirectCalibration {
        calibration,
        needs_review,
        frames_used: result.frames_used,
        checks,
    })
}

/// Rig tilt and roll measured from floor corners (see [`level_from_corners`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigLevel {
    /// Rig tilt in radians, for [`MatchCalibration::rig_tilt`].
    pub tilt: f64,
    /// Rig roll in radians, for [`MatchCalibration::rig_roll`] (the opposite
    /// sign of upstream's framing roll, see `RigLayout`).
    pub roll: f64,
    /// How far the marked shape is from a rectangle, in degrees between
    /// its two pairs of sides as they would lie on the floor (0 for a
    /// perfect rectangle). A few degrees means a corner is off.
    pub squareness_error_deg: f64,
}

/// Level a camera-rig calibration from four corners of any rectangle on
/// the floor (the court, half court, the key...), each marked on either
/// camera's image as normalized `[0, 1]` coordinates, in any order.
///
/// The floor's vanishing directions give its normal in the rig frame, and
/// from that tilt and roll (upstream's closed-form leveling). The shape's
/// size and proportions don't matter, and the corners need not be in the
/// overlap.
///
/// # Errors
///
/// [`CalibrateError::InvalidConfig`] when `cal` has no rig layout or a
/// corner is outside the lens model, and [`CalibrateError::Direct`] when
/// the four corners don't form a rectangle seen from above.
pub fn level_from_corners(
    cal: &MatchCalibration,
    corners: &[(MarkCamera, [f64; 2]); 4],
) -> Result<RigLevel, CalibrateError> {
    if cal.rig.is_none() {
        return Err(CalibrateError::InvalidConfig(
            "leveling from corners needs a camera-rig calibration".into(),
        ));
    }
    let aspect = cal.left.width as f32 / cal.left.height.max(1) as f32;
    let scene = SceneGeometry::from_calibration(cal, aspect);
    let mut rays = [nalgebra::Vector3::zeros(); 4];
    for (i, (camera, [x, y])) in corners.iter().enumerate() {
        let id = match camera {
            MarkCamera::Left => CameraId::Left,
            MarkCamera::Right => CameraId::Right,
        };
        rays[i] = camera_ray_in_rig(id, *x, *y, cal, &scene).ok_or_else(|| {
            CalibrateError::InvalidConfig(format!(
                "corner {} ({x:.3}, {y:.3}) is outside the {camera:?} lens model",
                i + 1
            ))
        })?;
    }

    // Upstream wants them ordered [far left, far right, near right, near
    // left]. Every labelling it accepts names the same floor plane (the
    // horizon check fixes which side is up), so tilt and roll agree; only
    // the yaw differs, which a rig calibration does not use.
    let mut last_error = String::new();
    for order in ORDERINGS {
        let ordered = order.map(|i| rays[i]);
        match upstream_calibrate::level_framing_from_rays(ordered) {
            Ok(level) => {
                return Ok(RigLevel {
                    tilt: level.framing.tilt,
                    roll: -level.framing.roll,
                    squareness_error_deg: level.orthogonality_error_rad.abs().to_degrees(),
                });
            }
            Err(e) => last_error = e.to_string(),
        }
    }
    Err(CalibrateError::Direct(format!(
        "the four corners don't form a rectangle on the floor ({last_error})"
    )))
}

/// All 24 orders of four corners.
const ORDERINGS: [[usize; 4]; 24] = [
    [0, 1, 2, 3],
    [0, 1, 3, 2],
    [0, 2, 1, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [0, 3, 2, 1],
    [1, 0, 2, 3],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 2, 3, 0],
    [1, 3, 0, 2],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 0, 3, 1],
    [2, 1, 0, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [2, 3, 1, 0],
    [3, 0, 1, 2],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 1, 2, 0],
    [3, 2, 0, 1],
    [3, 2, 1, 0],
];

/// The luma plane of `frame` in upstream's frame type.
fn to_luma(frame: &YuvFrame) -> Result<upstream_calibrate::LumaFrame, CalibrateError> {
    if frame.width == 0 || frame.height == 0 {
        return Err(CalibrateError::InvalidDimensions {
            width: frame.width,
            height: frame.height,
        });
    }
    let expected = frame.width as usize * frame.height as usize;
    if frame.y.len() != expected {
        return Err(CalibrateError::InvalidBuffer {
            expected,
            got: frame.y.len(),
        });
    }
    Ok(upstream_calibrate::LumaFrame {
        y: frame.y.clone(),
        width: frame.width,
        height: frame.height,
        timestamp_us: frame.timestamp_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::{CameraParams, PlaneLayout, RigLayout};

    /// A Game 2-like rig: two 2688x1520 cameras about 70 degrees apart.
    fn rig_calibration() -> MatchCalibration {
        let cam = |fx: f64, cy: f64, d: [f64; 4]| CameraParams {
            width: 2688,
            height: 1520,
            fx,
            fy: fx,
            cx: 1344.0,
            cy,
            d,
        };
        MatchCalibration {
            left: cam(1550.0, 768.0, [-0.12, -0.02, 0.02, -0.005]),
            right: cam(1526.0, 721.0, [-0.08, -0.04, 0.02, -0.004]),
            layout: PlaneLayout {
                camera_axis_offset: 0.25,
                intersect: 0.5,
                x_ty: 0.0,
                x_rz: 0.0,
                z_rx: 0.0,
                x_rx: 0.0,
                z_rz: 0.0,
            },
            rig_tilt: 0.0,
            rig_roll: 0.0,
            sync_offset: 0,
            field_roi: None,
            lens_correction_amount: 1.0,
            blend_width: 0.05,
            rig: Some(RigLayout {
                left_rotation: [0.0, -0.607, 0.0],
                right_rotation: [0.005, 0.607, -0.004],
            }),
        }
    }

    /// Where a rig-frame direction lands on a camera image, or `None`
    /// when it is outside that image. Brute-force inverse of
    /// `camera_ray_in_rig` (Gauss-Newton), so the test needs no second
    /// lens model.
    fn image_point(
        cal: &MatchCalibration,
        camera: MarkCamera,
        want: nalgebra::Vector3<f64>,
    ) -> Option<[f64; 2]> {
        let id = match camera {
            MarkCamera::Left => CameraId::Left,
            MarkCamera::Right => CameraId::Right,
        };
        let scene = SceneGeometry::from_calibration(cal, 2688.0 / 1520.0);
        let ray = |p: [f64; 2]| camera_ray_in_rig(id, p[0], p[1], cal, &scene);
        let mut p = [0.5, 0.5];
        for _ in 0..50 {
            let r = ray(p)?;
            let e = want - r;
            let h = 1e-6;
            let jx = (ray([p[0] + h, p[1]])? - r) / h;
            let jy = (ray([p[0], p[1] + h])? - r) / h;
            let j = nalgebra::Matrix3x2::from_columns(&[jx, jy]);
            let step = (j.transpose() * j).try_inverse()? * j.transpose() * e;
            p = [p[0] + step[0], p[1] + step[1]];
        }
        let inside = (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]);
        (inside && (ray(p)? - want).norm() < 1e-6).then_some(p)
    }

    #[test]
    fn levels_a_tilted_rolled_rig_from_floor_corners() {
        let cal = rig_calibration();
        let (tilt, roll) = (0.35_f64, -0.04_f64);
        // Upstream's convention: world to rig = Rx(tilt) * Rz(roll) (yaw 0).
        let world_to_rig = nalgebra::Rotation3::from_axis_angle(&nalgebra::Vector3::x_axis(), tilt)
            * nalgebra::Rotation3::from_axis_angle(&nalgebra::Vector3::z_axis(), roll);
        // A half court seen from 4 m up: 28 m wide, 6 to 20 m away.
        let floor = |x: f64, z: f64| world_to_rig * nalgebra::Vector3::new(x, -4.0, -z).normalize();
        let world = [
            floor(-14.0, 20.0),
            floor(14.0, 20.0),
            floor(14.0, 6.0),
            floor(-14.0, 6.0),
        ];
        let mut corners = Vec::new();
        for ray in world {
            let marked = [MarkCamera::Left, MarkCamera::Right]
                .into_iter()
                .find_map(|cam| image_point(&cal, cam, ray).map(|p| (cam, p)))
                .expect("every corner is seen by a camera");
            corners.push(marked);
        }
        // Marked in a shuffled order: the order must not matter.
        let corners = [corners[2], corners[0], corners[3], corners[1]];
        let level = level_from_corners(&cal, &corners).unwrap();
        assert!((level.tilt - tilt).abs() < 1e-4, "tilt {}", level.tilt);
        // Our roll turns the other way from upstream's.
        assert!((level.roll + roll).abs() < 1e-4, "roll {}", level.roll);
        assert!(level.squareness_error_deg < 0.01);
    }

    #[test]
    fn corner_leveling_rejects_bad_input() {
        let mut cal = rig_calibration();
        // Two corners on the same spot: no rectangle.
        let corners = [
            (MarkCamera::Left, [0.2, 0.8]),
            (MarkCamera::Left, [0.2, 0.8]),
            (MarkCamera::Left, [0.6, 0.7]),
            (MarkCamera::Right, [0.5, 0.8]),
        ];
        assert!(matches!(
            level_from_corners(&cal, &corners),
            Err(CalibrateError::Direct(_))
        ));
        cal.rig = None;
        assert!(matches!(
            level_from_corners(&cal, &corners),
            Err(CalibrateError::InvalidConfig(_))
        ));
    }

    fn frame(width: u32, height: u32, len: usize) -> YuvFrame {
        YuvFrame {
            y: vec![0; len],
            u: Vec::new(),
            v: Vec::new(),
            width,
            height,
            timestamp_us: 7,
        }
    }

    #[test]
    fn luma_keeps_the_y_plane_and_timestamp() {
        let l = to_luma(&frame(4, 2, 8)).unwrap();
        assert_eq!((l.width, l.height, l.y.len(), l.timestamp_us), (4, 2, 8, 7));
    }

    #[test]
    fn malformed_frames_are_rejected_before_upstream() {
        assert!(matches!(
            to_luma(&frame(0, 2, 0)),
            Err(CalibrateError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            to_luma(&frame(4, 2, 7)),
            Err(CalibrateError::InvalidBuffer { .. })
        ));
    }

    #[test]
    fn featureless_frames_fail_cleanly() {
        let pair = (frame(64, 36, 64 * 36), frame(64, 36, 64 * 36));
        let r = calibrate_direct(&[pair.clone(), pair], &AtomicBool::new(false));
        assert!(matches!(r, Err(CalibrateError::Direct(_))), "{r:?}");
    }
}
