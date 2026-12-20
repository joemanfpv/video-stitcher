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
//! Not carried over from upstream: rig leveling. Upstream levels from IMU
//! data or field corners; without them its tilt and roll come out 0 and
//! must be set by the caller.

use std::sync::atomic::AtomicBool;

use reco_core::calibration::MatchCalibration;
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
