//! Where panorama directions land in a rendered view, computed on the CPU
//! with the renderer's own view maths (rig tilt and roll, picture height).
//!
//! For consumers that plan or draw against the output frame without a GPU
//! pipeline - e.g. a camera planner checking that a field end is inside the
//! frame it will render.

use crate::calibration::MatchCalibration;
use crate::detect::director::ViewportPosition;
use crate::render::renderer::{project_direction, validate_vertical_scale};
use crate::render::scene::SceneGeometry;
use crate::render::viewport::{ResolvedViewport, ViewportConfig};

/// Projects panorama directions into views rendered for one match at one
/// output shape.
#[derive(Debug, Clone)]
pub struct ViewProjector {
    scene: SceneGeometry,
    rig_tilt: f32,
    rig_roll: f32,
    aspect: f32,
    vertical_scale: f32,
}

/// Why a [`ViewProjector`] can't be made.
#[derive(Debug, Clone, PartialEq)]
pub enum ViewProjectorError {
    /// The output aspect (width / height) is not a positive number.
    Aspect(f32),
    /// The picture height scale is out of range (see
    /// [`validate_vertical_scale`]).
    VerticalScale(String),
}

impl std::fmt::Display for ViewProjectorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Aspect(a) => write!(f, "output aspect must be positive, got {a}"),
            Self::VerticalScale(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ViewProjectorError {}

impl ViewProjector {
    /// For `calibration`'s rig, an output of width / height `aspect` and
    /// the renderer's picture height scale `vertical_scale` (1 =
    /// unchanged).
    pub fn from_calibration(
        calibration: &MatchCalibration,
        aspect: f32,
        vertical_scale: f32,
    ) -> Result<Self, ViewProjectorError> {
        if !(aspect.is_finite() && aspect > 0.0) {
            return Err(ViewProjectorError::Aspect(aspect));
        }
        validate_vertical_scale(vertical_scale)
            .map_err(|e| ViewProjectorError::VerticalScale(e.to_string()))?;
        let cam_aspect = calibration.left.width as f32 / calibration.left.height.max(1) as f32;
        Ok(Self {
            scene: SceneGeometry::from_calibration(calibration, cam_aspect),
            rig_tilt: calibration.rig_tilt as f32,
            rig_roll: calibration.rig_roll as f32,
            aspect,
            vertical_scale,
        })
    }

    /// Where the panorama direction (`yaw`, `pitch`, radians, as
    /// [`camera_to_panorama`](crate::projection::camera_to_panorama) gives
    /// it) appears in the view a stitch session renders for a panner pose
    /// looking along (`view_yaw`, `view_pitch`, radians, in the same
    /// panorama frame) with vertical FOV `fov_degrees`: normalized
    /// coordinates (x right, y down; `[0, 1]` is on screen), or `None`
    /// behind the view.
    pub fn project(
        &self,
        view_yaw: f32,
        view_pitch: f32,
        fov_degrees: f32,
        yaw: f32,
        pitch: f32,
    ) -> Option<(f32, f32)> {
        let cam = crate::projection::VirtualCamera::new(&self.scene.camera_position);
        let (render_yaw, render_pitch) = crate::lens::rig_correction::world_to_render_pose(
            &cam,
            view_yaw,
            view_pitch,
            self.rig_tilt,
            self.rig_roll,
        );
        let viewport = ResolvedViewport {
            config: ViewportConfig {
                fov_degrees,
                rig_tilt: self.rig_tilt,
                rig_roll: self.rig_roll,
                ..Default::default()
            },
            position: ViewportPosition {
                yaw: render_yaw,
                pitch: render_pitch,
                fov_degrees: Some(fov_degrees),
            },
            frame_rotation: [0.0; 3],
        };
        project_direction(
            &self.scene,
            &viewport,
            self.aspect,
            self.vertical_scale,
            yaw,
            pitch,
        )
    }

    /// The output aspect (width / height) this projector was made for.
    pub fn aspect(&self) -> f32 {
        self.aspect
    }

    /// The picture height scale this projector was made for.
    pub fn vertical_scale(&self) -> f32 {
        self.vertical_scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{CameraParams, PlaneLayout};

    fn calibration(rig_tilt: f64, rig_roll: f64) -> MatchCalibration {
        let cam = CameraParams {
            width: 1920,
            height: 1080,
            fx: 900.0,
            fy: 900.0,
            cx: 960.0,
            cy: 540.0,
            d: [0.0; 4],
        };
        MatchCalibration {
            left: cam.clone(),
            right: cam,
            layout: PlaneLayout {
                camera_axis_offset: 0.24,
                intersect: 0.54,
                x_ty: 0.0,
                x_rz: 0.0,
                z_rx: 0.0,
                x_rx: 0.0,
                z_rz: 0.0,
            },
            rig_tilt,
            rig_roll,
            sync_offset: 0,
            field_roi: None,
            lens_correction_amount: 1.0,
            blend_width: 0.05,
            rig: None,
        }
    }

    #[test]
    fn view_centre_is_mid_screen_and_higher_yaw_is_left() {
        let p = ViewProjector::from_calibration(&calibration(0.0, 0.0), 16.0 / 9.0, 1.0).unwrap();
        let (x, y) = p.project(0.3, -0.1, 40.0, 0.3, -0.1).unwrap();
        assert!((x - 0.5).abs() < 1e-4 && (y - 0.5).abs() < 1e-4, "{x} {y}");
        let (x, _) = p.project(0.3, -0.1, 40.0, 0.4, -0.1).unwrap();
        assert!(x < 0.5, "higher yaw shows left of centre: {x}");
    }

    #[test]
    fn a_lower_picture_narrows_the_view_sideways() {
        let cal = calibration(0.0, 0.0);
        let full = ViewProjector::from_calibration(&cal, 16.0 / 9.0, 1.0).unwrap();
        let low = ViewProjector::from_calibration(&cal, 16.0 / 9.0, 0.8).unwrap();
        let (a, _) = full.project(0.0, 0.0, 40.0, 0.5, 0.0).unwrap();
        let (b, _) = low.project(0.0, 0.0, 40.0, 0.5, 0.0).unwrap();
        // Same direction, further from the centre in the lower picture.
        assert!((0.5 - b) > (0.5 - a) * 1.2, "{a} vs {b}");
    }

    #[test]
    fn rejects_bad_shapes() {
        let cal = calibration(0.0, 0.0);
        assert!(matches!(
            ViewProjector::from_calibration(&cal, 0.0, 1.0),
            Err(ViewProjectorError::Aspect(_))
        ));
        assert!(ViewProjector::from_calibration(&cal, 1.5, -1.0).is_err());
        // A tilted rig still puts the view centre mid-screen.
        let p = ViewProjector::from_calibration(&calibration(0.5, 0.0), 1.5, 1.0).unwrap();
        let (x, y) = p.project(0.7, -0.2, 50.0, 0.7, -0.2).unwrap();
        assert!((x - 0.5).abs() < 1e-3 && (y - 0.5).abs() < 1e-3, "{x} {y}");
    }
}
