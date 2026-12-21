//! 3D scene model: two camera planes and a virtual camera.
//!
//! Replicates the v1 Three.js geometric model in Rust. Two textured
//! planes are arranged in an L-shape, and a virtual camera at the
//! corner renders the stitched panoramic view.
//!
//! ## Coordinate System
//!
//! ```text
//!          Z (up in plane space)
//!          │
//!          │  ┌──────────┐
//!          │  │  Left     │  (X-Z plane, faces +X direction)
//!          │  │  Camera   │
//!          └──┼──────────┐│──── X
//!             │  Right   ││
//!             │  Camera  ││
//!             └──────────┘│
//!                         │
//!   Camera at [d, 0, d] where d = camera_axis_offset
//! ```

use crate::calibration::{CameraParams, MatchCalibration, PlaneLayout, RigLayout};
use nalgebra::{Matrix3, Matrix4, Translation3, UnitQuaternion, Vector3, Vector4};

/// Virtual camera eye for a [`RigLayout`] scene, `[RIG_EYE, 0, RIG_EYE]`.
/// Only its direction matters: it sets the panorama's forward axis (see
/// `VirtualCamera`), the same one the plane layout uses.
const RIG_EYE: f64 = 0.25;

/// The rotation from a [`RigLayout`]'s rig frame (+X right, +Y up, -Z
/// forward) to the world frame of a rig scene, whose virtual camera eye
/// sits at `[RIG_EYE, 0, RIG_EYE]` looking at the origin.
pub fn rig_to_world() -> Matrix3<f64> {
    let eye = Vector3::new(RIG_EYE, 0.0, RIG_EYE);
    let forward = -eye.normalize();
    let up = Vector3::y();
    let right_axis = forward.cross(&up).normalize();
    Matrix3::from_columns(&[right_axis, up, -forward])
}

/// Computed 3D positions and rotations for the two camera planes.
///
/// Derived from a [`PlaneLayout`] by applying the intersection offset
/// and rotation corrections.
#[derive(Debug, Clone)]
pub struct SceneGeometry {
    /// Left plane position `[x, y, z]`.
    pub left_position: [f32; 3],
    /// Left plane rotation `[rx, ry, rz]` in radians.
    pub left_rotation: [f32; 3],
    /// Right plane position `[x, y, z]`.
    pub right_position: [f32; 3],
    /// Right plane rotation `[rx, ry, rz]` in radians.
    pub right_rotation: [f32; 3],
    /// Virtual camera position `[x, y, z]`.
    pub camera_position: [f32; 3],
    /// Plane width (normalized to 1.0).
    pub plane_width: f32,
    /// Plane aspect ratio (width / height), default 16:9.
    pub plane_aspect: f32,
    /// Explicit `[left, right]` plane model matrices for a [`RigLayout`]
    /// scene; the position and rotation fields above then only describe
    /// them (plane centres, zero rotations).
    pub rig_models: Option<[Matrix4<f32>; 2]>,
}

impl SceneGeometry {
    /// Compute the 3D scene geometry from a plane layout.
    ///
    /// Uses the deprecated [`PLANE_ASPECT`](crate::render::renderer::PLANE_ASPECT)
    /// constant (16:9). Prefer [`from_layout_with_aspect`](Self::from_layout_with_aspect)
    /// for new code, passing the actual camera aspect ratio.
    #[deprecated(
        since = "0.1.0",
        note = "use `from_layout_with_aspect` with the camera's actual aspect ratio instead"
    )]
    pub fn from_layout(layout: &PlaneLayout) -> Self {
        #[allow(deprecated)]
        Self::from_layout_with_aspect(layout, super::renderer::PLANE_ASPECT)
    }

    /// Compute the 3D scene geometry from a plane layout with an explicit
    /// aspect ratio.
    ///
    /// `aspect` is `width / height` of the camera frames (e.g. 16/9 for
    /// 1920x1080, or the actual ratio from [`CameraParams`](crate::calibration::CameraParams)).
    ///
    /// This mirrors the v1 `VideoPlane` component positioning:
    /// - Left plane: `position = [0, 0, (w/2) × (1 - intersect)]`,
    ///   `rotation = [zRx, π/2, zRz]`
    /// - Right plane: `position = [(w/2) × (1 - intersect), xTy, 0]`,
    ///   `rotation = [xRx, 0, xRz]`
    pub fn from_layout_with_aspect(layout: &PlaneLayout, aspect: f32) -> Self {
        let plane_width: f32 = 1.0;
        let half_offset = (plane_width / 2.0) * (1.0 - layout.intersect as f32);

        Self {
            left_position: [0.0, 0.0, half_offset],
            left_rotation: [
                layout.z_rx as f32,
                std::f32::consts::FRAC_PI_2,
                layout.z_rz as f32,
            ],
            right_position: [half_offset, layout.x_ty as f32, 0.0],
            right_rotation: [layout.x_rx as f32, 0.0, layout.x_rz as f32],
            camera_position: [
                layout.camera_axis_offset as f32,
                0.0,
                layout.camera_axis_offset as f32,
            ],
            plane_width,
            plane_aspect: aspect,
            rig_models: None,
        }
    }

    /// The scene `calibration` renders with: its [`RigLayout`] when it has
    /// one, its plane layout otherwise. `aspect` is the camera frames'
    /// `width / height`.
    pub fn from_calibration(calibration: &MatchCalibration, aspect: f32) -> Self {
        match &calibration.rig {
            Some(rig) => Self::from_rig(rig, &calibration.left, &calibration.right, aspect),
            None => Self::from_layout_with_aspect(&calibration.layout, aspect),
        }
    }

    /// Scene for a shared-viewpoint rig: each camera's undistorted picture
    /// lies on a plane square to its optical axis, placed so the virtual
    /// camera eye is that camera's centre of projection. Seen from the eye,
    /// every plane point then lies along exactly the ray its camera pixel
    /// saw, so the two pictures agree everywhere in the overlap (for
    /// distant scenery; nearby objects still show the lenses' real
    /// separation).
    ///
    /// The plane shader maps plane UV `u` to the pinhole coordinate
    /// `(u - cx) / fx` (normalized intrinsics), and a unit-wide plane spans
    /// two UV units. A plane at distance `fx / 2` from the eye therefore
    /// matches angles horizontally; the vertical plane axis is scaled by
    /// `fx * aspect / fy` to match them vertically too.
    pub fn from_rig(
        rig: &RigLayout,
        left: &CameraParams,
        right: &CameraParams,
        aspect: f32,
    ) -> Self {
        let eye = Vector3::new(RIG_EYE, 0.0, RIG_EYE);
        let rig_to_world = rig_to_world();

        let plane = |rotation: [f64; 3], p: &CameraParams| {
            let cam_to_world = rig_to_world * RigLayout::rotation_matrix(rotation).transpose();
            let (cam_right, cam_up, cam_back) = (
                cam_to_world.column(0).into_owned(),
                cam_to_world.column(1).into_owned(),
                cam_to_world.column(2).into_owned(),
            );
            let fx = p.fx / p.width as f64;
            let fy = p.fy / p.height as f64;
            let cx = p.cx / p.width as f64;
            let cy = p.cy / p.height as f64;
            let dist = fx / 2.0;
            let up_scale = fx * aspect as f64 / fy;
            let centre = eye - cam_back * dist
                + cam_right * (dist * (0.5 - cx) / fx)
                + cam_up * (dist * (cy - 0.5) / fy);
            let m = Matrix4::from_columns(&[
                cam_right.push(0.0),
                (cam_up * up_scale).push(0.0),
                cam_back.push(0.0),
                Vector4::new(centre.x, centre.y, centre.z, 1.0),
            ]);
            (m.cast::<f32>(), centre.cast::<f32>())
        };
        let (left_model, left_centre) = plane(rig.left_rotation, left);
        let (right_model, right_centre) = plane(rig.right_rotation, right);
        let eye = eye.cast::<f32>();

        Self {
            left_position: left_centre.into(),
            left_rotation: [0.0; 3],
            right_position: right_centre.into(),
            right_rotation: [0.0; 3],
            camera_position: eye.into(),
            plane_width: 1.0,
            plane_aspect: aspect,
            rig_models: Some([left_model, right_model]),
        }
    }

    /// Model matrix for the left camera plane.
    ///
    /// The z-plane base rotation is π/2 around Y (faces sideways).
    /// `z_rx` is applied as a post-rotation around X so it acts as
    /// a roll around the plane's final normal. `z_rz` is applied
    /// as a pre-rotation (tilt correction).
    pub fn model_matrix_left(&self) -> Matrix4<f32> {
        if let Some([left, _]) = self.rig_models {
            return left;
        }
        let t = Translation3::new(
            self.left_position[0],
            self.left_position[1],
            self.left_position[2],
        );
        // Base: π/2 Y rotation + z_rz tilt
        let base = UnitQuaternion::from_euler_angles(
            0.0,
            self.left_rotation[1], // π/2
            self.left_rotation[2], // z_rz
        );
        // Post-rotate: z_rx as roll around X (the plane's final normal)
        let roll = UnitQuaternion::from_euler_angles(
            self.left_rotation[0], // z_rx
            0.0,
            0.0,
        );
        let r = roll * base;
        t.to_homogeneous() * r.to_homogeneous()
    }

    /// Model matrix for the right camera plane.
    pub fn model_matrix_right(&self) -> Matrix4<f32> {
        if let Some([_, right]) = self.rig_models {
            return right;
        }
        let t = Translation3::new(
            self.right_position[0],
            self.right_position[1],
            self.right_position[2],
        );
        let r = UnitQuaternion::from_euler_angles(
            self.right_rotation[0],
            self.right_rotation[1],
            self.right_rotation[2],
        );
        t.to_homogeneous() * r.to_homogeneous()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::PlaneLayout;

    #[test]
    fn geometry_from_default_layout() {
        let layout = PlaneLayout {
            camera_axis_offset: 0.25,
            intersect: 0.5,
            x_ty: 0.0,
            x_rz: 0.0,
            z_rx: 0.0,
            x_rx: 0.0,
            z_rz: 0.0,
        };

        let geom = SceneGeometry::from_layout_with_aspect(&layout, 16.0 / 9.0);

        // Half offset = 0.5 * (1 - 0.5) = 0.25
        assert!((geom.left_position[2] - 0.25).abs() < 1e-5);
        assert!((geom.right_position[0] - 0.25).abs() < 1e-5);
        assert!((geom.camera_position[0] - 0.25).abs() < 1e-5);
        assert!((geom.camera_position[2] - 0.25).abs() < 1e-5);
        assert!((geom.plane_aspect - 16.0 / 9.0).abs() < 1e-5);
    }

    #[test]
    fn geometry_with_corrections() {
        let layout = PlaneLayout {
            camera_axis_offset: 0.24,
            intersect: 0.55,
            x_ty: 0.005,
            x_rz: 0.008,
            z_rx: -0.004,
            x_rx: 0.0,
            z_rz: 0.0,
        };

        let geom = SceneGeometry::from_layout_with_aspect(&layout, 16.0 / 9.0);

        // Right plane should have the xTy correction
        assert!((geom.right_position[1] - 0.005).abs() < 1e-5);
        // Rotations should be applied
        assert!((geom.right_rotation[2] - 0.008).abs() < 1e-5);
        assert!((geom.left_rotation[0] - (-0.004)).abs() < 1e-5);
    }

    /// A rig scene puts every camera pixel along the ray that camera saw,
    /// as seen from the virtual camera eye.
    #[test]
    fn rig_plane_points_lie_along_camera_rays() {
        let cam = |cx: f64, cy: f64| CameraParams {
            width: 2688,
            height: 1520,
            fx: 1547.0,
            fy: 1530.0,
            cx,
            cy,
            d: [0.0; 4],
        };
        let rig = RigLayout {
            left_rotation: [0.0, -0.6, 0.0],
            right_rotation: [0.01, 0.6, -0.02],
        };
        let (left, right) = (cam(1344.0, 766.0), cam(1300.0, 718.0));
        let aspect = 2688.0 / 1520.0;
        let geom = SceneGeometry::from_rig(&rig, &left, &right, aspect);
        let eye = Vector3::from(geom.camera_position).cast::<f64>();

        let forward = -eye.normalize();
        let right_axis = forward.cross(&Vector3::y()).normalize();
        let rig_to_world = Matrix3::from_columns(&[right_axis, Vector3::y(), -forward]);

        for (model, rotation, p) in [
            (geom.model_matrix_left(), rig.left_rotation, &left),
            (geom.model_matrix_right(), rig.right_rotation, &right),
        ] {
            let cam_to_world = rig_to_world * RigLayout::rotation_matrix(rotation).transpose();
            for (u, v) in [(0.5f64, 0.5f64), (0.0, 0.0), (1.0, 0.2), (0.3, 1.0)] {
                // Plane-local point of shader UV (u, v), as `quad_vertices`.
                let tex = ((u + 0.5) / 2.0, (v + 0.5) / 2.0);
                let local = Vector4::new(tex.0 - 0.5, (0.5 - tex.1) / aspect as f64, 0.0, 1.0);
                let world = (model.cast::<f64>() * local).xyz();
                let seen = (world - eye).normalize();
                // Pinhole ray of the same pixel (+X right, +Y up, -Z forward).
                let x = (u - p.cx / p.width as f64) / (p.fx / p.width as f64);
                let y = (v - p.cy / p.height as f64) / (p.fy / p.height as f64);
                let ray = (cam_to_world * Vector3::new(x, -y, -1.0)).normalize();
                assert!((seen - ray).norm() < 1e-5, "uv ({u}, {v}): {seen} vs {ray}");
            }
        }
    }

    #[test]
    fn from_calibration_uses_the_rig_when_set() {
        let cam = CameraParams {
            width: 1920,
            height: 1080,
            fx: 900.0,
            fy: 900.0,
            cx: 960.0,
            cy: 540.0,
            d: [0.0; 4],
        };
        let layout = PlaneLayout {
            camera_axis_offset: 0.25,
            intersect: 0.5,
            x_ty: 0.0,
            x_rz: 0.0,
            z_rx: 0.0,
            x_rx: 0.0,
            z_rz: 0.0,
        };
        let mut cal = MatchCalibration {
            left: cam.clone(),
            right: cam,
            layout,
            rig_tilt: 0.0,
            rig_roll: 0.0,
            sync_offset: 0,
            field_roi: None,
            lens_correction_amount: 1.0,
            blend_width: 0.05,
            rig: None,
        };
        assert!(
            SceneGeometry::from_calibration(&cal, 16.0 / 9.0)
                .rig_models
                .is_none()
        );
        cal.rig = Some(RigLayout {
            left_rotation: [0.0, -0.5, 0.0],
            right_rotation: [0.0, 0.5, 0.0],
        });
        assert!(
            SceneGeometry::from_calibration(&cal, 16.0 / 9.0)
                .rig_models
                .is_some()
        );
    }

    #[test]
    fn geometry_with_custom_aspect() {
        let layout = PlaneLayout {
            camera_axis_offset: 0.25,
            intersect: 0.5,
            x_ty: 0.0,
            x_rz: 0.0,
            z_rx: 0.0,
            x_rx: 0.0,
            z_rz: 0.0,
        };

        let aspect_4_3 = 4.0 / 3.0;
        let geom = SceneGeometry::from_layout_with_aspect(&layout, aspect_4_3);
        assert!((geom.plane_aspect - aspect_4_3).abs() < 1e-5);
    }
}
