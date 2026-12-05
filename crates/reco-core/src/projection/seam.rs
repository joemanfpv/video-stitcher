//! Where the stitch seam goes.
//!
//! The two camera images overlap in a band. The seam is the line inside
//! that band where the picture switches from the left camera to the right
//! one (with a short cross-fade, the blend). It is placed:
//!
//! - **In the middle of the overlap**, so each camera covers half of the
//!   band and neither is used out to its most distorted edge.
//! - **Vertical in the leveled view** (after rig tilt and roll), so a
//!   standing player crosses it all at once instead of along a slant.
//! - **Inside the overlap on every row**: a rolled rig makes the overlap
//!   band lean, so on rows where a vertical line would leave the band the
//!   seam is pulled back in (with room for the blend).
//!
//! The seam is a table of yaw angles by pitch, in the leveled frame
//! ([`Seam::yaw_at`]). The renderer hands the table to the shader, which
//! fades the right camera in across it.

use nalgebra::{Matrix4, Point3, Vector3};

use super::{inverse_fisheye, plane_uv_to_world};
use crate::calibration::{CameraParams, MatchCalibration};
use crate::detect::detector::CameraId;
use crate::render::scene::SceneGeometry;

/// Number of rows in the seam table (the shader's `seam_yaw` array holds
/// this many floats).
pub const SEAM_ROWS: usize = 64;

/// Seam yaw on rows where the images do not overlap: the right image
/// shows wherever it has picture, the left image elsewhere.
pub const NO_OVERLAP: f32 = -std::f32::consts::PI;

/// Samples along each image side when finding the rows the images reach.
const EDGE_SAMPLES: usize = 48;

/// Coarse steps across a row when looking for the overlap.
const SCAN_STEPS: usize = 48;

/// Bisection steps refining each end of a row's overlap.
const REFINE_STEPS: usize = 14;

/// The stitch seam for one calibration and rig level.
///
/// Angles are radians in the leveled frame: yaw grows toward the right
/// camera, pitch grows upward.
#[derive(Debug, Clone)]
pub struct Seam {
    eye: Vector3<f32>,
    right: Vector3<f32>,
    up: Vector3<f32>,
    forward: Vector3<f32>,
    /// Yaws of the left and right image centers: the overlap lies between.
    span: (f32, f32),
    /// Pitch of the first table row.
    pub pitch_min: f32,
    /// Pitch between table rows.
    pub pitch_step: f32,
    /// Seam yaw for each row, from `pitch_min` upward.
    pub yaw: [f32; SEAM_ROWS],
    /// Half the blend, as an angle: the right camera fades in from
    /// `yaw - half_blend` to `yaw + half_blend`.
    pub half_blend: f32,
}

impl Seam {
    /// Place the seam for `calibration` with the rig leveled by
    /// `rig_tilt` and `rig_roll` (radians, as in the calibration file).
    ///
    /// `blend_width` is the cross-fade width as a fraction of the right
    /// camera's image width; it becomes an angle through that camera's
    /// focal length (`blend_width / (fx / width)`).
    ///
    /// Returns `None` when the two images do not overlap, in which case
    /// there is nowhere to put a seam (the caller keeps the right image's
    /// own edge).
    pub fn compute(
        calibration: &MatchCalibration,
        scene: &SceneGeometry,
        rig_tilt: f32,
        rig_roll: f32,
        blend_width: f32,
    ) -> Option<Self> {
        let (forward, up) =
            crate::render::renderer::level_axes(&scene.camera_position, rig_tilt, rig_roll);
        let eye = Vector3::from(scene.camera_position);
        let mut frame = Self {
            eye,
            right: forward.cross(&up).normalize(),
            up: up.normalize(),
            forward: forward.normalize(),
            span: (0.0, 0.0),
            pitch_min: 0.0,
            pitch_step: 0.0,
            yaw: [0.0; SEAM_ROWS],
            half_blend: 0.0,
        };

        // Make yaw grow toward the right camera whatever the handedness.
        let left_center = frame.angles_of_pixel(CameraId::Left, &calibration.left, None, scene)?;
        let right_center =
            frame.angles_of_pixel(CameraId::Right, &calibration.right, None, scene)?;
        let (left_center, right_center) = if right_center.0 < left_center.0 {
            frame.right = -frame.right;
            (
                (-left_center.0, left_center.1),
                (-right_center.0, right_center.1),
            )
        } else {
            (left_center, right_center)
        };
        let center_pitch = 0.5 * (left_center.1 + right_center.1);
        if right_center.0 <= left_center.0 {
            return None;
        }

        // Rows: everything either image reaches.
        let mut p0 = f32::MAX;
        let mut p1 = f32::MIN;
        for (camera, params) in [
            (CameraId::Left, &calibration.left),
            (CameraId::Right, &calibration.right),
        ] {
            for (pitch, _) in frame.outline(camera, params, scene) {
                p0 = p0.min(pitch);
                p1 = p1.max(pitch);
            }
        }
        if p1 <= p0 {
            return None;
        }
        frame.pitch_min = p0;
        frame.pitch_step = (p1 - p0) / (SEAM_ROWS - 1) as f32;
        frame.span = (left_center.0, right_center.0);

        let fx_norm = (calibration.right.fx / calibration.right.width as f64) as f32;
        frame.half_blend = if fx_norm > 0.0 {
            0.5 * blend_width.max(0.0) / fx_norm
        } else {
            0.0
        };
        let hb = frame.half_blend;

        let bands: Vec<Option<(f32, f32)>> = (0..SEAM_ROWS)
            .map(|row| {
                let pitch = p0 + frame.pitch_step * row as f32;
                frame.overlap_at(pitch, calibration, scene)
            })
            .collect();

        // One yaw for the whole seam: the middle of the overlap at the
        // cameras' center row, or at the row with the widest overlap if
        // the center row has none.
        let center_row =
            (((center_pitch - p0) / frame.pitch_step).round().max(0.0) as usize).min(SEAM_ROWS - 1);
        let (lo, hi) = bands[center_row].or_else(|| {
            bands
                .iter()
                .flatten()
                .copied()
                .max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0)))
        })?;
        let seam_yaw = 0.5 * (lo + hi);

        for (out, band) in frame.yaw.iter_mut().zip(&bands) {
            *out = match *band {
                Some((a, b)) if b - a > 2.0 * hb => seam_yaw.clamp(a + hb, b - hb),
                Some((a, b)) => 0.5 * (a + b),
                // No overlap on this row: each image shows wherever it
                // has content (the right one on top).
                None => NO_OVERLAP,
            };
        }
        Some(frame)
    }

    /// The overlap on the row at `pitch`: the yaws `(lo, hi)` between
    /// which both cameras have picture, searched between the two image
    /// centers. `None` if they do not overlap there.
    pub fn overlap_at(
        &self,
        pitch: f32,
        calibration: &MatchCalibration,
        scene: &SceneGeometry,
    ) -> Option<(f32, f32)> {
        let both = |yaw: f32| {
            let d = self.direction(yaw, pitch);
            super::direction_to_camera(&d, CameraId::Left, calibration, scene).is_some()
                && super::direction_to_camera(&d, CameraId::Right, calibration, scene).is_some()
        };
        let span = self.span;
        let at = |k: usize| span.0 + (span.1 - span.0) * k as f32 / SCAN_STEPS as f32;
        let first = (0..=SCAN_STEPS).find(|&k| both(at(k)))?;
        let last = (first..=SCAN_STEPS).rev().find(|&k| both(at(k)))?;
        // Refine each end between the last miss and the first hit.
        let refine = |mut out: f32, mut inside: f32| {
            for _ in 0..REFINE_STEPS {
                let m = 0.5 * (out + inside);
                if both(m) {
                    inside = m;
                } else {
                    out = m;
                }
            }
            inside
        };
        let lo = if first == 0 {
            at(0)
        } else {
            refine(at(first - 1), at(first))
        };
        let hi = if last == SCAN_STEPS {
            at(SCAN_STEPS)
        } else {
            refine(at(last + 1), at(last))
        };
        Some((lo, hi))
    }

    /// World-space direction for leveled `(yaw, pitch)`.
    pub fn direction(&self, yaw: f32, pitch: f32) -> Vector3<f32> {
        (self.forward * yaw.cos() + self.right * yaw.sin()) * pitch.cos() + self.up * pitch.sin()
    }

    /// Everything [`Seam::compute`] depends on, for caching: equal keys
    /// give the same seam.
    pub(crate) fn inputs_key(
        calibration: &MatchCalibration,
        scene: &SceneGeometry,
        rig_tilt: f32,
        rig_roll: f32,
        blend_width: f32,
    ) -> Vec<u64> {
        let mut key = Vec::with_capacity(48);
        for c in [&calibration.left, &calibration.right] {
            key.extend([c.width as u64, c.height as u64]);
            key.extend([c.fx, c.fy, c.cx, c.cy].map(f64::to_bits));
            key.extend(c.d.map(f64::to_bits));
        }
        let extra = [scene.plane_aspect, rig_tilt, rig_roll, blend_width];
        let f32s = scene
            .left_position
            .iter()
            .chain(&scene.left_rotation)
            .chain(&scene.right_position)
            .chain(&scene.right_rotation)
            .chain(&scene.camera_position)
            .chain(&extra);
        key.extend(f32s.map(|v| v.to_bits() as u64));
        key
    }

    /// Seam yaw at `pitch` (leveled frame, radians), clamped to the table.
    pub fn yaw_at(&self, pitch: f32) -> f32 {
        if self.pitch_step <= 0.0 {
            return self.yaw[0];
        }
        let f = ((pitch - self.pitch_min) / self.pitch_step).clamp(0.0, (SEAM_ROWS - 1) as f32);
        let i = f.floor() as usize;
        let j = (i + 1).min(SEAM_ROWS - 1);
        let (a, b) = (self.yaw[i], self.yaw[j]);
        // Next to a row without overlap the right image shows wherever it
        // has picture (as the shader does).
        if a.min(b) <= NO_OVERLAP {
            return NO_OVERLAP;
        }
        a + (b - a) * (f - i as f32)
    }

    /// Where each camera sees points spread across the seam, for
    /// measuring how the two pictures differ there.
    ///
    /// For every seam row, `per_row` yaws evenly spread over
    /// `seam ± spread` (radians). Returns the left camera's
    /// normalized pixels (`SEAM_ROWS * per_row`, row-major) followed by
    /// the right camera's, with `[-1, -1]` where a camera has no picture
    /// or the row has no overlap.
    pub fn match_samples(
        &self,
        calibration: &MatchCalibration,
        scene: &SceneGeometry,
        per_row: usize,
        spread: f32,
    ) -> Vec<[f32; 2]> {
        let mut out = vec![[-1.0; 2]; 2 * SEAM_ROWS * per_row];
        let (left, right) = out.split_at_mut(SEAM_ROWS * per_row);
        for row in 0..SEAM_ROWS {
            let seam = self.yaw[row];
            if seam <= NO_OVERLAP {
                continue;
            }
            let pitch = self.pitch_min + self.pitch_step * row as f32;
            for k in 0..per_row {
                let t = (k as f32 + 0.5) / per_row as f32 * 2.0 - 1.0;
                let dir = self.direction(seam + spread * t, pitch);
                let i = row * per_row + k;
                let see = |camera| {
                    super::direction_to_camera(&dir, camera, calibration, scene)
                        .map(|(u, v)| [u, v])
                };
                if let (Some(l), Some(r)) = (see(CameraId::Left), see(CameraId::Right)) {
                    left[i] = l;
                    right[i] = r;
                }
            }
        }
        out
    }

    /// Leveled `(yaw, pitch)` of a world-space point, seen from the eye.
    pub fn angles(&self, world: &Point3<f32>) -> (f32, f32) {
        let d = world.coords - self.eye;
        let (x, y, z) = (d.dot(&self.right), d.dot(&self.up), d.dot(&self.forward));
        (x.atan2(z), y.atan2((x * x + z * z).sqrt()))
    }

    /// Matrix from a plane's quad texture coordinate `(u, v, 0, 1)` to
    /// the leveled frame `(right, up, forward)` components of the
    /// direction from the eye, for the plane with model matrix `model`.
    /// The shader takes `yaw = atan2(x, z)` and
    /// `pitch = atan2(y, length(xz))` of the result.
    pub(crate) fn quad_to_level(&self, model: &Matrix4<f32>, plane_aspect: f32) -> Matrix4<f32> {
        #[rustfmt::skip]
        let basis = Matrix4::new(
            self.right.x, self.right.y, self.right.z, 0.0,
            self.up.x, self.up.y, self.up.z, 0.0,
            self.forward.x, self.forward.y, self.forward.z, 0.0,
            0.0, 0.0, 0.0, 1.0,
        );
        basis * Matrix4::new_translation(&-self.eye) * model * uv_to_local(plane_aspect)
    }

    /// Leveled angles of a camera pixel (`None` = the principal point).
    fn angles_of_pixel(
        &self,
        camera: CameraId,
        params: &CameraParams,
        pixel: Option<(f64, f64)>,
        scene: &SceneGeometry,
    ) -> Option<(f32, f32)> {
        let (nx, ny) = pixel.unwrap_or((
            params.cx / params.width as f64,
            params.cy / params.height as f64,
        ));
        let uv = inverse_fisheye(nx, ny, params)?;
        Some(self.angles(&plane_uv_to_world(uv, camera, scene)))
    }

    /// `(pitch, yaw)` around the image border.
    fn outline(
        &self,
        camera: CameraId,
        params: &CameraParams,
        scene: &SceneGeometry,
    ) -> Vec<(f32, f32)> {
        let mut pts = Vec::with_capacity(4 * (EDGE_SAMPLES + 1));
        for i in 0..=EDGE_SAMPLES {
            let t = i as f64 / EDGE_SAMPLES as f64;
            for px in [(0.0, t), (1.0, t), (t, 0.0), (t, 1.0)] {
                if let Some((yaw, pitch)) = self.angles_of_pixel(camera, params, Some(px), scene)
                    && yaw.is_finite()
                    && pitch.is_finite()
                {
                    pts.push((pitch, yaw));
                }
            }
        }
        pts
    }
}

/// Quad texture UV `(u, v, 0, 1)` -> quad-local position (as
/// `quad_vertices`).
fn uv_to_local(plane_aspect: f32) -> Matrix4<f32> {
    #[rustfmt::skip]
    let m = Matrix4::new(
        1.0, 0.0, 0.0, -0.5,
        0.0, -1.0 / plane_aspect, 0.0, 0.5 / plane_aspect,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    );
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::PlaneLayout;
    use crate::projection::panorama_to_camera;

    fn calibration(rig_roll: f64) -> MatchCalibration {
        let cam = CameraParams {
            width: 3840,
            height: 2160,
            fx: 1796.32,
            fy: 1797.22,
            cx: 1919.37,
            cy: 1063.17,
            d: [0.0342, 0.0677, -0.0741, 0.0299],
        };
        MatchCalibration {
            left: cam.clone(),
            right: cam,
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
            rig_roll,
            sync_offset: 0,
            field_roi: None,
            lens_correction_amount: 1.0,
            blend_width: 0.05,
        }
    }

    fn seam_for(cal: &MatchCalibration) -> (Seam, SceneGeometry) {
        let scene = SceneGeometry::from_layout_with_aspect(&cal.layout, 3840.0 / 2160.0);
        let seam = Seam::compute(
            cal,
            &scene,
            cal.rig_tilt as f32,
            cal.rig_roll as f32,
            cal.blend_width,
        )
        .expect("overlapping test rig has a seam");
        (seam, scene)
    }

    /// The overlap at `pitch` (the rig overlaps on the rows tested).
    fn band(seam: &Seam, cal: &MatchCalibration, scene: &SceneGeometry, pitch: f32) -> (f32, f32) {
        seam.overlap_at(pitch, cal, scene).expect("row overlaps")
    }

    #[test]
    fn seam_sits_in_the_middle_of_the_overlap() {
        let cal = calibration(0.0);
        let (seam, scene) = seam_for(&cal);
        let (lo, hi) = band(&seam, &cal, &scene, 0.0);
        assert!(hi > lo, "test rig overlaps");
        let mid = 0.5 * (lo + hi);
        assert!(
            (seam.yaw_at(0.0) - mid).abs() < 0.01,
            "seam {} vs middle {mid}",
            seam.yaw_at(0.0)
        );
    }

    #[test]
    fn seam_is_vertical_in_the_leveled_view_and_stays_in_the_overlap() {
        let cal = calibration((-12.0_f64).to_radians());
        let (seam, scene) = seam_for(&cal);
        let center = seam.yaw_at(0.0);
        let mut vertical_rows = 0;
        for k in -10..=10 {
            let pitch = (k as f32 * 2.0).to_radians();
            let yaw = seam.yaw_at(pitch);
            let (lo, hi) = band(&seam, &cal, &scene, pitch);
            assert!(
                yaw >= lo + seam.half_blend - 1e-4 && yaw <= hi - seam.half_blend + 1e-4,
                "row {k}: seam {yaw} outside overlap [{lo}, {hi}]"
            );
            if (yaw - center).abs() < 1e-4 {
                vertical_rows += 1;
            }
        }
        // The rolled band leans, but near the middle rows the seam keeps
        // one yaw (vertical) rather than following the lean.
        assert!(
            vertical_rows >= 5,
            "only {vertical_rows} rows on the vertical"
        );
    }

    #[test]
    fn both_cameras_see_the_seam() {
        let cal = calibration(0.0);
        let (seam, scene) = seam_for(&cal);
        let vc = crate::projection::VirtualCamera::new(&scene.camera_position);
        // Turn the seam direction into world yaw/pitch for panorama_to_camera.
        let d = seam.forward * seam.yaw_at(0.0).cos() + seam.right * seam.yaw_at(0.0).sin();
        let p = vc.direction_to_yaw_pitch(&d);
        for camera in [CameraId::Left, CameraId::Right] {
            assert!(
                panorama_to_camera(p.yaw, p.pitch, camera, &cal, &scene).is_some(),
                "{camera:?} should cover the seam"
            );
        }
    }

    #[test]
    fn quad_matrix_matches_cpu_angles() {
        let cal = calibration((-8.0_f64).to_radians());
        let (seam, scene) = seam_for(&cal);
        // Both planes: the left one uses the seam to stop at the blend.
        for (camera, model) in [
            (CameraId::Right, scene.model_matrix_right()),
            (CameraId::Left, scene.model_matrix_left()),
        ] {
            let m = seam.quad_to_level(&model, scene.plane_aspect);
            for &(u, v) in &[(0.3_f32, 0.4_f32), (0.5, 0.5), (0.7, 0.6)] {
                let q = m * nalgebra::Vector4::new(u, v, 0.0, 1.0);
                let gpu = (q.x.atan2(q.z), q.y.atan2((q.x * q.x + q.z * q.z).sqrt()));
                // Quad texture UV -> extended plane UV, as plane_uv_to_world expects.
                let world = plane_uv_to_world(
                    ((u * 2.0 - 0.5) as f64, (v * 2.0 - 0.5) as f64),
                    camera,
                    &scene,
                );
                let cpu = seam.angles(&world);
                assert!((gpu.0 - cpu.0).abs() < 1e-4 && (gpu.1 - cpu.1).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn both_cameras_cover_the_blend_on_every_row() {
        // Rolled and tilted, so the images' top and bottom edges cut
        // across the overlap: the blend must never reach a camera's
        // missing picture (it would fade to black).
        let mut cal = calibration((-15.0_f64).to_radians());
        cal.rig_tilt = 11.0_f64.to_radians();
        let (seam, scene) = seam_for(&cal);
        // Between table rows too, as the shader interpolates.
        for k in 0..(SEAM_ROWS - 1) * 4 {
            let row = k as f32 / 4.0;
            let pitch = seam.pitch_min + seam.pitch_step * row;
            let yaw = seam.yaw_at(pitch);
            if yaw <= NO_OVERLAP {
                if k % 4 == 0 && seam.yaw[k / 4] <= NO_OVERLAP {
                    assert!(seam.overlap_at(pitch, &cal, &scene).is_none());
                }
                continue;
            }
            for y in [
                yaw - seam.half_blend * 0.98,
                yaw,
                yaw + seam.half_blend * 0.98,
            ] {
                let d = seam.direction(y, pitch);
                for camera in [CameraId::Left, CameraId::Right] {
                    assert!(
                        crate::projection::direction_to_camera(&d, camera, &cal, &scene).is_some(),
                        "row {row}: {camera:?} has no picture in the blend"
                    );
                }
            }
        }
    }

    #[test]
    fn direction_round_trips_through_angles() {
        let cal = calibration((-8.0_f64).to_radians());
        let (seam, _) = seam_for(&cal);
        let d = seam.direction(0.2, -0.1);
        let (yaw, pitch) = seam.angles(&Point3::from(seam.eye + d));
        assert!((yaw - 0.2).abs() < 1e-5 && (pitch + 0.1).abs() < 1e-5);
    }

    #[test]
    fn match_samples_pair_up_the_same_scene_point() {
        let mut cal = calibration((-10.0_f64).to_radians());
        cal.rig_tilt = 8.0_f64.to_radians();
        let (seam, scene) = seam_for(&cal);
        let per_row = 8;
        let samples = seam.match_samples(&cal, &scene, per_row, 4.0_f32.to_radians());
        assert_eq!(samples.len(), 2 * SEAM_ROWS * per_row);
        let (left, right) = samples.split_at(SEAM_ROWS * per_row);
        let mut pairs = 0;
        for (l, r) in left.iter().zip(right) {
            // Both cameras or neither.
            assert_eq!(l[0] < 0.0, r[0] < 0.0);
            if l[0] < 0.0 {
                continue;
            }
            pairs += 1;
            for v in l.iter().chain(r) {
                assert!((0.0..=1.0).contains(v), "{l:?} {r:?}");
            }
            // The left camera sees the seam on its right side, the
            // right camera on its left side.
            assert!(l[0] > 0.5 && r[0] < 0.5, "{l:?} {r:?}");
        }
        assert!(pairs > SEAM_ROWS * per_row / 2, "{pairs} pairs");
    }

    #[test]
    fn yaw_at_clamps_outside_the_table() {
        let cal = calibration(0.0);
        let (seam, _) = seam_for(&cal);
        assert_eq!(seam.yaw_at(-10.0), seam.yaw[0]);
        assert_eq!(seam.yaw_at(10.0), seam.yaw[SEAM_ROWS - 1]);
    }

    #[test]
    fn no_overlap_has_no_seam() {
        let mut cal = calibration(0.0);
        // Pull the planes apart until the images no longer meet.
        cal.layout.intersect = 0.0;
        cal.layout.camera_axis_offset = 0.02;
        let scene = SceneGeometry::from_layout_with_aspect(&cal.layout, 3840.0 / 2160.0);
        if let Some(seam) = Seam::compute(&cal, &scene, 0.0, 0.0, 0.05) {
            let (lo, hi) = band(&seam, &cal, &scene, 0.0);
            assert!(hi > lo, "a seam was placed without an overlap");
        }
    }
}
