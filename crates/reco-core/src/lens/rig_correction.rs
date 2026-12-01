//! Rig tilt + roll correction.
//!
//! Maps between the "human frame" (where pitch=0 means level horizon
//! regardless of camera tilt) and "world space" (the panorama's
//! native coordinate system).
//!
//! Two operations:
//! - [`render_pitch`]: produces the pitch that `view_matrix` needs so
//!   the rendered horizon stays level as yaw changes.
//! - [`human_to_world_pitch`] / [`world_to_human_pitch`]: bijective
//!   mapping for safe_clamp so coverage is checked in world space.
//!
//! - `world_to_render_pose` (crate-internal): exact quaternion
//!   inversion for the AI panner path. Given a world-space (yaw,
//!   pitch), finds the (render_yaw, render_pitch) that makes
//!   view_matrix point there.
//! - [`RigLevel`]: the same rotation for panners. Detections and panner
//!   poses live in world space, which a tilted and rolled rig leaves
//!   unlevel: a constant world pitch drifts up and down against the
//!   horizon as the view pans. `RigLevel` converts to and from the level
//!   frame the renderer shows, so a panner can hold a fixed tilt.
//!
//! Derivation in vault at
//! `architecture/rig-correction-v2-derivation-2026-04-23.md`.

use crate::projection::VirtualCamera;
use nalgebra::{Unit, UnitQuaternion};

/// Compute the pitch to pass to `view_matrix` so the horizon stays
/// level at the user's requested (yaw, user_pitch).
///
/// The view_matrix applies `rig_tilt` as a basis rotation. Without
/// compensation, the horizon tilts as you pan. This function
/// subtracts the yaw-dependent tilt offset to keep it level.
pub fn render_pitch(user_yaw: f32, user_pitch: f32, rig_tilt: f32) -> f32 {
    if rig_tilt.abs() < 1e-6 {
        return user_pitch;
    }
    user_pitch - (user_yaw.cos() * rig_tilt.tan()).atan()
}

/// Map a human-frame (yaw, pitch) to world-space pitch.
///
/// In the human frame, pitch=0 means level horizon. In world space,
/// pitch=0 is the un-tilted level. This function bridges the two.
///
/// `D = sqrt(cos²(yaw)*sin²(tilt) + cos²(tilt))` is the coupling
/// factor: at yaw=0, D=1 (full tilt effect); at yaw=π/2, D=cos(tilt)
/// (tilt decoupled from pitch).
pub fn human_to_world_pitch(yaw: f32, human_pitch: f32, rig_tilt: f32) -> f32 {
    if rig_tilt.abs() < 1e-6 {
        return human_pitch;
    }
    let d = coupling_factor(yaw, rig_tilt);
    (human_pitch.sin() * d).asin()
}

/// Inverse of [`human_to_world_pitch`].
pub fn world_to_human_pitch(yaw: f32, world_pitch: f32, rig_tilt: f32) -> f32 {
    if rig_tilt.abs() < 1e-6 {
        return world_pitch;
    }
    let d = coupling_factor(yaw, rig_tilt);
    if d.abs() < 1e-6 {
        return world_pitch;
    }
    (world_pitch.sin() / d).clamp(-1.0, 1.0).asin()
}

fn coupling_factor(yaw: f32, rig_tilt: f32) -> f32 {
    let cos_yaw = yaw.cos();
    let sin_t = rig_tilt.sin();
    let cos_t = rig_tilt.cos();
    (cos_yaw * cos_yaw * sin_t * sin_t + cos_t * cos_t).sqrt()
}

/// Exact world-to-render mapping for the AI panner path.
///
/// Given a world-space (yaw, pitch) the panner wants to look at,
/// returns the (render_yaw, render_pitch) that makes `view_matrix`
/// point at that world direction. Uses quaternion inversion of the
/// tilt+roll basis rotation, so it handles the roll coupling that
/// the closed-form [`render_pitch`] misses at non-zero yaw.
pub(crate) fn world_to_render_pose(
    cam: &VirtualCamera,
    world_yaw: f32,
    world_pitch: f32,
    rig_tilt: f32,
    rig_roll: f32,
) -> (f32, f32) {
    if rig_tilt.abs() < 1e-6 && rig_roll.abs() < 1e-6 {
        return (world_yaw, world_pitch);
    }

    // 1. Get the 3D direction the panner wants (in world space).
    let world_dir = cam.yaw_pitch_to_direction(world_yaw, world_pitch);

    // 2. Build the same tilt+roll quaternion that view_matrix applies.
    let combined_q = rig_rotation(cam, rig_tilt, rig_roll);

    // 3. Invert: the un-tilted direction that view_matrix's
    //    tilt rotation will map to world_dir.
    let render_dir = combined_q.inverse() * world_dir;

    // 4. Decompose using the un-tilted camera basis.
    let pos = cam.direction_to_yaw_pitch(&render_dir);
    (pos.yaw, pos.pitch)
}

/// The tilt+roll basis rotation `view_matrix` applies: tilt about the
/// camera's right axis, then roll about the tilted forward axis.
fn rig_rotation(cam: &VirtualCamera, rig_tilt: f32, rig_roll: f32) -> UnitQuaternion<f32> {
    let mut base_forward = cam.base_forward;
    let mut combined_q = UnitQuaternion::identity();
    if rig_tilt.abs() > 1e-6 {
        let tilt_q =
            UnitQuaternion::from_axis_angle(&Unit::new_normalize(cam.base_right), rig_tilt);
        base_forward = tilt_q * base_forward;
        combined_q = tilt_q;
    }
    if rig_roll.abs() > 1e-6 {
        let roll_q = UnitQuaternion::from_axis_angle(&Unit::new_normalize(base_forward), -rig_roll);
        combined_q = roll_q * combined_q;
    }
    combined_q
}

/// Converts panner poses between world space (the panorama's native
/// frame, where detections and panner output live) and the level frame
/// the renderer shows, for a rig with tilt and roll.
///
/// In the level frame a constant pitch keeps the view at a constant
/// height against the horizon while it pans. In world space it doesn't
/// when the rig is tilted and rolled: e.g. with 11 deg tilt and -15 deg
/// roll a fixed world pitch drifts by about 14 deg across a 70 deg pan.
/// Panners that hold a fixed tilt should hold it in the level frame and
/// convert with [`world_pitch_for_level`](Self::world_pitch_for_level).
#[derive(Debug, Clone, Copy)]
pub struct RigLevel {
    cam: VirtualCamera,
    rotation: UnitQuaternion<f32>,
}

impl RigLevel {
    /// For a virtual camera at `camera_position` (see
    /// [`SceneGeometry`](crate::render::scene::SceneGeometry)) and the
    /// rig's tilt and roll in radians.
    pub fn new(camera_position: &[f32; 3], rig_tilt: f32, rig_roll: f32) -> Self {
        let cam = VirtualCamera::new(camera_position);
        Self {
            rotation: rig_rotation(&cam, rig_tilt, rig_roll),
            cam,
        }
    }

    /// For the scene and rig a calibration describes, as the stitch
    /// pipeline builds them.
    pub fn from_calibration(calibration: &crate::calibration::MatchCalibration) -> Self {
        let aspect = calibration.left.width as f32 / calibration.left.height.max(1) as f32;
        let scene = crate::render::scene::SceneGeometry::from_layout_with_aspect(
            &calibration.layout,
            aspect,
        );
        Self::new(
            &scene.camera_position,
            calibration.rig_tilt as f32,
            calibration.rig_roll as f32,
        )
    }

    /// World (yaw, pitch) to level (yaw, pitch), radians.
    pub fn to_level(&self, yaw: f32, pitch: f32) -> (f32, f32) {
        let dir = self.rotation.inverse() * self.cam.yaw_pitch_to_direction(yaw, pitch);
        let p = self.cam.direction_to_yaw_pitch(&dir);
        (p.yaw, p.pitch)
    }

    /// Level (yaw, pitch) to world (yaw, pitch), radians.
    pub fn to_world(&self, yaw: f32, pitch: f32) -> (f32, f32) {
        let dir = self.rotation * self.cam.yaw_pitch_to_direction(yaw, pitch);
        let p = self.cam.direction_to_yaw_pitch(&dir);
        (p.yaw, p.pitch)
    }

    /// The world pitch at world yaw `world_yaw` whose direction has level
    /// pitch `level_pitch` (radians): what a panner that pans in world
    /// yaw outputs to hold a fixed level tilt.
    pub fn world_pitch_for_level(&self, world_yaw: f32, level_pitch: f32) -> f32 {
        // The level pitch rises with the world pitch at a fixed yaw;
        // bisect over the usable range.
        let (mut lo, mut hi) = (-1.45_f32, 1.45_f32);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if self.to_level(world_yaw, mid).1 < level_pitch {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig() -> (VirtualCamera, RigLevel) {
        let pos = [0.25, 0.0, -1.0];
        (
            VirtualCamera::new(&pos),
            RigLevel::new(&pos, 11.2_f32.to_radians(), (-14.9_f32).to_radians()),
        )
    }

    #[test]
    fn rig_level_matches_the_render_pose_and_round_trips() {
        let (cam, level) = rig();
        for yi in -6..=6 {
            for pi in -3..=3 {
                let (y, p) = (yi as f32 * 0.15, pi as f32 * 0.1);
                let r = world_to_render_pose(
                    &cam,
                    y,
                    p,
                    11.2_f32.to_radians(),
                    (-14.9_f32).to_radians(),
                );
                let l = level.to_level(y, p);
                assert!((r.0 - l.0).abs() < 1e-5 && (r.1 - l.1).abs() < 1e-5);
                let w = level.to_world(l.0, l.1);
                assert!(
                    (w.0 - y).abs() < 1e-4 && (w.1 - p).abs() < 1e-4,
                    "{y},{p} -> {w:?}"
                );
            }
        }
    }

    #[test]
    fn fixed_level_pitch_varies_in_world_space_on_a_rolled_rig() {
        let (_, level) = rig();
        let target = (-5.0_f32).to_radians();
        let mut world = Vec::new();
        for yi in -4..=4 {
            let yaw = yi as f32 * 0.15;
            let wp = level.world_pitch_for_level(yaw, target);
            assert!((level.to_level(yaw, wp).1 - target).abs() < 1e-5);
            world.push(wp);
        }
        let span = world.iter().cloned().fold(f32::MIN, f32::max)
            - world.iter().cloned().fold(f32::MAX, f32::min);
        assert!(
            span.to_degrees() > 5.0,
            "world pitch should vary, span {span}"
        );
    }

    #[test]
    fn rig_level_is_identity_without_tilt_or_roll() {
        let level = RigLevel::new(&[0.25, 0.0, -1.0], 0.0, 0.0);
        let (y, p) = level.to_level(0.4, 0.1);
        assert!((y - 0.4).abs() < 1e-6 && (p - 0.1).abs() < 1e-6);
        assert!((level.world_pitch_for_level(0.4, 0.1) - 0.1).abs() < 1e-5);
    }

    #[test]
    fn render_pitch_identity_when_no_tilt() {
        for yaw_i in -10..=10 {
            let yaw = yaw_i as f32 * 0.1;
            for pitch_i in -5..=5 {
                let pitch = pitch_i as f32 * 0.05;
                let rp = render_pitch(yaw, pitch, 0.0);
                assert!(
                    (rp - pitch).abs() < 1e-6,
                    "identity failed at ({yaw}, {pitch}): got {rp}"
                );
            }
        }
    }

    #[test]
    fn render_pitch_compensates_tilt_at_yaw_zero() {
        let tilt = 0.15_f32;
        let rp = render_pitch(0.0, 0.0, tilt);
        assert!(
            (rp + tilt).abs() < 1e-4,
            "at yaw=0, render_pitch should be -tilt={}, got {rp}",
            -tilt
        );
    }

    #[test]
    fn render_pitch_no_compensation_at_yaw_90() {
        let tilt = 0.15_f32;
        let rp = render_pitch(std::f32::consts::FRAC_PI_2, 0.0, tilt);
        assert!(
            rp.abs() < 1e-4,
            "at yaw=π/2, render_pitch should be ~0, got {rp}"
        );
    }

    #[test]
    fn render_pitch_positive_at_yaw_pi() {
        let tilt = 0.15_f32;
        let rp = render_pitch(std::f32::consts::PI, 0.0, tilt);
        assert!(
            (rp - tilt).abs() < 1e-4,
            "at yaw=π, render_pitch should be +tilt={tilt}, got {rp}"
        );
    }

    #[test]
    fn human_to_world_identity_when_no_tilt() {
        for yaw_i in -10..=10 {
            let yaw = yaw_i as f32 * 0.1;
            for pitch_i in -5..=5 {
                let pitch = pitch_i as f32 * 0.05;
                let wp = human_to_world_pitch(yaw, pitch, 0.0);
                assert!(
                    (wp - pitch).abs() < 1e-6,
                    "identity failed at ({yaw}, {pitch}): got {wp}"
                );
            }
        }
    }

    #[test]
    fn human_zero_pitch_maps_to_world_zero() {
        let tilt = 0.2_f32;
        for yaw_i in -10..=10 {
            let yaw = yaw_i as f32 * 0.3;
            let wp = human_to_world_pitch(yaw, 0.0, tilt);
            assert!(
                wp.abs() < 1e-6,
                "human_pitch=0 should map to world_pitch=0 at yaw={yaw}, got {wp}"
            );
        }
    }

    #[test]
    fn world_to_human_roundtrip() {
        let tilt = 0.15_f32;
        for yaw_i in -5..=5 {
            let yaw = yaw_i as f32 * 0.3;
            for pitch_i in -3..=3 {
                let pitch = pitch_i as f32 * 0.1;
                let wp = human_to_world_pitch(yaw, pitch, tilt);
                let back = world_to_human_pitch(yaw, wp, tilt);
                assert!(
                    (back - pitch).abs() < 1e-4,
                    "roundtrip failed at yaw={yaw}, pitch={pitch}: world={wp}, back={back}"
                );
            }
        }
    }
}
