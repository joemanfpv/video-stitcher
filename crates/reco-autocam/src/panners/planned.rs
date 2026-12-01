//! [`PlannedPanner`]: follows a camera path planned in advance from
//! detections (see [`planner`](crate::planner)).
//!
//! The plan is made on the first frame, when the session's coverage
//! boundary (the panorama edges and widest zoom the renderer allows) is
//! known, and then looked up by each frame's source time
//! ([`PanContext::source_secs`]). The tilt is fixed against the
//! horizon: a constant level pitch, converted to the panorama's pitch
//! for each pan angle with the rig's tilt and roll (see [`RigLevel`]).

use reco_core::detect::director::ViewportPosition;
use reco_core::detect::panner::{PanContext, Panner};
use reco_core::detect::tracker::WorldState;
use reco_core::lens::rig_correction::RigLevel;

use crate::planner::{CameraPlan, PlanSample, PlanScene, PlannerConfig, plan_camera};

/// Follows a camera path planned from samples known in advance.
pub struct PlannedPanner {
    samples: Vec<PlanSample>,
    goals_deg: Vec<f64>,
    level_pitch_rad: f32,
    config: PlannerConfig,
    rig_level: Option<RigLevel>,
    plan: Option<CameraPlan>,
    failed: bool,
    warned_no_time: bool,
}

impl PlannedPanner {
    /// A panner that plans over `samples` (ball and players per moment)
    /// with the given goal yaws (degrees, for "goal ahead"), holding the
    /// level pitch `level_pitch_rad` (radians, against the horizon; see
    /// [`RigLevel`]).
    pub fn new(
        samples: Vec<PlanSample>,
        goals_deg: Vec<f64>,
        level_pitch_rad: f32,
        config: PlannerConfig,
    ) -> Self {
        Self {
            samples,
            goals_deg,
            level_pitch_rad,
            config,
            rig_level: None,
            plan: None,
            failed: false,
            warned_no_time: false,
        }
    }

    /// The plan, once made.
    pub fn plan(&self) -> Option<&CameraPlan> {
        self.plan.as_ref()
    }

    /// The rig levelling, built from the first frame's calibration.
    fn level(&mut self, ctx: &PanContext<'_>) -> RigLevel {
        *self
            .rig_level
            .get_or_insert_with(|| RigLevel::from_calibration(ctx.calibration))
    }

    /// What the renderer allows at the held tilt.
    fn scene(&self, ctx: &PanContext<'_>, level: &RigLevel) -> PlanScene {
        let aspect = f64::from(ctx.aspect.max(0.01));
        let Some(cov) = ctx.coverage else {
            return PlanScene {
                view_yaw_min_deg: -180.0,
                view_yaw_max_deg: 180.0,
                fov_cap_deg: self.config.fov_wide_deg,
                aspect,
                goals_deg: self.goals_deg.clone(),
            };
        };
        let cap = f64::from(cov.max_fov_degrees());
        let (p_lo, p_hi) = cov.pitch_range();
        let (edge_lo, edge_hi) = cov.yaw_range();
        // The yaw range at the pitch the renderer will use near each
        // edge, for the tightest and widest shots; the plan keeps to all.
        let mut lo = f64::NEG_INFINITY;
        let mut hi = f64::INFINITY;
        for fov in [self.config.fov_tight_deg, self.config.fov_wide_deg.min(cap)] {
            let hv = (fov as f32 * 0.5).to_radians();
            let clamp = |pitch: f32| {
                if p_lo + hv <= p_hi - hv {
                    pitch.clamp(p_lo + hv, p_hi - hv)
                } else {
                    (p_lo + p_hi) * 0.5
                }
            };
            let at = |yaw: f32| clamp(level.world_pitch_for_level(yaw, self.level_pitch_rad));
            lo = lo.max(f64::from(cov.yaw_range_at(at(edge_lo)).0).to_degrees());
            hi = hi.min(f64::from(cov.yaw_range_at(at(edge_hi)).1).to_degrees());
        }
        if lo >= hi {
            let (a, b) = cov.yaw_range();
            lo = f64::from(a).to_degrees();
            hi = f64::from(b).to_degrees();
        }
        PlanScene {
            view_yaw_min_deg: lo,
            view_yaw_max_deg: hi,
            fov_cap_deg: cap,
            aspect,
            goals_deg: self.goals_deg.clone(),
        }
    }

    fn ensure_plan(&mut self, ctx: &PanContext<'_>) {
        if self.plan.is_some() || self.failed {
            return;
        }
        let level = self.level(ctx);
        let scene = self.scene(ctx, &level);
        let t0 = std::time::Instant::now();
        match plan_camera(&self.samples, &scene, &self.config) {
            Ok(plan) => {
                let s = plan.stats();
                log::info!(
                    "Planned camera: {:.0} s in {} section(s), planned in {:.1} s - pan {:.0} deg, \
                     {} moves, moving {:.0}% of the time, mean width {:.0} deg \
                     (view {:.0}..{:.0} deg, widest zoom {:.1} deg)",
                    s.secs,
                    plan.sections.len(),
                    t0.elapsed().as_secs_f64(),
                    s.pan_travel_deg,
                    s.moves,
                    s.moving_fraction * 100.0,
                    s.mean_width_deg,
                    scene.view_yaw_min_deg,
                    scene.view_yaw_max_deg,
                    scene.fov_cap_deg.min(self.config.fov_wide_deg),
                );
                self.plan = Some(plan);
            }
            Err(e) => {
                log::error!("Planned camera: {e}; the camera stays where it is");
                self.failed = true;
            }
        }
    }
}

impl Panner for PlannedPanner {
    fn decide(&mut self, _world: &WorldState, ctx: &PanContext<'_>) -> ViewportPosition {
        self.ensure_plan(ctx);
        let level = self.level(ctx);
        let Some(plan) = &self.plan else {
            return ctx.previous_position;
        };
        let Some(secs) = ctx.source_secs else {
            if !self.warned_no_time {
                log::error!(
                    "Planned camera: the video source does not report frame times; \
                     the camera stays where it is"
                );
                self.warned_no_time = true;
            }
            return ctx.previous_position;
        };
        match plan.at(secs) {
            Some((yaw_deg, fov_deg)) => {
                let yaw = yaw_deg.to_radians() as f32;
                ViewportPosition {
                    yaw,
                    pitch: level.world_pitch_for_level(yaw, self.level_pitch_rad),
                    fov_degrees: Some(fov_deg as f32),
                }
            }
            None => ctx.previous_position,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::MatchCalibration;

    fn calibration() -> MatchCalibration {
        use reco_core::calibration::{CameraParams, PlaneLayout};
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
            rig_tilt: 0.0,
            rig_roll: 0.0,
            sync_offset: 0,
            field_roi: None,
            lens_correction_amount: 1.0,
            blend_width: 0.05,
        }
    }

    fn ctx<'a>(cal: &'a MatchCalibration, secs: Option<f64>) -> PanContext<'a> {
        PanContext {
            frame_index: 0,
            timestamp_ms: 0.0,
            source_secs: secs,
            previous_position: ViewportPosition::default(),
            calibration: cal,
            coverage: None,
            aspect: 16.0 / 9.0,
        }
    }

    fn panner() -> PlannedPanner {
        let samples = (0..200)
            .map(|i| PlanSample {
                secs: 50.0 + i as f64 * 0.1,
                ball_yaw_deg: Some(if i < 100 { -40.0 } else { 50.0 }),
                players_yaw_deg: None,
            })
            .collect();
        PlannedPanner::new(
            samples,
            vec![],
            0.1,
            PlannerConfig {
                window_secs: 20.0,
                commit_secs: 10.0,
                ..Default::default()
            },
        )
    }

    #[test]
    fn follows_the_plan_by_source_time() {
        let cal = calibration();
        let mut p = panner();
        let world = WorldState::default();
        let early = p.decide(&world, &ctx(&cal, Some(52.0)));
        let late = p.decide(&world, &ctx(&cal, Some(68.0)));
        assert!(p.plan().is_some());
        assert!(early.yaw < late.yaw, "{early:?} then {late:?}");
        // The test rig is level: the level pitch is the world pitch.
        assert!((early.pitch - 0.1).abs() < 1e-5, "{early:?}");
        assert!(early.fov_degrees.is_some());
    }

    #[test]
    fn holds_without_source_time() {
        let cal = calibration();
        let mut p = panner();
        let held = p.decide(&WorldState::default(), &ctx(&cal, None));
        assert_eq!(held.yaw, ViewportPosition::default().yaw);
    }
}
