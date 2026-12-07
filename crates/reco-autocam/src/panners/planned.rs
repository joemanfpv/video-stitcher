//! Planned camera panners (see [`planner`](crate::planner)):
//!
//! - [`PlannedPanner`] (full mode): follows a path planned over the whole
//!   run from saved detections. The plan is made on the first frame, when
//!   the session's coverage boundary (the panorama edges and widest zoom
//!   the renderer allows) is known, and then looked up by each frame's
//!   source time ([`PanContext::source_secs`]).
//! - [`LivePlannedPanner`] (light mode): plans during a normal export,
//!   re-planning every second over the lookahead buffer's frames.
//!
//! Both hold the tilt fixed against the horizon: a constant level pitch,
//! converted to the panorama's pitch for each pan angle with the rig's
//! tilt and roll (see [`RigLevel`]). Neither wants the lookahead loop's
//! pose averaging, which would stretch planned moves into drifts.

use reco_core::detect::director::ViewportPosition;
use reco_core::detect::panner::{PanContext, Panner};
use reco_core::detect::tracker::{TrackState, WorldState};
use reco_core::lens::rig_correction::RigLevel;

use crate::planner::{
    CameraPlan, PlanSample, PlanScene, PlannerConfig, RollingPlanner, plan_camera,
};

/// What the renderer allows at the held level pitch: the panorama's yaw
/// range near each edge (at the pitch the renderer will use there for
/// the tightest and widest shots) and the widest zoom. `coverage` is the
/// renderer's (none: the whole circle, the configured widest zoom) and
/// `aspect` the output's width / height.
pub fn plan_scene(
    coverage: Option<&reco_core::projection::CoverageBoundary>,
    aspect: f32,
    level: &RigLevel,
    level_pitch_rad: f32,
    config: &PlannerConfig,
    goals_deg: &[f64],
) -> PlanScene {
    let aspect = f64::from(aspect.max(0.01));
    let Some(cov) = coverage else {
        return PlanScene {
            view_yaw_min_deg: -180.0,
            view_yaw_max_deg: 180.0,
            fov_cap_deg: config.fov_wide_deg,
            aspect,
            goals_deg: goals_deg.to_vec(),
        };
    };
    // With black edges allowed, the configured widest view stands.
    let cap = if config.fit_coverage {
        f64::from(cov.max_fov_degrees())
    } else {
        config.fov_wide_deg
    };
    let (p_lo, p_hi) = cov.pitch_range();
    let (edge_lo, edge_hi) = cov.yaw_range();
    let mut lo = f64::NEG_INFINITY;
    let mut hi = f64::INFINITY;
    for fov in [config.fov_tight_deg, config.fov_wide_deg.min(cap)] {
        let hv = (fov as f32 * 0.5).to_radians();
        let clamp = |pitch: f32| {
            if p_lo + hv <= p_hi - hv {
                pitch.clamp(p_lo + hv, p_hi - hv)
            } else {
                (p_lo + p_hi) * 0.5
            }
        };
        let at = |yaw: f32| clamp(level.world_pitch_for_level(yaw, level_pitch_rad));
        lo = lo.max(f64::from(cov.yaw_range_at(at(edge_lo)).0).to_degrees());
        hi = hi.min(f64::from(cov.yaw_range_at(at(edge_hi)).1).to_degrees());
    }
    if lo >= hi {
        lo = f64::from(edge_lo).to_degrees();
        hi = f64::from(edge_hi).to_degrees();
    }
    PlanScene {
        view_yaw_min_deg: lo,
        view_yaw_max_deg: hi,
        fov_cap_deg: cap,
        aspect,
        goals_deg: goals_deg.to_vec(),
    }
}

/// The pose for planned (yaw, FOV) at the held level pitch.
pub fn pose(
    level: &RigLevel,
    level_pitch_rad: f32,
    yaw_deg: f64,
    fov_deg: f64,
) -> ViewportPosition {
    let yaw = yaw_deg.to_radians() as f32;
    ViewportPosition {
        yaw,
        pitch: level.world_pitch_for_level(yaw, level_pitch_rad),
        fov_degrees: Some(fov_deg as f32),
    }
}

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

    fn ensure_plan(&mut self, ctx: &PanContext<'_>) {
        if self.plan.is_some() || self.failed {
            return;
        }
        let level = self.level(ctx);
        let scene = plan_scene(
            ctx.coverage,
            ctx.aspect,
            &level,
            self.level_pitch_rad,
            &self.config,
            &self.goals_deg,
        );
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
            Some((yaw_deg, fov_deg)) => pose(&level, self.level_pitch_rad, yaw_deg, fov_deg),
            None => ctx.previous_position,
        }
    }

    fn wants_pose_smoothing(&self) -> bool {
        false
    }
}

/// How long recent samples are kept for re-planning, seconds: enough for
/// the still-ball rule (3 s) to see a ball that has been lying still, and
/// to bridge a short gap in the ball's detections at the window start.
const HISTORY_SECS: f64 = 5.0;

/// Fewest player sightings before the light mode fixes its tilt.
const PITCH_MIN_PLAYERS: usize = 30;

/// Light mode: plans during a normal export from the tracker's view of
/// the lookahead buffer (the ball as the live tracker follows it),
/// re-planning every [`replan_secs`](PlannerConfig::replan_secs).
///
/// The level pitch comes from the config, or else is fixed once from the
/// players seen in the first lookahead window (their median height plus
/// the field panner's framing bias).
pub struct LivePlannedPanner {
    fps: f64,
    goals_deg: Vec<f64>,
    config: PlannerConfig,
    level_pitch_rad: Option<f32>,
    rig_level: Option<RigLevel>,
    planner: Option<RollingPlanner>,
    history: std::collections::VecDeque<PlanSample>,
    failed: bool,
    warned_no_lookahead: bool,
}

impl LivePlannedPanner {
    /// A light-mode planned camera for a `fps` source, with the given
    /// goal yaws (degrees, for "goal ahead").
    pub fn new(fps: f32, goals_deg: Vec<f64>, config: PlannerConfig) -> Self {
        Self {
            fps: f64::from(fps.max(1.0)),
            goals_deg,
            level_pitch_rad: config.pitch_deg.map(|p| (p as f32).to_radians()),
            config,
            rig_level: None,
            planner: None,
            history: std::collections::VecDeque::new(),
            failed: false,
            warned_no_lookahead: false,
        }
    }

    fn sample(world: &WorldState, secs: f64) -> PlanSample {
        let tracking = |s: TrackState| matches!(s, TrackState::Tracking);
        let players: Vec<f64> = world
            .players
            .iter()
            .filter(|p| tracking(p.state))
            .map(|p| f64::from(p.yaw).to_degrees())
            .collect();
        PlanSample {
            secs,
            ball_yaw_deg: world
                .ball
                .as_ref()
                .filter(|b| tracking(b.state))
                .map(|b| f64::from(b.yaw).to_degrees()),
            players_yaw_deg: (!players.is_empty()).then_some(players),
        }
    }

    /// Fix the level pitch from the players in `worlds`, once enough are
    /// seen.
    fn settle_pitch(&mut self, level: &RigLevel, worlds: &[&WorldState]) {
        if self.level_pitch_rad.is_some() {
            return;
        }
        let mut pitches: Vec<f32> = worlds
            .iter()
            .flat_map(|w| w.players.iter())
            .filter(|p| matches!(p.state, TrackState::Tracking))
            .map(|p| level.to_level(p.yaw, p.pitch).1)
            .collect();
        if pitches.len() < PITCH_MIN_PLAYERS {
            return;
        }
        pitches.sort_by(f32::total_cmp);
        let bias = crate::panners::FieldPannerConfig::default().pitch_bias;
        let p = pitches[pitches.len() / 2] + bias;
        log::info!(
            "Planned camera (light): tilt held at {:.1} deg against the horizon \
             (median player height in the first lookahead + {:.1} deg)",
            p.to_degrees(),
            bias.to_degrees()
        );
        self.level_pitch_rad = Some(p);
    }
}

impl Panner for LivePlannedPanner {
    fn decide(&mut self, world: &WorldState, ctx: &PanContext<'_>) -> ViewportPosition {
        self.decide_with_lookahead(world, &[], ctx)
    }

    fn decide_with_lookahead(
        &mut self,
        world: &WorldState,
        future: &[WorldState],
        ctx: &PanContext<'_>,
    ) -> ViewportPosition {
        if self.failed {
            return ctx.previous_position;
        }
        // (The buffer also empties at the end of the video: warn only when
        // there is no lookahead from the start.)
        if future.is_empty() && self.planner.is_none() && !self.warned_no_lookahead {
            log::warn!(
                "Planned camera (light): no lookahead - the camera can only react; \
                 set a lookahead of several seconds"
            );
            self.warned_no_lookahead = true;
        }
        let now = ctx.source_secs.unwrap_or(ctx.frame_index as f64 / self.fps);
        let level = *self
            .rig_level
            .get_or_insert_with(|| RigLevel::from_calibration(ctx.calibration));
        self.history.push_back(Self::sample(world, now));
        while self
            .history
            .front()
            .is_some_and(|s| s.secs < now - HISTORY_SECS)
        {
            self.history.pop_front();
        }
        if self.level_pitch_rad.is_none() {
            let worlds: Vec<&WorldState> = std::iter::once(world).chain(future).collect();
            self.settle_pitch(&level, &worlds);
        }
        let Some(level_pitch) = self.level_pitch_rad else {
            return ctx.previous_position;
        };
        if self.planner.is_none() {
            let scene = plan_scene(
                ctx.coverage,
                ctx.aspect,
                &level,
                level_pitch,
                &self.config,
                &self.goals_deg,
            );
            match RollingPlanner::new(scene, self.config.clone()) {
                Ok(p) => self.planner = Some(p),
                Err(e) => {
                    log::error!("Planned camera (light): {e}; the camera stays where it is");
                    self.failed = true;
                    return ctx.previous_position;
                }
            }
        }
        let Some(planner) = self.planner.as_mut() else {
            return ctx.previous_position;
        };
        if planner.due(now) {
            let samples: Vec<PlanSample> = self
                .history
                .iter()
                .cloned()
                .chain(
                    future
                        .iter()
                        .enumerate()
                        .map(|(i, w)| Self::sample(w, now + (i + 1) as f64 / self.fps)),
                )
                .collect();
            if let Err(e) = planner.replan(now, &samples) {
                log::error!("Planned camera (light): {e}; the camera stays where it is");
                self.failed = true;
                return ctx.previous_position;
            }
        }
        match planner.at(now) {
            Some((yaw_deg, fov_deg)) => pose(&level, level_pitch, yaw_deg, fov_deg),
            None => ctx.previous_position,
        }
    }

    fn wants_pose_smoothing(&self) -> bool {
        false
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
            .map(|i| {
                let ball = if i < 100 { -40.0 } else { 50.0 };
                PlanSample {
                    secs: 50.0 + i as f64 * 0.1,
                    ball_yaw_deg: Some(ball),
                    // Players around the ball (a lone still ball counts
                    // as a spare one).
                    players_yaw_deg: Some(vec![ball - 2.0, ball + 1.0, ball + 3.0]),
                }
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
