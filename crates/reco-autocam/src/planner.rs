//! Camera path planning: choose the whole camera path (pan and zoom) at
//! once from detections known in advance, instead of reacting frame by
//! frame.
//!
//! The plan minimises camera motion the way a camera operator does: hold
//! still while the play stays in view, then make one short, deliberate
//! move. It is an L1-optimal path (after Grundmann, Kwatra & Essa, "Auto-
//! directed video stabilization with robust L1 optimal camera paths",
//! 2011), solved as a linear program with [Clarabel](https://clarabel.org):
//!
//! - **Cost:** pan and zoom speed, acceleration and jerk (L1, which gives
//!   still holds joined by smooth moves), a cost per second spent moving
//!   (reweighted L1, so a move is short instead of a slow drift), and a
//!   preference for a tight shot.
//! - **Ball in frame** with a margin: a strong (soft) rule where the ball
//!   was seen, a weaker one across short gaps between sightings. When the
//!   ball is beyond the panorama the camera waits at the edge.
//! - **Players:** the middle of the player group (a percentile band) should
//!   be in frame (weak).
//! - **Goal ahead:** when the ball moves fast toward a goal near it, the
//!   goal should come into view.
//! - **Half-court views** (basketball, off by default): while play is on
//!   one half, that half's end of the field should be in view, so the
//!   camera rests on the half-court view and only follows the ball across
//!   (see [`PlannerConfig::half_court_weight`]); the half is let go just
//!   before play moves to the other one, so the camera leads the ball
//!   carrier there (see [`PlannerConfig::half_court_release_secs`]).
//! - **Limits (hard):** zoom range, the panorama edges, maximum pan speed.
//!
//! Angles here are yaw in degrees; the zoom is the horizontal half-width
//! of the view in degrees (the renderer's FOV is vertical, see
//! [`fov_from_half_width`]). Pitch is not planned: the caller locks it.
//!
//! Long runs are planned in overlapping windows (see
//! [`PlannerConfig::window_secs`]), each starting from where the previous
//! committed part ended, which keeps the solve fast; a window of a minute
//! or more plans almost exactly as the whole run would.
//!
//! Two modes ([`PlanMode`]): [`plan_camera`] plans a whole run from
//! detections saved in an earlier pass; [`RollingPlanner`] plans during a
//! normal export, every second re-planning over what the lookahead buffer
//! holds (a light mode: about 10 s of lookahead comes close to the whole
//! run, much less moves late).

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolver, IPSolver, SolverStatus, SupportedConeT,
};
use serde::{Deserialize, Serialize};

/// Planner tuning. All angles in degrees, times in seconds.
///
/// The user-facing knobs are [`still_weight`](Self::still_weight)
/// (steady vs following), [`smooth_weights`](Self::smooth_weights)
/// (gentle vs crisp moves), [`tight_weight`](Self::tight_weight) (tight vs
/// wide) and the limits; the rest are fixed tuning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlannerConfig {
    /// Plan time step, seconds. The plan is interpolated between steps.
    pub step_secs: f64,
    /// Tightest zoom, vertical FOV in degrees.
    pub fov_tight_deg: f64,
    /// Widest zoom, vertical FOV in degrees (also capped by what the
    /// panorama allows, see [`PlanScene::fov_cap_deg`]).
    pub fov_wide_deg: f64,
    /// Hard pan speed limit, degrees per second.
    pub max_pan_speed_deg_s: f64,
    /// How far inside the frame edge the ball should stay, degrees.
    pub ball_margin_deg: f64,
    /// Margin around the player band, degrees.
    pub player_margin_deg: f64,
    /// Cost per degree per second of the ball outside its margin, where
    /// the ball was seen.
    pub ball_weight: f64,
    /// The same across a short gap between two sightings (the ball's
    /// position there is interpolated, so it counts less).
    pub ball_gap_weight: f64,
    /// Longest gap between ball sightings that is bridged, seconds.
    pub max_ball_gap_secs: f64,
    /// A ball that stays within [`still_ball_radius_deg`] this long, with
    /// no player within [`still_ball_player_deg`], is taken for an object
    /// (a spare ball, a cone) and ignored, seconds. `0` disables.
    ///
    /// [`still_ball_radius_deg`]: Self::still_ball_radius_deg
    /// [`still_ball_player_deg`]: Self::still_ball_player_deg
    pub still_ball_secs: f64,
    /// How far a "still" ball may move, degrees.
    pub still_ball_radius_deg: f64,
    /// A player this close (degrees) keeps a still ball in play (a ball
    /// waiting for a restart).
    pub still_ball_player_deg: f64,
    /// Cost per degree per second of the player band outside the frame.
    pub player_weight: f64,
    /// Lower and upper percentile (0..1) of player yaws that make the band.
    pub player_band: (f64, f64),
    /// Fewest players for a band.
    pub min_players: usize,
    /// How long a player detection counts after it was made, seconds.
    pub player_hold_secs: f64,
    /// Cost per degree per second of an approached goal outside the frame.
    pub goal_weight: f64,
    /// Ball speed toward a goal that counts as an attack, degrees/second.
    pub goal_speed_deg_s: f64,
    /// How close (degrees) to the goal the ball must be.
    pub goal_near_deg: f64,
    /// How long the goal is kept in view after an attack is seen, seconds.
    pub goal_hold_secs: f64,
    /// Half-court views: cost per degree per second of the end of the
    /// half where play is (the ball, or the middle of the players while
    /// the ball is lost) outside the frame. `0` turns it off. Weaker than
    /// the ball rule, so in transition the ball leads; once play settles
    /// the camera holds with that end at the frame edge. Needs the field
    /// ends ([`PlanScene::goals_deg`]).
    pub half_court_weight: f64,
    /// How far past midcourt (degrees) play must go before the half-court
    /// view switches sides, so play around the line doesn't flip it.
    pub half_court_switch_deg: f64,
    /// Half-court views: let go of the half while play is about to move
    /// to the other one - the half switches within this many seconds
    /// (the ball is brought up or passed across) and the players are
    /// already past midcourt or spread over both halves, or the ball is
    /// lost - so the camera leads the ball carrier toward the waiting
    /// players (or follows the players over) instead of holding the empty
    /// half. With the ball lost the half is held until the players start
    /// back. `0` turns it off.
    pub half_court_release_secs: f64,
    /// While the half is let go: the players' rule weight (in place of
    /// [`player_weight`](Self::player_weight) when higher), so the
    /// frame leans toward the waiting players.
    pub half_court_lead_weight: f64,
    /// With goals marked on the field mask: how far inside the frame edge
    /// (degrees) a goal is held when the frame reaches for it (half-court
    /// views, fast attacks), so the basket sits in the picture rather
    /// than on its edge. The field ends passed in
    /// [`PlanScene::goals_deg`] are the goals moved this far outward.
    pub goal_inset_deg: f64,
    /// Keep the view inside what the cameras cover: the widest zoom is
    /// capped at the panorama's narrowest height (see
    /// [`PlanScene::fov_cap_deg`]). Off allows black edges in exchange
    /// for wider shots.
    pub fit_coverage: bool,
    /// Cost per degree per second of view half-width: higher = tighter
    /// shots, more moving. Used when no
    /// [`preferred_fov_deg`](Self::preferred_fov_deg) is set.
    pub tight_weight: f64,
    /// The preferred view, vertical FOV in degrees (as framed by the user):
    /// the plan stays at or tighter than this and only goes wider when it
    /// would otherwise have to move (up to the widest zoom). `None`: the
    /// plain [`tight_weight`](Self::tight_weight) preference.
    pub preferred_fov_deg: Option<f64>,
    /// Cost per degree per second wider than the preferred view.
    pub preferred_weight: f64,
    /// Pan cost of speed, acceleration and jerk (per step differences).
    /// Higher acceleration/jerk costs = gentler moves.
    pub smooth_weights: [f64; 3],
    /// The same for zoom.
    pub zoom_smooth_weights: [f64; 3],
    /// Cost per second the camera pans: higher = longer holds and short
    /// moves ("steady"), lower = follows the play more ("following").
    pub still_weight: f64,
    /// The same for zoom changes.
    pub zoom_still_weight: f64,
    /// Speed (degrees/second) below which the camera counts as still for
    /// the moving cost.
    pub still_speed_deg_s: f64,
    /// Rounds of reweighting for the moving cost (0 turns it off).
    pub still_rounds: usize,
    /// Planning window, seconds: each window sees this far ahead.
    pub window_secs: f64,
    /// How much of each window is kept before the next is planned.
    pub commit_secs: f64,
    /// A gap in the detections longer than this starts a new section,
    /// planned on its own (cut parts of a video), seconds.
    pub section_gap_secs: f64,
    /// [`RollingPlanner`]: re-plan this often, seconds.
    pub replan_secs: f64,
    /// Camera tilt held against the horizon, degrees (level frame, see
    /// [`RigLevel`](reco_core::lens::rig_correction::RigLevel)). `None`:
    /// the players' median height plus the field panner's default framing
    /// bias, as the field panner frames them.
    pub pitch_deg: Option<f64>,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            step_secs: 0.1,
            fov_tight_deg: 22.0,
            fov_wide_deg: 58.0,
            max_pan_speed_deg_s: 20.0,
            ball_margin_deg: 6.0,
            player_margin_deg: 2.0,
            ball_weight: 100.0,
            ball_gap_weight: 10.0,
            max_ball_gap_secs: 2.0,
            still_ball_secs: 3.0,
            still_ball_radius_deg: 1.0,
            still_ball_player_deg: 5.0,
            player_weight: 1.0,
            player_band: (0.2, 0.8),
            min_players: 4,
            player_hold_secs: 0.5,
            goal_weight: 5.0,
            goal_speed_deg_s: 8.0,
            goal_near_deg: 35.0,
            goal_hold_secs: 2.0,
            half_court_weight: 0.0,
            half_court_switch_deg: 8.0,
            half_court_release_secs: 6.0,
            half_court_lead_weight: 3.0,
            goal_inset_deg: 10.0,
            fit_coverage: true,
            tight_weight: 1.0,
            preferred_fov_deg: None,
            preferred_weight: 3.0,
            smooth_weights: [10.0, 20.0, 100.0],
            zoom_smooth_weights: [10.0, 20.0, 100.0],
            still_weight: 40.0,
            zoom_still_weight: 10.0,
            still_speed_deg_s: 0.5,
            still_rounds: 4,
            window_secs: 60.0,
            commit_secs: 30.0,
            section_gap_secs: 1.0,
            replan_secs: 1.0,
            pitch_deg: None,
        }
    }
}

impl PlannerConfig {
    /// Check the values at the API boundary.
    pub fn validate(&self) -> Result<(), String> {
        let pos = |name: &str, v: f64| {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                Err(format!("planner {name} must be > 0, got {v}"))
            }
        };
        let nonneg = |name: &str, v: f64| {
            if v.is_finite() && v >= 0.0 {
                Ok(())
            } else {
                Err(format!("planner {name} must be >= 0, got {v}"))
            }
        };
        pos("step_secs", self.step_secs)?;
        pos("fov_tight_deg", self.fov_tight_deg)?;
        pos("fov_wide_deg", self.fov_wide_deg)?;
        if self.fov_tight_deg > self.fov_wide_deg || self.fov_wide_deg >= 170.0 {
            return Err(format!(
                "planner zoom range must be tight <= wide < 170 degrees, got {} and {}",
                self.fov_tight_deg, self.fov_wide_deg
            ));
        }
        pos("max_pan_speed_deg_s", self.max_pan_speed_deg_s)?;
        pos("window_secs", self.window_secs)?;
        pos("commit_secs", self.commit_secs)?;
        pos("replan_secs", self.replan_secs)?;
        if self.commit_secs > self.window_secs {
            return Err("planner commit_secs must not exceed window_secs".into());
        }
        let (lo, hi) = self.player_band;
        if !(0.0..=1.0).contains(&lo) || !(0.0..=1.0).contains(&hi) || lo > hi {
            return Err(format!(
                "planner player_band must be 0 <= lo <= hi <= 1, got {lo}, {hi}"
            ));
        }
        for (name, v) in [
            ("ball_margin_deg", self.ball_margin_deg),
            ("player_margin_deg", self.player_margin_deg),
            ("ball_weight", self.ball_weight),
            ("ball_gap_weight", self.ball_gap_weight),
            ("max_ball_gap_secs", self.max_ball_gap_secs),
            ("still_ball_secs", self.still_ball_secs),
            ("still_ball_radius_deg", self.still_ball_radius_deg),
            ("still_ball_player_deg", self.still_ball_player_deg),
            ("player_weight", self.player_weight),
            ("player_hold_secs", self.player_hold_secs),
            ("goal_weight", self.goal_weight),
            ("goal_speed_deg_s", self.goal_speed_deg_s),
            ("goal_near_deg", self.goal_near_deg),
            ("goal_hold_secs", self.goal_hold_secs),
            ("half_court_weight", self.half_court_weight),
            ("half_court_switch_deg", self.half_court_switch_deg),
            ("half_court_release_secs", self.half_court_release_secs),
            ("half_court_lead_weight", self.half_court_lead_weight),
            ("goal_inset_deg", self.goal_inset_deg),
            ("tight_weight", self.tight_weight),
            ("preferred_weight", self.preferred_weight),
            ("still_weight", self.still_weight),
            ("zoom_still_weight", self.zoom_still_weight),
            ("section_gap_secs", self.section_gap_secs),
        ] {
            nonneg(name, v)?;
        }
        pos("still_speed_deg_s", self.still_speed_deg_s)?;
        if let Some(p) = self.preferred_fov_deg
            && !(p.is_finite() && p > 0.0 && p < 170.0)
        {
            return Err(format!(
                "planner preferred_fov_deg must be between 0 and 170, got {p}"
            ));
        }
        if let Some(p) = self.pitch_deg
            && !(p.is_finite() && p.abs() < 90.0)
        {
            return Err(format!(
                "planner pitch_deg must be between -90 and 90, got {p}"
            ));
        }
        for w in self.smooth_weights.iter().chain(&self.zoom_smooth_weights) {
            nonneg("smooth weight", *w)?;
        }
        Ok(())
    }
}

/// How the planned camera gets its detections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlanMode {
    /// Two passes: plan the whole run from detections saved earlier.
    #[default]
    Full,
    /// One pass: plan during the export over the lookahead buffer.
    Light,
}

/// What was seen at one moment (one detector call), in panorama yaw.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlanSample {
    /// Source time, seconds.
    pub secs: f64,
    /// The ball, when one was chosen at this moment.
    pub ball_yaw_deg: Option<f64>,
    /// The players, when players were detected at this moment.
    pub players_yaw_deg: Option<Vec<f64>>,
}

/// The panorama the plan must fit, from the renderer's coverage.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanScene {
    /// Leftmost (lowest) yaw the view may show, degrees.
    pub view_yaw_min_deg: f64,
    /// Rightmost (highest) yaw the view may show, degrees.
    pub view_yaw_max_deg: f64,
    /// Widest vertical FOV the renderer allows, degrees.
    pub fov_cap_deg: f64,
    /// Output aspect ratio (width / height).
    pub aspect: f64,
    /// Goal yaws (degrees) for "goal ahead"; empty turns it off.
    pub goals_deg: Vec<f64>,
}

/// Horizontal half-width (degrees) of a view with vertical FOV `fov_v_deg`.
pub fn half_width_from_fov(fov_v_deg: f64, aspect: f64) -> f64 {
    ((fov_v_deg * 0.5).to_radians().tan() * aspect)
        .atan()
        .to_degrees()
}

/// Vertical FOV (degrees) of a view with horizontal half-width `half_deg`.
pub fn fov_from_half_width(half_deg: f64, aspect: f64) -> f64 {
    2.0 * (half_deg.to_radians().tan() / aspect).atan().to_degrees()
}

/// One continuously planned stretch.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanSection {
    /// Source time of the first step, seconds.
    pub start_secs: f64,
    /// Time between steps, seconds.
    pub step_secs: f64,
    /// Camera yaw per step, degrees.
    pub yaw_deg: Vec<f64>,
    /// View half-width per step, degrees.
    pub half_width_deg: Vec<f64>,
}

impl PlanSection {
    fn end_secs(&self) -> f64 {
        self.start_secs + (self.yaw_deg.len().saturating_sub(1)) as f64 * self.step_secs
    }

    fn at(&self, secs: f64) -> (f64, f64) {
        let n = self.yaw_deg.len();
        let x = ((secs - self.start_secs) / self.step_secs).clamp(0.0, (n - 1) as f64);
        let i = (x.floor() as usize).min(n - 1);
        let j = (i + 1).min(n - 1);
        let f = x - i as f64;
        let lerp = |v: &[f64]| v[i] + (v[j] - v[i]) * f;
        (lerp(&self.yaw_deg), lerp(&self.half_width_deg))
    }
}

/// A planned camera path.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraPlan {
    /// Planned stretches in time order.
    pub sections: Vec<PlanSection>,
    /// Output aspect ratio the plan was made for.
    pub aspect: f64,
}

/// Summary numbers for a plan (for logs and comparisons).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanStats {
    /// Planned seconds.
    pub secs: f64,
    /// Total pan travel, degrees.
    pub pan_travel_deg: f64,
    /// Total change of the view half-width, degrees.
    pub zoom_travel_deg: f64,
    /// Fraction of the time the camera pans.
    pub moving_fraction: f64,
    /// Number of separate pans.
    pub moves: usize,
    /// Mean horizontal view width, degrees.
    pub mean_width_deg: f64,
}

impl CameraPlan {
    /// Camera yaw (degrees) and vertical FOV (degrees) at source time
    /// `secs`, or `None` outside every section (before the first, the
    /// first step is used; after the last, the last step).
    pub fn at(&self, secs: f64) -> Option<(f64, f64)> {
        let first = self.sections.first()?;
        let last = self.sections.last()?;
        let s = if secs <= first.start_secs {
            first
        } else if secs >= last.end_secs() {
            last
        } else {
            self.sections
                .iter()
                .find(|s| s.start_secs <= secs && secs <= s.end_secs())?
        };
        let (yaw, half) = s.at(secs);
        Some((yaw, fov_from_half_width(half, self.aspect)))
    }

    /// Summary numbers.
    pub fn stats(&self) -> PlanStats {
        let (mut secs, mut pan, mut zoom, mut moving, mut moves, mut width, mut n) =
            (0.0, 0.0, 0.0, 0usize, 0usize, 0.0, 0usize);
        let mut steps = 0usize;
        for s in &self.sections {
            secs += s.end_secs() - s.start_secs;
            let mut was_moving = false;
            for k in 1..s.yaw_deg.len() {
                let d = (s.yaw_deg[k] - s.yaw_deg[k - 1]).abs();
                pan += d;
                zoom += (s.half_width_deg[k] - s.half_width_deg[k - 1]).abs();
                let m = d / s.step_secs > 0.5;
                moving += m as usize;
                moves += (m && !was_moving) as usize;
                was_moving = m;
                steps += 1;
            }
            width += s.half_width_deg.iter().sum::<f64>() * 2.0;
            n += s.half_width_deg.len();
        }
        PlanStats {
            secs,
            pan_travel_deg: pan,
            zoom_travel_deg: zoom,
            moving_fraction: moving as f64 / steps.max(1) as f64,
            moves,
            mean_width_deg: width / n.max(1) as f64,
        }
    }
}

/// Why a plan could not be made.
#[derive(Debug, Clone, PartialEq)]
pub enum PlanError {
    /// The configuration is invalid.
    Config(String),
    /// There is nothing to plan.
    NoSamples,
    /// The solver failed on a window.
    Solver(String),
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(e) => write!(f, "invalid planner settings: {e}"),
            Self::NoSamples => write!(f, "no detections to plan from"),
            Self::Solver(e) => write!(f, "camera path solver failed: {e}"),
        }
    }
}

impl std::error::Error for PlanError {}

/// Plan the camera for `samples` (in time order, or they are sorted).
pub fn plan_camera(
    samples: &[PlanSample],
    scene: &PlanScene,
    cfg: &PlannerConfig,
) -> Result<CameraPlan, PlanError> {
    cfg.validate().map_err(PlanError::Config)?;
    check_scene(scene)?;
    let mut samples: Vec<&PlanSample> = samples.iter().filter(|s| s.secs.is_finite()).collect();
    if samples.is_empty() {
        return Err(PlanError::NoSamples);
    }
    samples.sort_by(|a, b| a.secs.total_cmp(&b.secs));
    let mut sections = Vec::new();
    let mut from = 0;
    for i in 1..=samples.len() {
        if i == samples.len() || samples[i].secs - samples[i - 1].secs > cfg.section_gap_secs {
            sections.push(plan_section(&samples[from..i], scene, cfg)?);
            from = i;
        }
    }
    Ok(CameraPlan {
        sections,
        aspect: scene.aspect,
    })
}

/// Per-step inputs of one section.
struct Grid {
    /// Ball yaw per step (observed or bridged), `NaN` when unknown.
    ball: Vec<f64>,
    /// Ball rule weight per step (0 = none).
    ball_w: Vec<f64>,
    /// For bridged steps: the step of the next sighting (it must be in
    /// view of the window for the bridge to count), else `usize::MAX`.
    gap_end: Vec<usize>,
    /// Player band per step.
    band: Vec<Option<(f64, f64)>>,
    /// Goal to keep in view per step.
    goal: Vec<Option<f64>>,
    /// Field end of the half where play is, per step (half-court views):
    /// its yaw and whether it is the high (right-edge) end.
    half: Vec<Option<(f64, bool)>>,
    /// Steps where the half is let go so the camera leads play to the
    /// other half (see [`PlannerConfig::half_court_release_secs`]).
    lead: Vec<bool>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let x = p * (sorted.len() - 1) as f64;
    let i = x.floor() as usize;
    let j = (i + 1).min(sorted.len() - 1);
    sorted[i] + (sorted[j] - sorted[i]) * (x - i as f64)
}

/// Steps `0..n` from `t0` (seconds); samples outside are ignored.
fn build_grid(
    samples: &[&PlanSample],
    t0: f64,
    n: usize,
    scene: &PlanScene,
    cfg: &PlannerConfig,
) -> Grid {
    let dt = cfg.step_secs;
    let step_of = |t: f64| {
        let k = ((t - t0) / dt).floor();
        (k >= 0.0 && (k as usize) < n).then_some(k as usize)
    };

    let mut sum = vec![0.0; n];
    let mut cnt = vec![0usize; n];
    let mut players: Vec<Option<(f64, &Vec<f64>)>> = vec![None; n];
    for s in samples {
        let Some(k) = step_of(s.secs) else {
            continue;
        };
        if let Some(y) = s.ball_yaw_deg.filter(|y| y.is_finite()) {
            sum[k] += y;
            cnt[k] += 1;
        }
        if let Some(p) = &s.players_yaw_deg {
            players[k] = Some((s.secs, p));
        }
    }
    let mut ball: Vec<f64> = (0..n)
        .map(|k| {
            if cnt[k] > 0 {
                sum[k] / cnt[k] as f64
            } else {
                f64::NAN
            }
        })
        .collect();
    let mut ball_w: Vec<f64> = ball
        .iter()
        .map(|b| if b.is_nan() { 0.0 } else { cfg.ball_weight })
        .collect();
    let mut gap_end = vec![usize::MAX; n];
    drop_still_balls(&mut ball, &mut ball_w, &mut cnt, &players, cfg);
    let seen: Vec<usize> = (0..n).filter(|&k| cnt[k] > 0).collect();
    for w in seen.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b - a > 1 && (b - a) as f64 * dt <= cfg.max_ball_gap_secs {
            for k in a + 1..b {
                let f = (k - a) as f64 / (b - a) as f64;
                ball[k] = ball[a] * (1.0 - f) + ball[b] * f;
                ball_w[k] = cfg.ball_gap_weight;
                gap_end[k] = b;
            }
        }
    }

    let mut band = vec![None; n];
    // The median player, for half-court views.
    let mut median = vec![None; n];
    let mut last: Option<(f64, &Vec<f64>)> = None;
    for k in 0..n {
        if players[k].is_some() {
            last = players[k];
        }
        let now = t0 + (k + 1) as f64 * dt;
        if let Some((t, p)) = last.filter(|(t, _)| now - t <= cfg.player_hold_secs + dt) {
            let _ = t;
            let mut ys: Vec<f64> = p.iter().copied().filter(|y| y.is_finite()).collect();
            if ys.len() >= cfg.min_players.max(1) {
                ys.sort_by(f64::total_cmp);
                band[k] = Some((
                    percentile(&ys, cfg.player_band.0),
                    percentile(&ys, cfg.player_band.1),
                ));
                median[k] = Some(percentile(&ys, 0.5));
            }
        }
    }

    // Goal ahead: ball (interpolated over sightings) moving fast toward a
    // goal it is near.
    let mut goal = vec![None; n];
    if !scene.goals_deg.is_empty() && seen.len() >= 2 {
        let interp = |k: usize| -> f64 {
            match seen.binary_search(&k) {
                Ok(i) => ball[seen[i]],
                Err(0) => ball[seen[0]],
                Err(i) if i >= seen.len() => ball[seen[seen.len() - 1]],
                Err(i) => {
                    let (a, b) = (seen[i - 1], seen[i]);
                    let f = (k - a) as f64 / (b - a) as f64;
                    ball[a] * (1.0 - f) + ball[b] * f
                }
            }
        };
        let half = ((0.5 / dt).round() as usize).max(1);
        let hold = (cfg.goal_hold_secs / dt).round() as usize;
        for (k, &w) in ball_w.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let (a, b) = (k.saturating_sub(half), (k + half).min(n - 1));
            if b == a {
                continue;
            }
            let v = (interp(b) - interp(a)) / ((b - a) as f64 * dt);
            let here = interp(k);
            for &g in &scene.goals_deg {
                let toward = (g - here) * v > 0.0;
                if toward
                    && v.abs() >= cfg.goal_speed_deg_s
                    && (g - here).abs() <= cfg.goal_near_deg
                {
                    for slot in goal.iter_mut().skip(k).take(hold.max(1)) {
                        *slot = Some(g);
                    }
                }
            }
        }
    }
    let (half, lead) = half_court_ends(&ball, &band, &median, scene, cfg);
    Grid {
        ball,
        ball_w,
        gap_end,
        band,
        goal,
        half,
        lead,
    }
}

/// For half-court views: per step, the field end of the half where play
/// is. Play is the ball where known (seen or bridged), else the middle of
/// the player band; the side changes only once play is
/// [`half_court_switch_deg`](PlannerConfig::half_court_switch_deg) past
/// midcourt. `None` everywhere when the rule is off or the field ends
/// are unknown, and before play is first located.
///
/// Also `None` where the half is let go ahead of a switch (see
/// [`PlannerConfig::half_court_release_secs`]); those steps are marked
/// in the second list.
/// Players spread over both halves: the middle of the group (the player
/// band) spans at least this share of the court.
const SPREAD_SHARE: f64 = 0.3;

/// Players are still moving into a half while the middle of the group
/// gets more than this much further into it before play leaves (degrees;
/// less is detection jitter).
const STILL_ARRIVING_DEG: f64 = 2.0;

fn half_court_ends(
    ball: &[f64],
    band: &[Option<(f64, f64)>],
    median: &[Option<f64>],
    scene: &PlanScene,
    cfg: &PlannerConfig,
) -> (Vec<Option<(f64, bool)>>, Vec<bool>) {
    let n = ball.len();
    let ends = match scene.goals_deg.as_slice() {
        [a, b] if cfg.half_court_weight > 0.0 && a.is_finite() && b.is_finite() && a != b => {
            (a.min(*b), a.max(*b))
        }
        _ => return (vec![None; n], vec![false; n]),
    };
    let mid = (ends.0 + ends.1) * 0.5;
    let mut side: Option<(f64, bool)> = None;
    let mut sides: Vec<Option<(f64, bool)>> = (0..n)
        .map(|k| {
            let play = if ball[k].is_finite() {
                Some(ball[k])
            } else {
                band[k].map(|(lo, hi)| (lo + hi) * 0.5)
            };
            if let Some(p) = play {
                let d = p - mid;
                match side {
                    None if d < 0.0 => side = Some((ends.0, false)),
                    None => side = Some((ends.1, true)),
                    Some(_) if d <= -cfg.half_court_switch_deg => side = Some((ends.0, false)),
                    Some(_) if d >= cfg.half_court_switch_deg => side = Some((ends.1, true)),
                    Some(_) => {}
                }
            }
            side
        })
        .collect();
    let mut lead = vec![false; n];
    let reach = (cfg.half_court_release_secs / cfg.step_secs).round() as usize;
    if reach == 0 {
        return (sides, lead);
    }
    // The step at which each step's half next changes.
    let mut next_switch = vec![usize::MAX; n];
    for k in (0..n.saturating_sub(1)).rev() {
        next_switch[k] = if sides[k + 1].map(|s| s.1) != sides[k].map(|s| s.1) {
            k + 1
        } else {
            next_switch[k + 1]
        };
    }
    // How far the middle of a player band is into the half.
    let depth = |(lo, hi): (f64, f64), high: bool| {
        let d = (lo + hi) * 0.5 - mid;
        if high { d } else { -d }
    };
    let mut last_band = None;
    for k in 0..n {
        if band[k].is_some() {
            last_band = band[k].zip(median[k]);
        }
        let (Some((_, high)), Some(((lo, hi), middle))) = (sides[k], last_band) else {
            continue;
        };
        if next_switch[k] == usize::MAX || next_switch[k] - k > reach {
            continue;
        }
        // Most players already on the half play is heading to (the
        // median player past midcourt), or spread over both halves (the
        // middle of the group across midcourt and over a good part of the
        // court: not just a tight group crossing together).
        let ahead = if high { middle < mid } else { middle > mid };
        let spread = lo < mid && hi > mid && hi - lo >= SPREAD_SHARE * (ends.1 - ends.0);
        // With the ball unknown the players are what moves play across:
        // follow them over once they have started back, not while they
        // are still moving into this half (a short visit would never get
        // its half-court view).
        let here = depth((lo, hi), high);
        let leaving = || {
            !band[k + 1..next_switch[k]]
                .iter()
                .flatten()
                .any(|&b| depth(b, high) > here + STILL_ARRIVING_DEG)
        };
        let lost = !ball[k].is_finite();
        if ahead || spread || (lost && leaving()) {
            sides[k] = None;
            lead[k] = true;
        }
    }
    (sides, lead)
}

/// Forget ball sightings that stay put with no player near: runs of
/// sightings within [`still_ball_radius_deg`](PlannerConfig::still_ball_radius_deg)
/// of the run's first one lasting longer than
/// [`still_ball_secs`](PlannerConfig::still_ball_secs).
fn drop_still_balls(
    ball: &mut [f64],
    ball_w: &mut [f64],
    cnt: &mut [usize],
    players: &[Option<(f64, &Vec<f64>)>],
    cfg: &PlannerConfig,
) {
    if cfg.still_ball_secs <= 0.0 {
        return;
    }
    let dt = cfg.step_secs;
    let n = ball.len();
    let hold = ((cfg.player_hold_secs / dt).ceil() as usize).max(1);
    let max_gap = ((cfg.max_ball_gap_secs / dt).round() as usize).max(1);
    // The players last seen at or before each step (within the hold).
    let mut near: Vec<Option<&Vec<f64>>> = vec![None; n];
    let mut last: Option<(usize, &Vec<f64>)> = None;
    for k in 0..n {
        if let Some((_, p)) = players[k] {
            last = Some((k, p));
        }
        near[k] = last.filter(|(j, _)| k - j <= hold).map(|(_, p)| p);
    }
    let obs: Vec<usize> = (0..n).filter(|&k| cnt[k] > 0).collect();
    let mut i = 0;
    while i < obs.len() {
        let anchor = ball[obs[i]];
        let mut j = i;
        while j + 1 < obs.len()
            && obs[j + 1] - obs[j] <= max_gap
            && (ball[obs[j + 1]] - anchor).abs() <= cfg.still_ball_radius_deg
        {
            j += 1;
        }
        if (obs[j] - obs[i]) as f64 * dt > cfg.still_ball_secs {
            for &k in &obs[i..=j] {
                let attended = near[k].is_some_and(|p| {
                    p.iter()
                        .any(|y| (y - ball[k]).abs() <= cfg.still_ball_player_deg)
                });
                if !attended {
                    cnt[k] = 0;
                    ball[k] = f64::NAN;
                    ball_w[k] = 0.0;
                }
            }
        }
        i = j + 1;
    }
}

/// Zoom and panorama limits for `scene`.
fn bounds_for(scene: &PlanScene, cfg: &PlannerConfig) -> Bounds {
    let span = scene.view_yaw_max_deg - scene.view_yaw_min_deg;
    let h_max =
        half_width_from_fov(cfg.fov_wide_deg.min(scene.fov_cap_deg), scene.aspect).min(span * 0.5);
    let h_min = half_width_from_fov(cfg.fov_tight_deg, scene.aspect).min(h_max);
    Bounds {
        h_min,
        h_max,
        lo: scene.view_yaw_min_deg,
        hi: scene.view_yaw_max_deg,
        h_pref: cfg
            .preferred_fov_deg
            .map(|f| half_width_from_fov(f, scene.aspect).clamp(h_min, h_max)),
    }
}

fn check_scene(scene: &PlanScene) -> Result<(), PlanError> {
    let valid = scene.aspect.is_finite()
        && scene.aspect > 0.0
        && scene.view_yaw_min_deg.is_finite()
        && scene.view_yaw_max_deg.is_finite()
        && scene.view_yaw_min_deg < scene.view_yaw_max_deg;
    if valid {
        Ok(())
    } else {
        Err(PlanError::Config(format!("invalid scene {scene:?}")))
    }
}

fn plan_section(
    samples: &[&PlanSample],
    scene: &PlanScene,
    cfg: &PlannerConfig,
) -> Result<PlanSection, PlanError> {
    let dt = cfg.step_secs;
    let t0 = samples[0].secs;
    let n = (((samples[samples.len() - 1].secs - t0) / dt).floor() as usize) + 1;
    let grid = build_grid(samples, t0, n, scene, cfg);
    let bounds = bounds_for(scene, cfg);
    let goals = clamp_goals(&grid.goal, &bounds);
    let halves = clamp_ends(&grid.half, &bounds);

    let window = ((cfg.window_secs / dt).round() as usize).max(8);
    let commit = ((cfg.commit_secs / dt).round() as usize).clamp(1, window);
    let mut yaw = vec![0.0; n];
    let mut half = vec![0.0; n];
    let mut done = 0;
    while done < n {
        let k0 = done.saturating_sub(3);
        let k1 = (done + window).min(n);
        let pinned: Vec<(usize, f64, f64)> =
            (k0..done).map(|k| (k - k0, yaw[k], half[k])).collect();
        let (wy, wh) = solve_window(&grid, &goals, &halves, k0, k1, &pinned, &bounds, cfg)?;
        let upto = if k1 < n { (done + commit).min(n) } else { n };
        yaw[done..upto].copy_from_slice(&wy[done - k0..upto - k0]);
        half[done..upto].copy_from_slice(&wh[done - k0..upto - k0]);
        done = upto;
    }
    Ok(PlanSection {
        start_secs: t0,
        step_secs: dt,
        yaw_deg: yaw,
        half_width_deg: half,
    })
}

/// Plans during an export (light mode): every
/// [`replan_secs`](PlannerConfig::replan_secs) it re-plans from now to
/// the end of what it can see (the lookahead), continuing smoothly from
/// the path already shown.
pub struct RollingPlanner {
    cfg: PlannerConfig,
    scene: PlanScene,
    bounds: Bounds,
    section: Option<PlanSection>,
    next_replan: f64,
}

impl RollingPlanner {
    /// A planner for `scene` with settings `cfg`.
    pub fn new(scene: PlanScene, cfg: PlannerConfig) -> Result<Self, PlanError> {
        cfg.validate().map_err(PlanError::Config)?;
        check_scene(&scene)?;
        Ok(Self {
            bounds: bounds_for(&scene, &cfg),
            cfg,
            scene,
            section: None,
            next_replan: f64::NEG_INFINITY,
        })
    }

    /// Whether a re-plan is due at time `now` (seconds).
    pub fn due(&self, now: f64) -> bool {
        now >= self.next_replan
    }

    /// Re-plan at `now` (seconds) from `samples`: what was seen recently
    /// and what the lookahead shows ahead. The new path starts where the
    /// shown one is at `now`.
    ///
    /// The window starts at the earliest recent sample, so rules that
    /// look back in time (a ball lying still) see the recent past; the
    /// steps already shown are pinned, so the past only informs the plan.
    pub fn replan(&mut self, now: f64, samples: &[PlanSample]) -> Result<(), PlanError> {
        let dt = self.cfg.step_secs;
        let times = samples.iter().map(|s| s.secs).filter(|t| t.is_finite());
        let last = times.clone().fold(now, f64::max);
        let first = times.fold(now, f64::min);
        // Continue from the shown path: pin its steps from the window
        // start (at least three) up to now.
        let (t0, pinned) = match &self.section {
            Some(sec) if now <= sec.end_secs() + dt => {
                let k = (((now - sec.start_secs) / dt).floor().max(0.0) as usize)
                    .min(sec.yaw_deg.len() - 1);
                let from = ((first - sec.start_secs) / dt).ceil().max(0.0) as usize;
                let k0 = from.min(k.saturating_sub(2));
                let pins: Vec<(usize, f64, f64)> = (k0..=k)
                    .map(|j| (j - k0, sec.yaw_deg[j], sec.half_width_deg[j]))
                    .collect();
                (sec.start_secs + k0 as f64 * dt, pins)
            }
            _ => (first, Vec::new()),
        };
        let n = ((((last - t0) / dt).floor() as usize) + 1).max(pinned.len() + 4);
        let refs: Vec<&PlanSample> = samples.iter().collect();
        let grid = build_grid(&refs, t0, n, &self.scene, &self.cfg);
        let goals = clamp_goals(&grid.goal, &self.bounds);
        let halves = clamp_ends(&grid.half, &self.bounds);
        let (yaw, half) = solve_window(
            &grid,
            &goals,
            &halves,
            0,
            n,
            &pinned,
            &self.bounds,
            &self.cfg,
        )?;
        self.section = Some(PlanSection {
            start_secs: t0,
            step_secs: dt,
            yaw_deg: yaw,
            half_width_deg: half,
        });
        self.next_replan = now + self.cfg.replan_secs;
        Ok(())
    }

    /// Camera yaw (degrees) and vertical FOV (degrees) at `secs`, once
    /// planned.
    pub fn at(&self, secs: f64) -> Option<(f64, f64)> {
        let (yaw, half) = self.section.as_ref()?.at(secs);
        Some((yaw, fov_from_half_width(half, self.scene.aspect)))
    }
}

/// With a preferred view: cost per degree per second of half-width below
/// it, a slight lean to the tighter shot.
///
/// On the 11.8.26 test clip a preferred view of 36 deg (vertical) at the
/// default [`PlannerConfig::preferred_weight`] plans like the plain
/// [`PlannerConfig::tight_weight`] default (about 60 deg mean width, 9-10
/// moves in 5 min).
const PREFERRED_LEAN: f64 = 0.05;

struct Bounds {
    h_min: f64,
    h_max: f64,
    lo: f64,
    hi: f64,
    /// Preferred half-width (see [`PlannerConfig::preferred_fov_deg`]).
    h_pref: Option<f64>,
}

/// A goal beyond the panorama is shown as far as the view can reach.
fn clamp_goals(goal: &[Option<f64>], b: &Bounds) -> Vec<Option<f64>> {
    goal.iter()
        .map(|g| g.map(|g| g.clamp(b.lo + 0.5, b.hi - 0.5)))
        .collect()
}

/// Half-court ends beyond the panorama are shown as far as the view can
/// reach (see [`clamp_goals`]).
fn clamp_ends(ends: &[Option<(f64, bool)>], b: &Bounds) -> Vec<Option<(f64, bool)>> {
    ends.iter()
        .map(|e| e.map(|(y, high)| (y.clamp(b.lo + 0.5, b.hi - 0.5), high)))
        .collect()
}

/// Sparse linear program `min q'x` with `rows x <= rhs` (and pinned
/// equalities), assembled row by row.
struct Lp {
    nv: usize,
    q: Vec<f64>,
    eq: Vec<(Vec<(usize, f64)>, f64)>,
    le: Vec<(Vec<(usize, f64)>, f64)>,
}

impl Lp {
    fn var(&mut self, n: usize, cost: f64) -> usize {
        let o = self.nv;
        self.nv += n;
        self.q.extend(std::iter::repeat_n(cost, n));
        o
    }

    fn le(&mut self, terms: Vec<(usize, f64)>, rhs: f64) {
        self.le.push((terms, rhs));
    }

    fn solve(&self, q: &[f64]) -> Result<Vec<f64>, PlanError> {
        let (mut ri, mut ci, mut v, mut b) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (r, (terms, rhs)) in self.eq.iter().chain(&self.le).enumerate() {
            for &(c, x) in terms {
                ri.push(r);
                ci.push(c);
                v.push(x);
            }
            b.push(*rhs);
        }
        let m = b.len();
        let a = CscMatrix::new_from_triplets(m, self.nv, ri, ci, v);
        let p = CscMatrix::zeros((self.nv, self.nv));
        let mut cones = Vec::new();
        if !self.eq.is_empty() {
            cones.push(SupportedConeT::ZeroConeT(self.eq.len()));
        }
        cones.push(SupportedConeT::NonnegativeConeT(self.le.len()));
        let settings = DefaultSettingsBuilder::default()
            .verbose(false)
            .build()
            .map_err(|e| PlanError::Solver(format!("{e:?}")))?;
        let mut solver = DefaultSolver::new(&p, q, &a, &b, &cones, settings)
            .map_err(|e| PlanError::Solver(format!("{e:?}")))?;
        solver.solve();
        match solver.solution.status {
            SolverStatus::Solved | SolverStatus::AlmostSolved => Ok(solver.solution.x.clone()),
            s => Err(PlanError::Solver(format!("{s:?}"))),
        }
    }
}

/// Plan steps `k0..k1`, seeing only what is known before `k1`; `pinned`
/// holds (local step, yaw, half-width) fixed for continuity.
#[allow(clippy::too_many_arguments)]
fn solve_window(
    g: &Grid,
    goals: &[Option<f64>],
    halves: &[Option<(f64, bool)>],
    k0: usize,
    k1: usize,
    pinned: &[(usize, f64, f64)],
    b: &Bounds,
    cfg: &PlannerConfig,
) -> Result<(Vec<f64>, Vec<f64>), PlanError> {
    let dt = cfg.step_secs;
    let n = k1 - k0;
    let mut lp = Lp {
        nv: 0,
        q: Vec::new(),
        eq: Vec::new(),
        le: Vec::new(),
    };
    let y = lp.var(n, 0.0);
    // Zoom preference: a plain cost per degree of width, or (with a
    // preferred view) the cost of each degree beyond it plus a slight
    // lean to tighter so the zoom doesn't float below it.
    let h = match b.h_pref {
        None => lp.var(n, cfg.tight_weight * dt),
        Some(_) => lp.var(n, PREFERRED_LEAN * dt),
    };
    if let Some(pref) = b.h_pref {
        let over = lp.var(n, cfg.preferred_weight * dt);
        for k in 0..n {
            lp.le(vec![(h + k, 1.0), (over + k, -1.0)], pref); // h - over <= pref
            lp.le(vec![(over + k, -1.0)], 0.0);
        }
    }
    // |difference| <= d for orders 1..3 of yaw and half-width.
    const COEF: [&[f64]; 3] = [&[-1.0, 1.0], &[1.0, -2.0, 1.0], &[-1.0, 3.0, -3.0, 1.0]];
    let mut diffs = [[0usize; 3]; 2];
    for (which, (base, w)) in [(y, cfg.smooth_weights), (h, cfg.zoom_smooth_weights)]
        .into_iter()
        .enumerate()
    {
        for order in 0..3 {
            let m = n.saturating_sub(order + 1);
            let d = lp.var(m, w[order]);
            diffs[which][order] = d;
            for k in 0..m {
                let terms: Vec<(usize, f64)> = COEF[order]
                    .iter()
                    .enumerate()
                    .map(|(j, &c)| (base + k + j, c))
                    .collect();
                let neg: Vec<(usize, f64)> = terms.iter().map(|&(c, x)| (c, -x)).collect();
                lp.le([terms, vec![(d + k, -1.0)]].concat(), 0.0);
                lp.le([neg, vec![(d + k, -1.0)]].concat(), 0.0);
            }
        }
    }
    let vmax = cfg.max_pan_speed_deg_s * dt;
    for k in 0..n.saturating_sub(1) {
        lp.le(vec![(y + k + 1, 1.0), (y + k, -1.0)], vmax);
        lp.le(vec![(y + k + 1, -1.0), (y + k, 1.0)], vmax);
    }
    for k in 0..n {
        lp.le(vec![(y + k, -1.0), (h + k, 1.0)], -b.lo); // y - h >= lo
        lp.le(vec![(y + k, 1.0), (h + k, 1.0)], b.hi); // y + h <= hi
        lp.le(vec![(h + k, 1.0)], b.h_max);
        lp.le(vec![(h + k, -1.0)], -b.h_min);
    }
    // Soft "keep [lo, hi] in view": y - h <= lo + s1, y + h >= hi - s2.
    let cover = |lp: &mut Lp, k: usize, lo: Option<f64>, hi: Option<f64>, w: f64| {
        if let Some(lo) = lo {
            let s = lp.var(1, w * dt);
            lp.le(vec![(y + k, 1.0), (h + k, -1.0), (s, -1.0)], lo);
            lp.le(vec![(s, -1.0)], 0.0);
        }
        if let Some(hi) = hi {
            let s = lp.var(1, w * dt);
            lp.le(vec![(y + k, -1.0), (h + k, -1.0), (s, -1.0)], -hi);
            lp.le(vec![(s, -1.0)], 0.0);
        }
    };
    for k in 0..n {
        let gk = k0 + k;
        let visible = g.gap_end[gk] == usize::MAX || g.gap_end[gk] < k1;
        if g.ball_w[gk] > 0.0 && visible {
            let m = cfg.ball_margin_deg;
            cover(
                &mut lp,
                k,
                Some(g.ball[gk] - m),
                Some(g.ball[gk] + m),
                g.ball_w[gk],
            );
        }
        if let Some((lo, hi)) = g.band[gk] {
            let m = cfg.player_margin_deg;
            let w = if g.lead[gk] {
                cfg.player_weight.max(cfg.half_court_lead_weight)
            } else {
                cfg.player_weight
            };
            cover(&mut lp, k, Some(lo - m), Some(hi + m), w);
        }
        if let Some(goal) = goals[gk] {
            if goal
                >= g.ball
                    .get(gk)
                    .copied()
                    .filter(|v| v.is_finite())
                    .unwrap_or(goal)
            {
                cover(&mut lp, k, None, Some(goal), cfg.goal_weight);
            } else {
                cover(&mut lp, k, Some(goal), None, cfg.goal_weight);
            }
        }
        if let Some((end, high)) = halves[gk] {
            // The high end: at or inside the right (high) edge; the low
            // end: at or inside the low edge.
            if high {
                cover(&mut lp, k, None, Some(end), cfg.half_court_weight);
            } else {
                cover(&mut lp, k, Some(end), None, cfg.half_court_weight);
            }
        }
    }
    for &(j, py, ph) in pinned {
        lp.eq.push((vec![(y + j, 1.0)], py));
        lp.eq.push((vec![(h + j, 1.0)], ph));
    }

    let mut q = lp.q.clone();
    let mut x = lp.solve(&q)?;
    // Reweighted L1 on speed: weight / (|speed| + eps) makes the speed
    // cost about `still_weight * dt` per step spent moving at all.
    let eps = cfg.still_speed_deg_s * dt;
    for _ in 0..cfg.still_rounds {
        if cfg.still_weight == 0.0 && cfg.zoom_still_weight == 0.0 {
            break;
        }
        q.clone_from(&lp.q);
        for (which, base, w) in [(0, y, cfg.still_weight), (1, h, cfg.zoom_still_weight)] {
            let d = diffs[which][0];
            for k in 0..n.saturating_sub(1) {
                let speed = (x[base + k + 1] - x[base + k]).abs();
                q[d + k] += w * dt / (speed + eps);
            }
        }
        x = lp.solve(&q)?;
    }
    Ok((x[y..y + n].to_vec(), x[h..h + n].to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> PlanScene {
        PlanScene {
            view_yaw_min_deg: -60.0,
            view_yaw_max_deg: 80.0,
            fov_cap_deg: 40.0,
            aspect: 16.0 / 9.0,
            goals_deg: vec![],
        }
    }

    fn cfg() -> PlannerConfig {
        PlannerConfig {
            window_secs: 30.0,
            commit_secs: 15.0,
            ..Default::default()
        }
    }

    /// Ball at `ball(t)` every 0.1 s for `secs`, with a player band ±10°.
    fn samples(secs: f64, ball: impl Fn(f64) -> f64) -> Vec<PlanSample> {
        (0..(secs * 10.0) as usize)
            .map(|i| {
                let t = i as f64 * 0.1;
                let b = ball(t);
                PlanSample {
                    secs: 100.0 + t,
                    ball_yaw_deg: Some(b),
                    players_yaw_deg: Some((0..10).map(|p| b - 10.0 + 2.0 * p as f64).collect()),
                }
            })
            .collect()
    }

    fn ball_in_view(plan: &CameraPlan, s: &[PlanSample]) -> f64 {
        let inside = s
            .iter()
            .filter(|s| {
                let (yaw, fov) = plan.at(s.secs).unwrap();
                let half = half_width_from_fov(fov, plan.aspect);
                (s.ball_yaw_deg.unwrap() - yaw).abs() <= half + 1e-6
            })
            .count();
        inside as f64 / s.len() as f64
    }

    #[test]
    fn holds_still_while_play_wanders_inside_the_view() {
        // Play sways ±8° around 10°: a fixed view covers it all.
        let s = samples(40.0, |t| 10.0 + 8.0 * (t * 0.4).sin());
        let plan = plan_camera(&s, &scene(), &cfg()).unwrap();
        let st = plan.stats();
        assert!(ball_in_view(&plan, &s) > 0.99);
        assert!(st.pan_travel_deg < 3.0, "camera should hold, panned {st:?}");
    }

    #[test]
    fn moves_once_and_briefly_when_play_switches_sides() {
        // Play at -30° for 20 s, then at +40° for 20 s.
        let s = samples(40.0, |t| if t < 20.0 { -30.0 } else { 40.0 });
        let plan = plan_camera(&s, &scene(), &cfg()).unwrap();
        let st = plan.stats();
        assert!(ball_in_view(&plan, &s) > 0.97, "{st:?}");
        assert_eq!(st.moves, 1, "{st:?}");
        assert!(st.moving_fraction < 0.2, "{st:?}");
        // It plans ahead: the new play is in view as it starts.
        let (yaw, fov) = plan.at(100.0 + 20.1).unwrap();
        let half = half_width_from_fov(fov, plan.aspect);
        assert!(
            yaw + half >= 40.0,
            "play at 40 not in view at the switch: {yaw} +- {half}"
        );
    }

    #[test]
    fn waits_at_the_edge_for_a_ball_beyond_the_panorama() {
        let s = samples(20.0, |_| 95.0);
        let plan = plan_camera(&s, &scene(), &cfg()).unwrap();
        let (yaw, fov) = plan.at(110.0).unwrap();
        let half = half_width_from_fov(fov, plan.aspect);
        assert!(
            (yaw + half - 80.0).abs() < 0.5,
            "view edge {} not at 80",
            yaw + half
        );
    }

    #[test]
    fn plans_sections_separately_across_a_gap() {
        let mut s = samples(10.0, |_| -30.0);
        s.extend(samples(10.0, |_| 40.0).into_iter().map(|mut p| {
            p.secs += 60.0;
            p
        }));
        let plan = plan_camera(&s, &scene(), &cfg()).unwrap();
        assert_eq!(plan.sections.len(), 2);
        // The second section starts already framed on its play (a cut).
        let (yaw, _) = plan.at(160.0).unwrap();
        assert!((yaw - 40.0).abs() < 25.0, "second section starts at {yaw}");
        assert!(ball_in_view(&plan, &s) > 0.97);
    }

    #[test]
    fn windowed_plan_is_continuous() {
        let s = samples(70.0, |t| 30.0 * (t * 0.05).sin());
        let plan = plan_camera(&s, &scene(), &cfg()).unwrap();
        let sec = &plan.sections[0];
        let max_step = sec
            .yaw_deg
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f64::max);
        assert!(
            max_step <= 20.0 * 0.1 + 1e-6,
            "jump of {max_step} between steps"
        );
    }

    #[test]
    fn rejects_bad_settings() {
        let bad = PlannerConfig {
            fov_tight_deg: 50.0,
            fov_wide_deg: 30.0,
            ..Default::default()
        };
        assert!(matches!(
            plan_camera(&samples(1.0, |_| 0.0), &scene(), &bad),
            Err(PlanError::Config(_))
        ));
        assert_eq!(
            plan_camera(&[], &scene(), &PlannerConfig::default()),
            Err(PlanError::NoSamples)
        );
    }

    #[test]
    fn rolling_plan_follows_play_smoothly_with_a_short_lookahead() {
        // Play switches sides at 20 s; the rolling planner sees 10 s ahead
        // and re-plans every second.
        let all = samples(40.0, |t| if t < 20.0 { -30.0 } else { 40.0 });
        let mut r = RollingPlanner::new(scene(), cfg()).unwrap();
        let (mut yaws, mut inside) = (Vec::new(), 0);
        for (i, s) in all.iter().enumerate() {
            if r.due(s.secs) {
                let seen: Vec<PlanSample> = all
                    .iter()
                    .filter(|o| o.secs >= s.secs - 3.0 && o.secs <= s.secs + 10.0)
                    .cloned()
                    .collect();
                r.replan(s.secs, &seen).unwrap();
            }
            let (yaw, fov) = r.at(s.secs).unwrap();
            let half = half_width_from_fov(fov, 16.0 / 9.0);
            inside += ((s.ball_yaw_deg.unwrap() - yaw).abs() <= half + 1e-6) as usize;
            yaws.push(yaw);
            let _ = i;
        }
        assert!(inside as f64 / all.len() as f64 > 0.97);
        // Continuous across re-plans (no jumps beyond the speed limit).
        let max_step = yaws
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f64::max);
        assert!(max_step <= 20.0 * 0.1 + 0.05, "jump of {max_step}");
        // One move: holds before and after.
        let moving = yaws
            .windows(2)
            .filter(|w| (w[1] - w[0]).abs() > 0.05)
            .count();
        assert!(moving < 80, "moving on {moving} of {} steps", yaws.len());
    }

    #[test]
    fn rolling_plan_ignores_a_still_ball_to_the_end() {
        // As the full plan, but re-planned every second with 5 s of history
        // and 10 s ahead: the spare ball must stay ignored until it goes.
        let mut all = samples(30.0, |_| 10.0);
        for p in all.iter_mut().filter(|p| p.secs >= 105.0 && p.secs < 120.0) {
            p.ball_yaw_deg = Some(-50.0);
        }
        let mut r = RollingPlanner::new(scene(), cfg()).unwrap();
        for s in &all {
            if r.due(s.secs) {
                let seen: Vec<PlanSample> = all
                    .iter()
                    .filter(|o| o.secs >= s.secs - 5.0 && o.secs <= s.secs + 10.0)
                    .cloned()
                    .collect();
                r.replan(s.secs, &seen).unwrap();
            }
            let (yaw, fov) = r.at(s.secs).unwrap();
            let half = half_width_from_fov(fov, 16.0 / 9.0);
            assert!(
                yaw - half > -45.0,
                "camera went to the spare ball at {}: {yaw} +- {half}",
                s.secs
            );
        }
    }

    #[test]
    fn ignores_a_still_ball_with_no_player_near() {
        // Play (ball and players) stays around 10 deg; a spare ball lies at
        // -50 deg for 15 s with nobody near it.
        let mut s = samples(20.0, |_| 10.0);
        for p in s.iter_mut().filter(|p| p.secs >= 103.0 && p.secs < 118.0) {
            p.ball_yaw_deg = Some(-50.0);
        }
        let plan = plan_camera(&s, &scene(), &cfg()).unwrap();
        for t in [105.0, 110.0, 115.0] {
            let (yaw, fov) = plan.at(t).unwrap();
            let half = half_width_from_fov(fov, plan.aspect);
            assert!(
                yaw - half > -45.0,
                "camera went to the spare ball at {t}: {yaw} +- {half}"
            );
        }
    }

    #[test]
    fn keeps_a_still_ball_with_a_player_next_to_it() {
        // A ball waiting for a restart at -30 deg, a player beside it.
        let s: Vec<PlanSample> = samples(15.0, |_| -30.0)
            .into_iter()
            .map(|mut p| {
                p.players_yaw_deg = Some(vec![-31.0, 5.0, 8.0, 10.0, 12.0]);
                p
            })
            .collect();
        let plan = plan_camera(&s, &scene(), &cfg()).unwrap();
        let (yaw, fov) = plan.at(110.0).unwrap();
        let half = half_width_from_fov(fov, plan.aspect);
        assert!(
            yaw - half <= -30.0,
            "restart ball left out: {yaw} +- {half}"
        );
    }

    #[test]
    fn stays_at_the_preferred_view_unless_it_must_widen() {
        // Play wanders over 30 deg around 10 deg: a preferred view of
        // 24 deg vertical (about 41 deg wide) can't hold it without moving.
        let s = samples(60.0, |t| 10.0 + 15.0 * (t * 0.3).sin());
        let wide = PlannerConfig {
            preferred_fov_deg: Some(34.0),
            ..cfg()
        };
        let tight = PlannerConfig {
            preferred_fov_deg: Some(24.0),
            ..cfg()
        };
        let pw = plan_camera(&s, &scene(), &wide).unwrap().stats();
        let pt = plan_camera(&s, &scene(), &tight).unwrap().stats();
        assert!(pt.mean_width_deg < pw.mean_width_deg, "{pt:?} vs {pw:?}");
        // Never far wider than preferred while it can hold the play.
        let at_pref = half_width_from_fov(34.0, 16.0 / 9.0) * 2.0;
        assert!(pw.mean_width_deg <= at_pref + 1.0, "{pw:?} vs {at_pref}");
    }

    /// Field ends at -70 and 70 deg; half-court views on.
    fn half_court() -> (PlanScene, PlannerConfig) {
        let scene = PlanScene {
            view_yaw_min_deg: -80.0,
            view_yaw_max_deg: 80.0,
            goals_deg: vec![-70.0, 70.0],
            ..scene()
        };
        let cfg = PlannerConfig {
            half_court_weight: 20.0,
            goal_weight: 0.0,
            ..cfg()
        };
        (scene, cfg)
    }

    #[test]
    fn half_court_view_shows_the_end_where_play_is() {
        // Play wanders around 30 deg (the high half): the camera rests
        // with the high end (70 deg) at the right edge of the frame.
        let (scene, cfg) = half_court();
        let s = samples(20.0, |t| 30.0 + 5.0 * (t * 0.7).sin());
        let plan = plan_camera(&s, &scene, &cfg).unwrap();
        for t in [5.0, 10.0, 15.0] {
            let (yaw, fov) = plan.at(100.0 + t).unwrap();
            let half = half_width_from_fov(fov, scene.aspect);
            assert!(
                (yaw + half - 70.0).abs() < 1.5,
                "t {t}: right edge {} not at the end",
                yaw + half
            );
        }
        // Without the rule the camera only keeps the ball in view.
        let plain = PlannerConfig {
            half_court_weight: 0.0,
            ..cfg
        };
        let plan = plan_camera(&s, &scene, &plain).unwrap();
        let (yaw, fov) = plan.at(110.0).unwrap();
        assert!(yaw + half_width_from_fov(fov, scene.aspect) < 65.0);
    }

    #[test]
    fn half_court_view_holds_while_the_ball_is_lost() {
        // The ball is seen on the high half, then lost for 8 s while the
        // players stay there: the view stays on the high half.
        let (scene, cfg) = half_court();
        let mut s = samples(20.0, |_| 35.0);
        for smp in s.iter_mut().filter(|x| x.secs > 106.0 && x.secs < 114.0) {
            smp.ball_yaw_deg = None;
        }
        let plan = plan_camera(&s, &scene, &cfg).unwrap();
        for t in [8.0, 10.0, 13.0] {
            let (yaw, fov) = plan.at(100.0 + t).unwrap();
            let half = half_width_from_fov(fov, scene.aspect);
            assert!((yaw + half - 70.0).abs() < 1.5, "t {t}: yaw {yaw}");
        }
    }

    #[test]
    fn half_court_view_switches_sides_with_play() {
        // Play on the low half, a fast break to the high half at 10 s.
        let (scene, cfg) = half_court();
        let s = samples(25.0, |t| {
            if t < 10.0 {
                -35.0
            } else {
                -35.0 + ((t - 10.0) * 25.0).min(70.0)
            }
        });
        let plan = plan_camera(&s, &scene, &cfg).unwrap();
        let edge = |t: f64| {
            let (yaw, fov) = plan.at(100.0 + t).unwrap();
            let h = half_width_from_fov(fov, scene.aspect);
            (yaw - h, yaw + h)
        };
        assert!(
            (edge(7.0).0 + 70.0).abs() < 1.5,
            "low half: {:?}",
            edge(7.0)
        );
        assert!(
            (edge(22.0).1 - 70.0).abs() < 1.5,
            "high half: {:?}",
            edge(22.0)
        );
        assert!(ball_in_view(&plan, &s) > 0.95);
    }

    /// A bring-up: the ball sits at -50 deg (low half) with everyone
    /// until 3 s, the players run up to around 40 deg by 5 s, then the
    /// ball is walked up at 6 deg/s (slower than a fast attack).
    fn bring_up(players_follow: bool) -> Vec<PlanSample> {
        (0..300)
            .map(|i| {
                let t = i as f64 * 0.1;
                let ball = if t < 5.0 {
                    -50.0
                } else {
                    (-50.0 + (t - 5.0) * 6.0).min(40.0)
                };
                let team = if players_follow {
                    ball
                } else if t < 3.0 {
                    -50.0
                } else {
                    -50.0 + ((t - 3.0) * 45.0).min(90.0)
                };
                PlanSample {
                    secs: 100.0 + t,
                    ball_yaw_deg: Some(ball),
                    players_yaw_deg: Some((0..10).map(|p| team - 9.0 + 2.0 * p as f64).collect()),
                }
            })
            .collect()
    }

    fn released(s: &[PlanSample], cfg: &PlannerConfig) -> Vec<f64> {
        let (scene, _) = half_court();
        let refs: Vec<&PlanSample> = s.iter().collect();
        let n = s.len();
        let g = build_grid(&refs, 100.0 - cfg.step_secs, n, &scene, cfg);
        (0..n)
            .filter(|&k| g.lead[k])
            .map(|k| k as f64 * cfg.step_secs)
            .collect()
    }

    #[test]
    fn half_court_lets_go_before_play_crosses_to_waiting_players() {
        let (_, cfg) = half_court();
        // The ball passes 8 deg past midcourt at about 14.7 s.
        let lead = released(&bring_up(false), &cfg);
        let (first, last) = (lead[0], lead[lead.len() - 1]);
        assert!((first - 8.7).abs() < 0.3, "released from {first}");
        assert!((last - 14.6).abs() < 0.3, "released until {last}");
        // Everyone brings it up together: the half holds until the group
        // is over midcourt, a moment before the ball's switch.
        let together = released(&bring_up(true), &cfg);
        assert!(
            together.len() as f64 * cfg.step_secs <= 1.5,
            "released {together:?}"
        );
        // Off: never released.
        let off = PlannerConfig {
            half_court_release_secs: 0.0,
            ..cfg
        };
        assert!(released(&bring_up(false), &off).is_empty());
    }

    #[test]
    fn half_court_holds_a_short_visit_with_the_ball_lost() {
        // Everyone runs from the low half into the high one (there from
        // about 10 s), is furthest in at 13 s and back over midcourt by
        // 16 s; the ball is lost right after it comes in.
        let s: Vec<PlanSample> = (0..300)
            .map(|i| {
                let t = i as f64 * 0.1;
                let team = if t < 13.0 {
                    (-40.0 + (t - 5.0).max(0.0) * 10.0).min(40.0)
                } else {
                    (40.0 - (t - 13.0) * 14.0).max(-40.0)
                };
                PlanSample {
                    secs: 100.0 + t,
                    ball_yaw_deg: (!(10.5..16.5).contains(&t)).then_some(team),
                    players_yaw_deg: Some((0..10).map(|p| team - 9.0 + 2.0 * p as f64).collect()),
                }
            })
            .collect();
        let (_, cfg) = half_court();
        let lead = released(&s, &cfg);
        let before = lead.iter().filter(|t| (10.6..12.7).contains(*t)).count();
        assert_eq!(before, 0, "let go while still arriving: {lead:?}");
        assert!(
            lead.iter().any(|t| (13.2..15.0).contains(t)),
            "never let go on the way back: {lead:?}"
        );
    }

    #[test]
    fn half_court_release_leads_the_ball_carrier() {
        let (scene, cfg) = half_court();
        let s = bring_up(false);
        let hold = PlannerConfig {
            half_court_release_secs: 0.0,
            ..cfg.clone()
        };
        let right_edge = |c: &PlannerConfig, t: f64| {
            let plan = plan_camera(&s, &scene, c).unwrap();
            let (yaw, fov) = plan.at(100.0 + t).unwrap();
            yaw + half_width_from_fov(fov, scene.aspect)
        };
        // Mid bring-up (ball near -10 deg): holding the low half keeps
        // the frame's right edge short of the waiting players; let go,
        // the frame leans toward them.
        let (held, led) = (right_edge(&hold, 12.0), right_edge(&cfg, 12.0));
        assert!(led > held + 5.0, "held {held:.1}, led {led:.1}");
        let plan = plan_camera(&s, &scene, &cfg).unwrap();
        assert!(ball_in_view(&plan, &s) > 0.95);
    }

    #[test]
    fn fov_conversion_round_trips() {
        let a = 16.0 / 9.0;
        for fov in [20.0, 39.5, 58.0] {
            let h = half_width_from_fov(fov, a);
            assert!((fov_from_half_width(h, a) - fov).abs() < 1e-9);
        }
        assert!((half_width_from_fov(39.5, a) - 32.6).abs() < 0.2);
    }
}
