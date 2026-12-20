//! Review of the planned camera: what the saved detections were, which
//! ball candidate the hindsight path chose and why the others were left
//! out, and the camera path planned from them - for a consumer to draw
//! over a preview when a camera move needs explaining.
//!
//! The review is built the way the full planned camera (two passes, see
//! [`planner`](crate::planner)) plans an export: the same saved
//! detections, ball path ([`hindsight`](crate::hindsight)), planner
//! inputs and renderer limits. Detections keep their camera-image boxes
//! and their panorama angles as seen in the raw frames (tripod sway not
//! removed, so they line up with a preview of those frames); the path
//! and plan use the sway-corrected angles as an export does.

use reco_core::calibration::MatchCalibration;
use reco_core::detect::detector::{CameraId, Detection};
use reco_core::detect::director::ViewportPosition;
use reco_core::lens::rig_correction::RigLevel;
use reco_core::projection::CoverageBoundary;

use crate::class_roles::PLAYER_CLASS;
use crate::detections_cache::{CacheFile, DetectionSettings};
use crate::hindsight::{Assessment, BallPathConfig, assess, choose_ball_path};
use crate::planner::{CameraPlan, PlanSample, PlanScene, plan_camera};
use crate::{AutocamConfig, hindsight_replay_steps, panorama_map, plan_inputs};

/// One saved detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReviewDetection {
    /// The camera it was seen in.
    pub camera: CameraId,
    /// Box centre and size in the camera image, normalized `[0, 1]`.
    pub center_x: f32,
    /// See `center_x`.
    pub center_y: f32,
    /// See `center_x`.
    pub width: f32,
    /// See `center_x`.
    pub height: f32,
    /// Detector confidence.
    pub confidence: f32,
    /// Panorama yaw of the box centre in the raw frame, radians.
    pub yaw: f32,
    /// Panorama pitch of the box centre in the raw frame, radians.
    pub pitch: f32,
}

/// What became of a ball candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BallFate {
    /// On the chosen ball path: the camera follows it.
    Chosen,
    /// Outside the field mask and still too long (a spare ball).
    OutsideStill {
        /// How long it stayed in one place, seconds.
        still_secs: f64,
    },
    /// Outside the field mask with no play near it.
    OutsideUnlinked,
    /// Near a hoop, away from the field, and not connected to play.
    HoopUnlinked,
    /// Marked "not the ball" by the user (it or its track).
    MarkedNotBall {
        /// The index of the mark (in [`AutocamConfig::not_ball`]).
        mark: usize,
    },
    /// Considered, but the path went elsewhere (or nowhere) at this
    /// moment.
    NotChosen {
        /// What it would have added to a path (confidence above the
        /// offset, less the stillness penalty).
        score: f32,
        /// How long it stayed in one place, seconds.
        still_secs: f64,
        /// The stillness penalty taken off its score.
        still_penalty: f32,
        /// A player was near it.
        player_near: bool,
    },
}

impl BallFate {
    /// How long the candidate stayed in one place, seconds (0 when not
    /// measured).
    pub fn still_secs(&self) -> f64 {
        match *self {
            Self::OutsideStill { still_secs } | Self::NotChosen { still_secs, .. } => still_secs,
            Self::Chosen
            | Self::OutsideUnlinked
            | Self::HoopUnlinked
            | Self::MarkedNotBall { .. } => 0.0,
        }
    }

    /// A short explanation for a person.
    pub fn reason(&self) -> String {
        match *self {
            Self::Chosen => "the ball the camera follows".into(),
            Self::OutsideStill { still_secs } => format!(
                "ignored: outside the field mask and still for {still_secs:.0} s (a spare ball)"
            ),
            Self::OutsideUnlinked => "ignored: outside the field mask with no play near it".into(),
            Self::HoopUnlinked => "ignored: near the hoop but not connected to play".into(),
            Self::MarkedNotBall { .. } => "ignored: marked not the ball".into(),
            Self::NotChosen {
                score,
                still_secs,
                still_penalty,
                player_near,
            } => {
                let mut s = String::from("not chosen: ");
                if still_penalty > 0.0 {
                    s += &format!(
                        "still for {still_secs:.0} s{} (score {score:.2}, {still_penalty:.2} off \
                         for stillness)",
                        if player_near {
                            " with a player near"
                        } else {
                            ", no player near"
                        }
                    );
                } else if score <= 0.0 {
                    s += &format!("too weak to count (score {score:.2})");
                } else {
                    s += &format!("the path follows another ball (score {score:.2})");
                }
                s
            }
        }
    }
}

/// A ball candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReviewBall {
    /// The detection.
    pub detection: ReviewDetection,
    /// Detected outside the field mask.
    pub outside: bool,
    /// What became of it.
    pub fate: BallFate,
}

/// One saved detection step.
#[derive(Debug, Clone, PartialEq)]
pub struct ReviewStep {
    /// Source time, seconds.
    pub secs: f64,
    /// Source frame.
    pub frame: u64,
    /// Ball candidates.
    pub balls: Vec<ReviewBall>,
    /// Players.
    pub players: Vec<ReviewDetection>,
}

/// The review of a run of saved detections. See the [module docs](self).
pub struct Review {
    /// Saved detection steps in time order.
    pub steps: Vec<ReviewStep>,
    /// What the planner was given per step (ball chosen, players).
    pub samples: Vec<PlanSample>,
    /// The planned camera path, if the planner succeeded.
    pub plan: Option<CameraPlan>,
    /// Why there is no plan.
    pub plan_error: Option<String>,
    /// The panorama the plan had to fit.
    pub scene: PlanScene,
    /// The held tilt against the horizon, radians.
    pub level_pitch_rad: f32,
    /// The field ends used for "goal ahead", degrees.
    pub goals_deg: Vec<f64>,
    /// Why the saved detections no longer fit the settings (other
    /// models, thresholds or masks), if they don't.
    pub stale: Option<String>,
    /// Why balls around the hoops are not followed although
    /// [`AutocamConfig::hoop_areas`] is on, if they aren't.
    pub hoop_note: Option<&'static str>,
    level: RigLevel,
}

impl Review {
    /// The saved step nearest `secs`, if one is within `within` seconds.
    pub fn step_near(&self, secs: f64, within: f64) -> Option<&ReviewStep> {
        let i = self.steps.partition_point(|s| s.secs < secs);
        [i.checked_sub(1), Some(i)]
            .into_iter()
            .flatten()
            .filter_map(|j| self.steps.get(j))
            .filter(|s| (s.secs - secs).abs() <= within)
            .min_by(|a, b| (a.secs - secs).abs().total_cmp(&(b.secs - secs).abs()))
    }

    /// The planned camera at source time `secs`: world yaw and pitch
    /// (radians) and vertical FOV, as the export renders it.
    pub fn camera_at(&self, secs: f64) -> Option<ViewportPosition> {
        let (yaw, fov) = self.plan.as_ref()?.at(secs)?;
        Some(crate::panners::planned::pose(
            &self.level,
            self.level_pitch_rad,
            yaw,
            fov,
        ))
    }

    /// The first and last saved step times, seconds.
    pub fn span(&self) -> Option<(f64, f64)> {
        Some((self.steps.first()?.secs, self.steps.last()?.secs))
    }

    /// The stretches when the planned camera left most players out of
    /// its frame (see [`off_play_moments`]); none without a plan.
    pub fn off_play(&self, cfg: &OffPlayConfig) -> Vec<OffPlay> {
        let Some(plan) = &self.plan else {
            return Vec::new();
        };
        let aspect = self.scene.aspect;
        off_play_moments(
            &self.samples,
            |secs| {
                let (yaw, fov) = plan.at(secs)?;
                let half = crate::planner::half_width_from_fov(fov, aspect);
                Some((yaw - half, yaw + half))
            },
            cfg,
        )
    }
}

/// When the camera counts as away from the play, for
/// [`off_play_moments`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OffPlayConfig {
    /// Moments with fewer players detected are not judged (a break, a
    /// sparse detection).
    pub min_players: usize,
    /// A moment is away from the play when the share of players inside
    /// the frame is below this (0..1).
    pub max_share_in_view: f64,
    /// Away moments this close (seconds) join into one stretch.
    pub join_secs: f64,
    /// Stretches shorter than this (seconds) are left out: a quick pan
    /// across is not a mistake.
    pub min_secs: f64,
}

impl Default for OffPlayConfig {
    fn default() -> Self {
        Self {
            min_players: 6,
            max_share_in_view: 0.5,
            join_secs: 2.0,
            min_secs: 1.0,
        }
    }
}

/// A stretch when the planned camera left most players out of its frame:
/// worth checking, it is where a wrong ball (a bald head, a spare ball on
/// the sideline) pulls the camera away.
#[derive(Debug, Clone, PartialEq)]
pub struct OffPlay {
    /// First away moment, source seconds.
    pub start_secs: f64,
    /// Last away moment, source seconds.
    pub end_secs: f64,
    /// The moment with the fewest players in view.
    pub worst_secs: f64,
    /// Players in view then.
    pub in_view: usize,
    /// Players detected then.
    pub players: usize,
    /// The furthest the followed ball got from the middle of the players
    /// during the stretch, degrees; `None` when no ball was followed.
    pub ball_from_players_deg: Option<f64>,
}

impl OffPlay {
    /// How long it lasted, seconds.
    pub fn secs(&self) -> f64 {
        self.end_secs - self.start_secs
    }
}

/// The stretches of `samples` when the frame (`frame_at(secs)`: its
/// leftmost and rightmost yaw, degrees, in the samples' yaw) held fewer
/// than [`OffPlayConfig::max_share_in_view`] of the players detected, in
/// time order.
pub fn off_play_moments(
    samples: &[PlanSample],
    frame_at: impl Fn(f64) -> Option<(f64, f64)>,
    cfg: &OffPlayConfig,
) -> Vec<OffPlay> {
    let mut out = Vec::new();
    let mut run: Option<(OffPlay, f64)> = None;
    let close = |run: Option<(OffPlay, f64)>, out: &mut Vec<OffPlay>| {
        if let Some((m, _)) = run
            && m.secs() >= cfg.min_secs
        {
            out.push(m);
        }
    };
    for s in samples {
        let Some(players) = s.players_yaw_deg.as_ref() else {
            continue;
        };
        if players.len() < cfg.min_players.max(1) {
            continue;
        }
        let Some((lo, hi)) = frame_at(s.secs) else {
            continue;
        };
        let in_view = players.iter().filter(|&&y| y >= lo && y <= hi).count();
        let share = in_view as f64 / players.len() as f64;
        if share >= cfg.max_share_in_view {
            continue;
        }
        let ball_from_players_deg = s.ball_yaw_deg.map(|b| (b - median(players)).abs());
        let here = OffPlay {
            start_secs: s.secs,
            end_secs: s.secs,
            worst_secs: s.secs,
            in_view,
            players: players.len(),
            ball_from_players_deg,
        };
        match run.as_mut() {
            Some((m, worst)) if s.secs - m.end_secs <= cfg.join_secs => {
                m.end_secs = s.secs;
                m.ball_from_players_deg = match (m.ball_from_players_deg, ball_from_players_deg) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                };
                if share < *worst {
                    *worst = share;
                    m.worst_secs = s.secs;
                    m.in_view = in_view;
                    m.players = players.len();
                }
            }
            _ => close(run.replace((here, share)), &mut out),
        }
    }
    close(run, &mut out);
    out
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) * 0.5
    }
}

/// Build the review for `config`'s saved detections (its
/// [`detections`](AutocamConfig::detections) file) and planned camera.
///
/// `coverage` and `aspect` are the export renderer's, as the planned
/// camera sees them: `aspect` is the true view aspect (the output's width
/// / height narrowed by a picture height below 1, see
/// [`view_aspect`](reco_core::render::pipeline::StitchPipeline::view_aspect));
/// `fps` is the source's frame rate.
/// Fails when the config has no planned camera or saved detections, or
/// they can't be read; detections made with other settings are reviewed
/// with [`Review::stale`] set.
pub fn review(
    calibration: &MatchCalibration,
    config: &AutocamConfig,
    coverage: Option<&CoverageBoundary>,
    aspect: f32,
    fps: f32,
) -> Result<Review, String> {
    let planner = config
        .planned_camera
        .as_ref()
        .ok_or("the planned camera is off, so there is no plan to review")?;
    planner.validate()?;
    let cache = config
        .detections
        .as_ref()
        .ok_or("no saved detections for this footage")?;
    let mut file = CacheFile::read(&cache.path)
        .map_err(|e| format!("can't read saved detections {}: {e}", cache.path.display()))?;
    // Detections made with other settings are still worth reviewing (the
    // export that used them did what they say), but the next export would
    // not use them. Ones saved at a lower confidence are reviewed as the
    // export would replay them.
    let aspect_of_camera = crate::camera_aspect(calibration);
    let hoops = crate::hoop_areas(config, aspect_of_camera);
    let mut hoop_note =
        (config.hoop_areas && hoops.is_none()).then_some("no hoops are marked on the field mask");
    let stale = match DetectionSettings::for_config(config, &cache.videos, fps) {
        Ok(want) => {
            let why = file.header.settings.replay_mismatch(&want);
            if why.is_none() {
                if file.header.settings.lacks_hoops(&want) {
                    hoop_note = Some(
                        "these detections were saved without the high balls around the hoops; \
                         run the AI again to include them",
                    );
                }
                crate::fit_replay(&mut file, &want, config, aspect_of_camera);
            }
            why
        }
        Err(e) => Some(format!("can't check the models: {e}")),
    };

    let raw = panorama_map(calibration);
    let steps = hindsight_replay_steps(
        calibration,
        &file,
        config.sway_corrections.as_deref(),
        &config.not_ball,
        hoops.as_ref(),
    );
    let cfg = BallPathConfig::default();
    let path = choose_ball_path(&steps.steps, &cfg);

    let mut out = Vec::with_capacity(steps.steps.len());
    for ((i, st), ((frame, from), (_, cams))) in steps
        .steps
        .iter()
        .enumerate()
        .zip(steps.origin.iter().zip(file.frames()))
    {
        let det = |ci: usize, d: &Detection| {
            let camera = if ci == 0 {
                CameraId::Left
            } else {
                CameraId::Right
            };
            raw(camera, d.center_x, d.center_y).map(|(yaw, pitch)| ReviewDetection {
                camera,
                center_x: d.center_x,
                center_y: d.center_y,
                width: d.width,
                height: d.height,
                confidence: d.confidence,
                yaw,
                pitch,
            })
        };
        let balls = st
            .cands
            .iter()
            .zip(from)
            .enumerate()
            .filter_map(|(k, (c, &(ci, di)))| {
                let d = cams[ci]?.get(di)?;
                let fate = if path[i] == Some(k) {
                    BallFate::Chosen
                } else {
                    match assess(&steps.steps, i, c, &cfg) {
                        Assessment::OutsideStill { still_secs } => {
                            BallFate::OutsideStill { still_secs }
                        }
                        Assessment::OutsideUnlinked => BallFate::OutsideUnlinked,
                        Assessment::HoopUnlinked => BallFate::HoopUnlinked,
                        Assessment::Rejected { mark } => BallFate::MarkedNotBall { mark },
                        Assessment::Scored {
                            score,
                            still_secs,
                            still_penalty,
                            player_near,
                        } => BallFate::NotChosen {
                            score,
                            still_secs,
                            still_penalty,
                            player_near,
                        },
                    }
                };
                Some(ReviewBall {
                    detection: det(ci, d)?,
                    outside: c.outside,
                    fate,
                })
            })
            .collect();
        let players = cams
            .iter()
            .enumerate()
            .flat_map(|(ci, dets)| {
                dets.iter()
                    .flat_map(move |d| d.iter().map(move |d| (ci, d)))
            })
            .filter(|(_, d)| d.class_id == PLAYER_CLASS)
            .filter_map(|(ci, d)| det(ci, d))
            .collect();
        out.push(ReviewStep {
            secs: st.t,
            frame: *frame,
            balls,
            players,
        });
    }

    let inputs = plan_inputs(calibration, config, planner, aspect, &steps, &path);
    let level = RigLevel::from_calibration(calibration);
    let scene = crate::panners::planned::plan_scene(
        coverage,
        aspect,
        &level,
        inputs.level_pitch_rad,
        planner,
        &inputs.goals_deg,
    );
    let (plan, plan_error) = match plan_camera(&inputs.samples, &scene, planner) {
        Ok(p) => (Some(p), None),
        Err(e) => (None, Some(e.to_string())),
    };
    Ok(Review {
        steps: out,
        samples: inputs.samples,
        plan,
        plan_error,
        scene,
        level_pitch_rad: inputs.level_pitch_rad,
        goals_deg: inputs.goals_deg,
        stale,
        hoop_note,
        level,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::class_roles::{BALL_CLASS, BALL_OUTSIDE_CLASS};

    #[test]
    fn fate_reasons_read_well() {
        assert_eq!(BallFate::Chosen.reason(), "the ball the camera follows");
        assert!(
            BallFate::OutsideStill { still_secs: 12.4 }
                .reason()
                .contains("still for 12 s")
        );
        let still = BallFate::NotChosen {
            score: -0.4,
            still_secs: 8.0,
            still_penalty: 0.75,
            player_near: false,
        };
        assert!(
            still.reason().contains("no player near"),
            "{}",
            still.reason()
        );
        assert_eq!(still.still_secs(), 8.0);
        let weak = BallFate::NotChosen {
            score: -0.02,
            still_secs: 0.0,
            still_penalty: 0.0,
            player_near: false,
        };
        assert!(weak.reason().contains("too weak"));
    }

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
            rig: None,
        }
    }

    #[test]
    fn needs_a_planned_camera() {
        let config = AutocamConfig::new("m.onnx");
        let err = review(&calibration(), &config, None, 16.0 / 9.0, 30.0)
            .err()
            .unwrap();
        assert!(err.contains("planned camera is off"), "{err}");
    }

    /// A ball moving across the left camera with players around it, and
    /// a spare ball lying outside the field the whole time.
    fn write_cache(path: &std::path::Path) {
        use std::io::Write;
        let header = crate::detections_cache::CacheHeader {
            format: crate::detections_cache::FORMAT.into(),
            version: crate::detections_cache::VERSION,
            settings: DetectionSettings {
                videos: vec!["l.mp4".into(), "r.mp4".into()],
                fps: 30.0,
                tracking_mode: "Field".into(),
                models: Vec::new(),
                ball_confidence: 0.12,
                player_confidence: 0.4,
                detection_interval: 5,
                player_interval: 15,
                static_spot_secs: 20.0,
                field_masks: "[]".into(),
                hoops: String::new(),
                sync: String::new(),
            },
            class_names: vec!["ball".into(), "person".into(), "ball_out".into()],
            written: 0,
        };
        let mut w = std::fs::File::create(path).unwrap();
        writeln!(w, "{}", serde_json::to_string(&header).unwrap()).unwrap();
        for f in (0..600u64).step_by(5) {
            let x = 0.3 + 0.4 * f as f32 / 600.0;
            let d = serde_json::json!([
                [BALL_CLASS, 0.6, x, 0.6, 0.01, 0.02],
                [PLAYER_CLASS, 0.8, x + 0.02, 0.58, 0.02, 0.08],
                [PLAYER_CLASS, 0.8, x - 0.05, 0.57, 0.02, 0.08],
                [BALL_OUTSIDE_CLASS, 0.7, 0.9, 0.8, 0.01, 0.02]
            ]);
            writeln!(w, "{}", serde_json::json!({"f": f, "c": 0, "d": d})).unwrap();
        }
    }

    #[test]
    fn explains_the_ball_choice_and_plans_the_camera() {
        let path = std::env::temp_dir().join(format!("reco_review_{}.jsonl", std::process::id()));
        write_cache(&path);
        let config = AutocamConfig::new("missing.onnx")
            .with_tracking_mode(crate::TrackingMode::Field)
            .with_planned_camera(
                crate::planner::PlannerConfig::default(),
                crate::planner::PlanMode::Full,
            )
            .with_detections(crate::detections_cache::DetectionCache {
                mode: crate::detections_cache::CacheMode::Replay,
                path: path.clone(),
                videos: vec!["l.mp4".into(), "r.mp4".into()],
            });
        let r = review(&calibration(), &config, None, 16.0 / 9.0, 30.0).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(r.steps.len(), 120);
        assert!(r.stale.is_some(), "the model file is missing");
        assert_eq!(r.span(), Some((0.0, 595.0 / 30.0)));
        // The moving ball is followed; the spare ball is left out.
        let late = r.step_near(15.0, 0.1).unwrap();
        assert_eq!(late.players.len(), 2);
        let moving = late.balls.iter().find(|b| !b.outside).unwrap();
        assert_eq!(moving.fate, BallFate::Chosen);
        let spare = late.balls.iter().find(|b| b.outside).unwrap();
        assert!(
            matches!(spare.fate, BallFate::OutsideStill { still_secs } if still_secs > 6.0),
            "{:?}",
            spare.fate
        );
        // The planned camera keeps the chosen ball in view.
        assert!(r.plan.is_some(), "{:?}", r.plan_error);
        for st in &r.steps {
            let cam = r.camera_at(st.secs).unwrap();
            let half = crate::planner::half_width_from_fov(
                f64::from(cam.fov_degrees.unwrap()),
                16.0 / 9.0,
            );
            for b in st.balls.iter().filter(|b| b.fate == BallFate::Chosen) {
                let off = f64::from(b.detection.yaw - cam.yaw).to_degrees().abs();
                assert!(
                    off < half,
                    "{:.1} s: ball {off:.1} deg off, half width {half:.1}",
                    st.secs
                );
            }
        }
    }

    #[test]
    fn a_not_the_ball_mark_moves_the_path_off_the_ball() {
        let path =
            std::env::temp_dir().join(format!("reco_review_mark_{}.jsonl", std::process::id()));
        write_cache(&path);
        let mut config = AutocamConfig::new("missing.onnx")
            .with_tracking_mode(crate::TrackingMode::Field)
            .with_planned_camera(
                crate::planner::PlannerConfig::default(),
                crate::planner::PlanMode::Full,
            )
            .with_detections(crate::detections_cache::DetectionCache {
                mode: crate::detections_cache::CacheMode::Replay,
                path: path.clone(),
                videos: vec!["l.mp4".into(), "r.mp4".into()],
            });
        let before = review(&calibration(), &config, None, 16.0 / 9.0, 30.0).unwrap();
        let st = before.step_near(15.0, 0.1).unwrap();
        let ball = st
            .balls
            .iter()
            .find(|b| b.fate == BallFate::Chosen)
            .unwrap();
        config.not_ball = vec![crate::hindsight::NotBallMark {
            secs: st.secs,
            camera: ball.detection.camera,
            x: ball.detection.center_x,
            y: ball.detection.center_y,
        }];
        let after = review(&calibration(), &config, None, 16.0 / 9.0, 30.0).unwrap();
        let _ = std::fs::remove_file(&path);
        let st = after.step_near(15.0, 0.1).unwrap();
        let marked = st.balls.iter().find(|b| !b.outside).unwrap();
        assert_eq!(marked.fate, BallFate::MarkedNotBall { mark: 0 });
        assert!(st.balls.iter().all(|b| b.fate != BallFate::Chosen));
        assert!(
            after
                .steps
                .iter()
                .flat_map(|s| &s.balls)
                .all(|b| b.fate != BallFate::Chosen),
            "the moving ball's whole track is out"
        );
    }

    fn sample(secs: f64, ball: Option<f64>, players: &[f64]) -> PlanSample {
        PlanSample {
            secs,
            ball_yaw_deg: ball,
            players_yaw_deg: Some(players.to_vec()),
        }
    }

    #[test]
    fn off_play_finds_the_camera_away_from_the_players() {
        // Ten players around 0 deg; the frame is 40 deg wide.
        let team: Vec<f64> = (0..10).map(|i| f64::from(i) * 2.0 - 9.0).collect();
        let samples: Vec<PlanSample> = (0..100)
            .map(|i| f64::from(i) * 0.2)
            .map(|t| {
                let ball = if (8.0..=11.0).contains(&t) { 60.0 } else { 0.0 };
                sample(t, Some(ball), &team)
            })
            .collect();
        // The camera sits on the ball: off to the side from 8 to 11 s.
        let frame = |t: f64| {
            let c = if (8.0..=11.0).contains(&t) { 60.0 } else { 0.0 };
            Some((c - 20.0, c + 20.0))
        };
        let mut samples = samples;
        // The ball is not seen at every moment of the stretch.
        for s in samples.iter_mut().filter(|s| s.secs > 9.0 && s.secs < 9.5) {
            s.ball_yaw_deg = None;
        }
        let m = off_play_moments(&samples, frame, &OffPlayConfig::default());
        assert_eq!(m.len(), 1, "{m:?}");
        assert!((m[0].start_secs - 8.0).abs() < 0.21, "{m:?}");
        assert!((m[0].end_secs - 11.0).abs() < 0.21, "{m:?}");
        assert_eq!((m[0].in_view, m[0].players), (0, 10));
        let off = m[0].ball_from_players_deg.unwrap();
        assert!((off - 60.0).abs() < 1.5, "{off}");
    }

    #[test]
    fn off_play_skips_quick_pans_few_players_and_joins_close_stretches() {
        let team: Vec<f64> = (0..8).map(f64::from).collect();
        let few: Vec<f64> = (0..3).map(f64::from).collect();
        let away = |t: f64| {
            (2.0..=2.4).contains(&t)
                || (10.0..=11.0).contains(&t)
                || (12.5..=13.5).contains(&t)
                || (20.0..=25.0).contains(&t)
        };
        let samples: Vec<PlanSample> = (0..150)
            .map(|i| f64::from(i) * 0.2)
            .map(|t| sample(t, None, if t >= 19.0 { &few } else { &team }))
            .collect();
        let frame = |t: f64| Some(if away(t) { (50.0, 90.0) } else { (-20.0, 20.0) });
        let m = off_play_moments(&samples, frame, &OffPlayConfig::default());
        // The 0.4 s pan is too short; 10-11 and 12.5-13.5 join; with
        // three players 20-25 s is not judged.
        assert_eq!(m.len(), 1, "{m:?}");
        assert!((m[0].start_secs - 10.0).abs() < 0.21, "{m:?}");
        assert!((m[0].end_secs - 13.4).abs() < 0.21, "{m:?}");
        assert_eq!(m[0].ball_from_players_deg, None);
    }

    #[test]
    fn median_of_odd_and_even() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    }
}
