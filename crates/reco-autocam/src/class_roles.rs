//! Class-role detector: maps one or two models onto a fixed
//! `ball` / `person` label space, with a confidence threshold per role.
//!
//! Trackers find their class by name in the detector's
//! [`class_names`](UnifiedDetector::class_names), and each model names
//! its classes its own way (`"ball"` or `"sports ball"`, `"person"` or
//! `"player"`), so this wrapper resolves those names once and re-labels
//! every detection to [`BALL_CLASS`] / [`PLAYER_CLASS`]. Classes with no
//! role (the rest of COCO) are dropped.
//!
//! Two setups:
//!
//! - **One model** ([`ClassRoleDetector::single`]): a model that knows
//!   both classes. Each role still gets its own threshold, applied here
//!   after the model ran at the lower of the two.
//! - **Two models** ([`ClassRoleDetector::dual`]): a ball model and a
//!   player model on the same backend. Each contributes only its own
//!   role. The player model runs on every `player_every`-th call per
//!   camera and its last result is reused in between: the player
//!   cluster is rebuilt from scratch each frame, so a slightly old
//!   player position is harmless, whereas the ball tracker would count
//!   a skipped ball run as a miss. That is why the ball model sets the
//!   detection rhythm and the player model runs on a multiple of it.

use reco_core::detect::detector::{
    CameraId, Detection, DetectorError, DetectorFrame, UnifiedDetector,
};

/// Output class id of the ball in [`ClassRoleDetector`]'s label space.
pub const BALL_CLASS: u16 = 0;
/// Output class id of players in [`ClassRoleDetector`]'s label space.
pub const PLAYER_CLASS: u16 = 1;
/// Class id of a ball outside the field mask but near it (a high ball,
/// a throw-in), assigned by
/// [`RoiFilteredDetector::with_outside_class`](crate::RoiFilteredDetector::with_outside_class).
/// The ball tracker uses it only to continue a track.
pub const BALL_OUTSIDE_CLASS: u16 = 2;
/// Class id of a ball near a marked hoop but farther outside the field
/// mask than [`BALL_OUTSIDE_CLASS`] reaches (a shot, a rebound), assigned
/// by [`FieldMask::with_hoop_class`](crate::FieldMask::with_hoop_class).
/// Only the hindsight ball path uses it; the live tracker ignores it.
pub const BALL_HOOP_CLASS: u16 = 3;

/// Label names that mean "ball", tried in order.
const BALL_NAMES: &[&str] = &["ball", "sports ball", "soccer ball", "football"];
/// Label names that mean "player", tried in order.
const PLAYER_NAMES: &[&str] = &["person", "player", "players"];
/// COCO index of "sports ball", for models without labels.
const COCO_BALL: u16 = 32;
/// COCO index of "person", for models without labels.
const COCO_PERSON: u16 = 0;

/// Which role a model is loaded for; decides how its classes resolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    /// One model for both roles.
    Single,
    /// The dedicated ball model of a pair.
    BallModel,
    /// The dedicated player model of a pair.
    PlayerModel,
}

/// Resolve a label to its index by name (case-insensitive), trying each
/// candidate in order.
pub(crate) fn resolve_class_id(class_names: &[String], candidates: &[&str]) -> Option<u16> {
    candidates.iter().find_map(|candidate| {
        class_names
            .iter()
            .position(|name| name.trim().eq_ignore_ascii_case(candidate))
            .map(|idx| idx as u16)
    })
}

/// The model's class id for the ball, if it has one.
fn ball_class_of(names: &[String], source: Source) -> Option<u16> {
    if names.is_empty() {
        log::warn!("Autocam: model has no class labels; assuming COCO 'sports ball' ({COCO_BALL})");
        return Some(COCO_BALL);
    }
    let found = resolve_class_id(names, BALL_NAMES);
    // A dedicated single-class ball model may name its class anything.
    if found.is_none() && source == Source::BallModel && names.len() == 1 {
        log::warn!(
            "Autocam: ball model's only class is '{}'; using it as the ball",
            names[0]
        );
        return Some(0);
    }
    if found.is_none() {
        log::warn!("Autocam: model labels {names:?} name no ball class; the ball won't be tracked");
    }
    found
}

/// The ball class id of a model that is used for the ball only.
pub(crate) fn dedicated_ball_class(names: &[String]) -> Option<u16> {
    ball_class_of(names, Source::BallModel)
}

/// Whether a model used for both roles has a player class.
pub(crate) fn has_player_class(names: &[String]) -> bool {
    !names.is_empty() && resolve_class_id(names, PLAYER_NAMES).is_some()
}

/// The model's class id for players, if it has one.
fn player_class_of(names: &[String], source: Source) -> Option<u16> {
    if names.is_empty() {
        // A dedicated player model without labels is almost always a
        // COCO export; a single unlabeled model gets no player class,
        // as before, so its ball is never mistaken for a player.
        return (source == Source::PlayerModel).then(|| {
            log::warn!(
                "Autocam: player model has no class labels; assuming COCO 'person' ({COCO_PERSON})"
            );
            COCO_PERSON
        });
    }
    let found = resolve_class_id(names, PLAYER_NAMES);
    if found.is_none() && source == Source::PlayerModel && names.len() == 1 {
        log::warn!(
            "Autocam: player model's only class is '{}'; using it as players",
            names[0]
        );
        return Some(0);
    }
    if found.is_none() && source == Source::PlayerModel {
        log::warn!("Autocam: player model labels {names:?} name no person/player class");
    }
    found
}

/// One model and the roles it serves.
struct Member {
    detector: Box<dyn UnifiedDetector>,
    /// `(model class id, min confidence)` for the ball role.
    ball: Option<(u16, f32)>,
    /// `(model class id, min confidence)` for the player role.
    player: Option<(u16, f32)>,
    /// Run on every Nth call per camera (1 = every call).
    every: u64,
    /// Calls so far, per camera.
    calls: [u64; 2],
    /// Last re-labeled output, per camera, reused between runs.
    cache: [Vec<Detection>; 2],
}

impl Member {
    fn new(
        detector: Box<dyn UnifiedDetector>,
        ball: Option<(u16, f32)>,
        player: Option<(u16, f32)>,
        every: u64,
    ) -> Self {
        Self {
            detector,
            ball,
            player,
            every: every.max(1),
            calls: [0; 2],
            cache: [Vec::new(), Vec::new()],
        }
    }

    /// Keep only this member's roles, above their thresholds, re-labeled.
    fn relabel(&self, detections: Vec<Detection>) -> Vec<Detection> {
        detections
            .into_iter()
            .filter_map(|mut d| {
                let role = [(self.ball, BALL_CLASS), (self.player, PLAYER_CLASS)]
                    .into_iter()
                    .find_map(|(map, out)| {
                        map.filter(|&(id, _)| id == d.class_id).map(|m| (m, out))
                    });
                let ((_, min_conf), out) = role?;
                if d.confidence < min_conf {
                    return None;
                }
                d.class_id = out;
                Some(d)
            })
            .collect()
    }

    fn detect(
        &mut self,
        camera: CameraId,
        frame: &DetectorFrame<'_>,
    ) -> Result<&[Detection], DetectorError> {
        let cam = match camera {
            CameraId::Left => 0,
            CameraId::Right => 1,
        };
        let due = self.calls[cam].is_multiple_of(self.every);
        self.calls[cam] += 1;
        if due {
            let raw = self.detector.detect(camera, frame)?;
            self.cache[cam] = self.relabel(raw);
        }
        Ok(&self.cache[cam])
    }
}

/// Detector wrapper exposing a fixed `["ball", "person"]` label space
/// over one or two models. See the module docs.
pub struct ClassRoleDetector {
    members: Vec<Member>,
    names: Vec<String>,
}

impl ClassRoleDetector {
    /// Wrap one model serving both roles. `player_conf` of `None` (or a
    /// model with no player class) leaves players out.
    ///
    /// The model should run at a threshold no higher than the lower of
    /// the two, since filtering here can only remove detections.
    pub fn single(
        detector: Box<dyn UnifiedDetector>,
        ball_conf: f32,
        player_conf: Option<f32>,
    ) -> Self {
        let names = detector
            .class_names()
            .map(<[String]>::to_vec)
            .unwrap_or_default();
        let ball = ball_class_of(&names, Source::Single).map(|id| (id, ball_conf));
        let player = player_conf
            .and_then(|conf| player_class_of(&names, Source::Single).map(|id| (id, conf)));
        Self::from_members(vec![Member::new(detector, ball, player, 1)])
    }

    /// Wrap a ball model and a player model. The player model runs on
    /// every `player_every`-th call per camera (see the module docs).
    pub fn dual(
        ball_detector: Box<dyn UnifiedDetector>,
        ball_conf: f32,
        player_detector: Box<dyn UnifiedDetector>,
        player_conf: f32,
        player_every: u64,
    ) -> Self {
        let ball_names = ball_detector
            .class_names()
            .map(<[String]>::to_vec)
            .unwrap_or_default();
        let player_names = player_detector
            .class_names()
            .map(<[String]>::to_vec)
            .unwrap_or_default();
        let ball = ball_class_of(&ball_names, Source::BallModel).map(|id| (id, ball_conf));
        let player =
            player_class_of(&player_names, Source::PlayerModel).map(|id| (id, player_conf));
        Self::from_members(vec![
            Member::new(ball_detector, ball, None, 1),
            Member::new(player_detector, None, player, player_every),
        ])
    }

    fn from_members(members: Vec<Member>) -> Self {
        let mut names = vec!["ball".to_string()];
        if members.iter().any(|m| m.player.is_some()) {
            names.push("person".to_string());
        }
        Self { members, names }
    }

    /// True when some model provides players.
    pub fn has_players(&self) -> bool {
        self.names.len() > PLAYER_CLASS as usize
    }
}

impl UnifiedDetector for ClassRoleDetector {
    /// The first (ball) model's backend name: the session picks the
    /// frame kind to hand over by this name, and both models share a
    /// backend.
    fn name(&self) -> &'static str {
        self.members[0].detector.name()
    }

    fn detect(
        &mut self,
        camera: CameraId,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let mut out = Vec::new();
        let mut first_err = None;
        for (i, member) in self.members.iter_mut().enumerate() {
            match member.detect(camera, frame) {
                Ok(dets) => out.extend_from_slice(dets),
                // The ball model's error is the caller's error; a failing
                // player model only costs the player cluster this frame.
                Err(e) if i == 0 => first_err = Some(e),
                Err(e) => log::warn!(
                    "player detector '{}' {camera:?}: {e}",
                    member.detector.name()
                ),
            }
        }
        match first_err {
            Some(e) if out.is_empty() => Err(e),
            Some(e) => {
                log::warn!("ball detector '{}' {camera:?}: {e}", self.name());
                Ok(out)
            }
            None => Ok(out),
        }
    }

    fn class_names(&self) -> Option<&[String]> {
        Some(&self.names)
    }

    fn set_frame_time(&mut self, secs: f64) {
        for member in &mut self.members {
            member.detector.set_frame_time(secs);
        }
    }
}

/// How often the player model actually runs, in frames, for a requested
/// `player_interval` when the ball model runs every `ball_interval`
/// frames: the requested value rounded up to a multiple of the ball
/// interval (see the module docs for why).
pub fn effective_player_interval(ball_interval: u64, player_interval: u64) -> u64 {
    let ball = ball_interval.max(1);
    player_interval.max(1).div_ceil(ball) * ball
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns fixed detections and counts its calls.
    struct Fake {
        names: Vec<String>,
        dets: Vec<(u16, f32)>,
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Fake {
        fn boxed(
            names: &[&str],
            dets: &[(u16, f32)],
        ) -> (
            Box<dyn UnifiedDetector>,
            std::sync::Arc<std::sync::atomic::AtomicUsize>,
        ) {
            let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let fake = Fake {
                names: names.iter().map(|s| s.to_string()).collect(),
                dets: dets.to_vec(),
                calls: calls.clone(),
            };
            (Box::new(fake), calls)
        }
    }

    impl UnifiedDetector for Fake {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn detect(
            &mut self,
            camera: CameraId,
            _frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(self
                .dets
                .iter()
                .map(|&(class_id, confidence)| Detection {
                    camera,
                    class_id,
                    confidence,
                    center_x: 0.5,
                    center_y: 0.5,
                    width: 0.1,
                    height: 0.1,
                })
                .collect())
        }
        fn class_names(&self) -> Option<&[String]> {
            Some(&self.names)
        }
    }

    fn frame() -> DetectorFrame<'static> {
        use reco_core::detect::detector::{ChromaFormat, RawFrame};
        static Y: [u8; 4] = [0; 4];
        static UV: [u8; 2] = [0; 2];
        DetectorFrame::Cpu(RawFrame {
            y: &Y,
            chroma: ChromaFormat::Nv12 { uv: &UV },
            width: 2,
            height: 2,
        })
    }

    fn classes(dets: &[Detection]) -> Vec<(u16, f32)> {
        dets.iter().map(|d| (d.class_id, d.confidence)).collect()
    }

    #[test]
    fn single_model_relabels_and_filters_per_role() {
        // COCO: person=0, sports ball=32, car=2 (dropped).
        let mut names = vec!["x"; 33];
        names[0] = "person";
        names[2] = "car";
        names[32] = "sports ball";
        let (det, _) = Fake::boxed(
            &names,
            &[(32, 0.30), (32, 0.20), (0, 0.50), (0, 0.30), (2, 0.9)],
        );
        let mut d = ClassRoleDetector::single(det, 0.25, Some(0.40));
        assert!(d.has_players());
        assert_eq!(d.class_names().unwrap(), ["ball", "person"]);
        let out = d.detect(CameraId::Left, &frame()).unwrap();
        assert_eq!(
            classes(&out),
            vec![(BALL_CLASS, 0.30), (PLAYER_CLASS, 0.50)]
        );
    }

    #[test]
    fn player_label_is_recognized() {
        let (det, _) = Fake::boxed(&["ball", "player"], &[(1, 0.9)]);
        let mut d = ClassRoleDetector::single(det, 0.25, Some(0.40));
        assert!(d.has_players());
        assert_eq!(
            classes(&d.detect(CameraId::Left, &frame()).unwrap()),
            vec![(PLAYER_CLASS, 0.9)]
        );
    }

    #[test]
    fn ball_only_model_has_no_players() {
        let (det, _) = Fake::boxed(&["ball"], &[(0, 0.9)]);
        let d = ClassRoleDetector::single(det, 0.25, Some(0.40));
        assert!(!d.has_players());
        assert_eq!(d.class_names().unwrap(), ["ball"]);
    }

    #[test]
    fn dual_takes_each_role_from_its_model_and_reuses_players() {
        // The ball model's own "player" class and the COCO model's
        // "sports ball" are both ignored.
        let (ball, ball_calls) = Fake::boxed(&["ball", "player"], &[(0, 0.8), (1, 0.9)]);
        let mut coco = vec!["x"; 33];
        coco[0] = "person";
        coco[32] = "sports ball";
        let (players, player_calls) = Fake::boxed(&coco, &[(0, 0.7), (32, 0.9)]);
        let mut d = ClassRoleDetector::dual(ball, 0.25, players, 0.40, 3);
        assert_eq!(d.class_names().unwrap(), ["ball", "person"]);
        for _ in 0..4 {
            for cam in [CameraId::Left, CameraId::Right] {
                let out = d.detect(cam, &frame()).unwrap();
                assert_eq!(classes(&out), vec![(BALL_CLASS, 0.8), (PLAYER_CLASS, 0.7)]);
                assert!(out.iter().all(|o| o.camera == cam));
            }
        }
        let n = |c: &std::sync::Arc<std::sync::atomic::AtomicUsize>| {
            c.load(std::sync::atomic::Ordering::Relaxed)
        };
        // 4 rounds x 2 cameras: ball every call, players on calls 0 and 3.
        assert_eq!(n(&ball_calls), 8);
        assert_eq!(n(&player_calls), 4);
    }

    #[test]
    fn dual_single_class_models_use_their_class() {
        let (ball, _) = Fake::boxed(&["object"], &[(0, 0.5)]);
        let (players, _) = Fake::boxed(&["human"], &[(0, 0.5)]);
        let mut d = ClassRoleDetector::dual(ball, 0.25, players, 0.40, 1);
        let out = d.detect(CameraId::Left, &frame()).unwrap();
        assert_eq!(classes(&out), vec![(BALL_CLASS, 0.5), (PLAYER_CLASS, 0.5)]);
    }

    #[test]
    fn player_interval_rounds_up_to_ball_multiple() {
        assert_eq!(effective_player_interval(1, 3), 3);
        assert_eq!(effective_player_interval(2, 3), 4);
        assert_eq!(effective_player_interval(3, 3), 3);
        assert_eq!(effective_player_interval(5, 1), 5);
        assert_eq!(effective_player_interval(0, 0), 1);
    }
}
