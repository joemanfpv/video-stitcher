//! Camera review: the saved AI detections and the planned camera drawn
//! over the preview, to see why the exported camera moved as it did
//! (see [`reco_autocam::review`]).
//!
//! The review is built once (in the background: planning a whole match
//! takes a few seconds) and then turned into overlay shapes for every
//! rendered preview frame:
//!
//! - detection boxes (the followed ball bold, other ball candidates
//!   orange, ignored ones grey, players blue; a candidate that has lain
//!   still fades as its still time grows),
//! - the followed ball's recent trail,
//! - the field mask outline,
//! - the exported frame's outline,
//!
//! plus a timeline strip (camera, ball and players across the court over
//! the minute around the playhead) and a "why" summary for the moment.
//!
//! It also lists the moments worth checking first: the camera away from
//! most players (see [`reco_autocam::review::OffPlay`]), where a wrong
//! ball usually pulls it.
//!
//! Shapes are SVG-style path commands for Slint `Path` elements, in a box
//! 1000 high over the picture (100 high over the timeline) and as wide
//! as the element's aspect makes it: Slint fits a path's viewbox into
//! the element keeping its aspect, so a box of another shape would
//! squeeze the drawing off the picture.

use reco_autocam::review::{BallFate, OffPlay, OffPlayConfig, Review, ReviewDetection, ReviewStep};
use reco_core::calibration::{FieldRoiChange, MatchCalibration};
use reco_core::detect::detector::CameraId;
use reco_core::render::scene::SceneGeometry;

/// Box kinds, as the UI colours them.
pub const KIND_CHOSEN: i32 = 0;
/// A ball candidate the path could have used.
pub const KIND_CANDIDATE: i32 = 1;
/// A ball candidate left out (outside the mask, too weak).
pub const KIND_IGNORED: i32 = 2;
/// A player.
pub const KIND_PLAYER: i32 = 3;

/// How far either side of the playhead the timeline strip shows, seconds.
pub const TIMELINE_HALF_SECS: f64 = 30.0;

/// Saved steps further than this from the playhead are not drawn.
const STEP_WITHIN_SECS: f64 = 0.5;

/// How long the followed ball's trail is, seconds.
const TRAIL_SECS: f64 = 2.0;

/// The followed ball unseen this long counts as lost on the timeline.
const LOST_SECS: f64 = 1.0;

/// Jumping to a moment lands this long before it, to see the camera
/// leave, seconds.
pub const MOMENT_LEAD_SECS: f64 = 2.0;

/// Closed outlines in panorama (yaw, pitch) radians.
pub type Outlines = Vec<Vec<(f32, f32)>>;

/// Camera image points to panorama angles with a match's calibration.
pub struct PanoMap {
    calibration: MatchCalibration,
    scene: SceneGeometry,
}

impl PanoMap {
    /// For `calibration`, as the stitch pipeline lays it out.
    pub fn new(calibration: &MatchCalibration) -> Self {
        let aspect = calibration.left.width as f32 / calibration.left.height.max(1) as f32;
        Self {
            scene: SceneGeometry::from_layout_with_aspect(&calibration.layout, aspect),
            calibration: calibration.clone(),
        }
    }

    /// Panorama (yaw, pitch) radians of a normalized camera point.
    pub fn map(&self, camera: CameraId, x: f32, y: f32) -> Option<(f32, f32)> {
        reco_core::projection::camera_to_panorama(camera, x, y, &self.calibration, &self.scene)
            .map(|p| (p.yaw, p.pitch))
    }

    /// The camera that sees panorama direction (`yaw`, `pitch`) and the
    /// normalized point in its image. Where both cameras see it (the
    /// overlap), the one it sits further inside.
    pub fn to_camera(&self, yaw: f32, pitch: f32) -> Option<(CameraId, f32, f32)> {
        [CameraId::Left, CameraId::Right]
            .into_iter()
            .filter_map(|camera| {
                let (x, y) = reco_core::projection::panorama_to_camera(
                    yaw,
                    pitch,
                    camera,
                    &self.calibration,
                    &self.scene,
                )?;
                let inside = x.min(1.0 - x).min(y).min(1.0 - y);
                (inside >= 0.0).then_some((camera, x, y, inside))
            })
            .max_by(|a, b| a.3.total_cmp(&b.3))
            .map(|(camera, x, y, _)| (camera, x, y))
    }
}

/// The panorama direction (yaw, pitch, radians) that `project` puts at
/// picture point (`x`, `y`): a coarse search over the panorama, then
/// Newton steps. `None` when no direction lands within a hundredth of the
/// picture of it.
pub fn unproject(
    project: impl Fn(f32, f32) -> Option<(f32, f32)>,
    x: f32,
    y: f32,
) -> Option<(f32, f32)> {
    let miss = |yaw: f32, pitch: f32| {
        project(yaw, pitch).map(|(px, py)| ((px - x).powi(2) + (py - y).powi(2)).sqrt())
    };
    // Coarse: every degree over the panorama's plausible range.
    let step = 1f32.to_radians();
    let mut best: Option<(f32, f32, f32)> = None;
    for i in -150..=150 {
        for j in -85..=60 {
            let (yaw, pitch) = (i as f32 * step, j as f32 * step);
            if let Some(d) = miss(yaw, pitch)
                && best.is_none_or(|b| d < b.2)
            {
                best = Some((yaw, pitch, d));
            }
        }
    }
    let (mut yaw, mut pitch, _) = best?;
    // Refine: Newton with a finite-difference Jacobian.
    let h = 1e-4f32;
    for _ in 0..20 {
        let (px, py) = project(yaw, pitch)?;
        let (ex, ey) = (px - x, py - y);
        if ex.abs() < 1e-6 && ey.abs() < 1e-6 {
            break;
        }
        let (ax, ay) = project(yaw + h, pitch)?;
        let (bx, by) = project(yaw, pitch + h)?;
        let (j11, j21) = ((ax - px) / h, (ay - py) / h);
        let (j12, j22) = ((bx - px) / h, (by - py) / h);
        let det = j11 * j22 - j12 * j21;
        if det.abs() < 1e-9 {
            break;
        }
        yaw -= (j22 * ex - j12 * ey) / det;
        pitch -= (-j21 * ex + j11 * ey) / det;
    }
    (miss(yaw, pitch)? < 0.01).then_some((yaw, pitch))
}

/// Tick marks on the timeline strip (see [`timeline`]) at the flagged
/// match times `flags` near `secs`, for a strip `aspect` times as wide as
/// it is high.
pub fn flag_ticks(flags: impl IntoIterator<Item = f64>, secs: f64, aspect: f64) -> String {
    let width = 100.0 * aspect.max(0.1);
    let (from, to) = (secs - TIMELINE_HALF_SECS, secs + TIMELINE_HALF_SECS);
    flags
        .into_iter()
        .filter(|t| (from..=to).contains(t))
        .map(|t| {
            let x = (t - from) / (to - from) * width;
            format!("M {x:.1} 0 L {x:.1} 100 ")
        })
        .collect()
}

/// A built review and what it needs for drawing.
pub struct ReviewData {
    /// The review.
    pub review: Review,
    /// Field mask outlines in panorama angles, per mask change: its
    /// start time and closed polylines.
    pub masks: Vec<(f64, Outlines)>,
    /// The moments the camera was away from most players, in time order.
    pub moments: Vec<OffPlay>,
    map: PanoMap,
}

impl ReviewData {
    /// The camera and normalized image point that see panorama
    /// direction (`yaw`, `pitch`), see [`PanoMap::to_camera`].
    pub fn camera_point(&self, yaw: f32, pitch: f32) -> Option<(CameraId, f32, f32)> {
        self.map.to_camera(yaw, pitch)
    }

    /// Wrap `review`, tracing the field masks' outlines with `calibration`,
    /// and with `hoops` the areas around the hoops marked on them.
    pub fn new(
        review: Review,
        calibration: &MatchCalibration,
        masks: &[FieldRoiChange],
        hoops: bool,
    ) -> Self {
        let map = PanoMap::new(calibration);
        let aspect = f64::from(calibration.left.width) / f64::from(calibration.left.height.max(1));
        let circle = |m: &reco_core::calibration::FieldMark| -> Vec<(f32, f32)> {
            let cam = match m.camera {
                reco_core::calibration::MarkCamera::Left => CameraId::Left,
                reco_core::calibration::MarkCamera::Right => CameraId::Right,
            };
            (0..=48)
                .filter_map(|i| {
                    let (s, c) = (f64::from(i) / 48.0 * std::f64::consts::TAU).sin_cos();
                    let r = reco_autocam::HOOP_RADIUS;
                    map.map(cam, (m.x + r * c / aspect) as f32, (m.y + r * s) as f32)
                })
                .collect()
        };
        let masks = masks
            .iter()
            .map(|m| {
                let lines = [
                    (CameraId::Left, &m.roi.left),
                    (CameraId::Right, &m.roi.right),
                ]
                .into_iter()
                .filter(|(_, pts)| pts.len() >= 3)
                .map(|(cam, pts)| {
                    let mut line = Vec::new();
                    for k in 0..pts.len() {
                        let (a, b) = (pts[k], pts[(k + 1) % pts.len()]);
                        for i in 0..12 {
                            let f = i as f64 / 12.0;
                            let x = a[0] + (b[0] - a[0]) * f;
                            let y = a[1] + (b[1] - a[1]) * f;
                            if let Some(p) = map.map(cam, x as f32, y as f32) {
                                line.push(p);
                            }
                        }
                    }
                    if let Some(&first) = line.first() {
                        line.push(first);
                    }
                    line
                })
                .chain(m.roi.goals.iter().filter(|_| hoops).map(&circle))
                .collect();
                (m.start_secs, lines)
            })
            .collect();
        let moments = review.off_play(&OffPlayConfig::default());
        Self {
            review,
            masks,
            moments,
            map,
        }
    }

    /// The mask outline in force at `secs`.
    fn mask_at(&self, secs: f64) -> Option<&Outlines> {
        self.masks
            .iter()
            .filter(|(start, _)| *start <= secs)
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .or_else(|| self.masks.first())
            .map(|(_, lines)| lines)
    }
}

/// A ball detection picked in the review, as a "not the ball" mark
/// names it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallPick {
    /// The saved step's source time, seconds.
    pub secs: f64,
    /// The camera it was seen in.
    pub camera: reco_core::detect::detector::CameraId,
    /// Box centre in the camera image, normalized.
    pub x: f32,
    /// See `x`.
    pub y: f32,
    /// The mark covering it, if it is marked not the ball.
    pub mark: Option<usize>,
    /// The camera follows it.
    pub chosen: bool,
}

impl BallPick {
    /// The same detection as `other` (marks aside).
    pub fn same(&self, other: &BallPick) -> bool {
        self.camera == other.camera
            && (self.secs - other.secs).abs() < 1e-6
            && (self.x - other.x).abs() < 1e-6
            && (self.y - other.y).abs() < 1e-6
    }
}

/// One box to draw, in normalized picture coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayBox {
    /// Left edge.
    pub x: f32,
    /// Top edge.
    pub y: f32,
    /// Width.
    pub w: f32,
    /// Height.
    pub h: f32,
    /// [`KIND_CHOSEN`] and friends.
    pub kind: i32,
    /// Opacity (faded for a candidate lying still).
    pub alpha: f32,
    /// What it is and what became of it.
    pub tip: String,
    /// For a ball: which detection it is, to mark.
    pub pick: Option<BallPick>,
}

/// Everything drawn over the picture for one frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Overlay {
    /// Detection boxes.
    pub boxes: Vec<OverlayBox>,
    /// The exported frame's outline.
    pub frame: String,
    /// The field mask's outline.
    pub mask: String,
    /// The followed ball's trail.
    pub trail: String,
}

/// Path commands (`width` x 1000 box) for a polyline of panorama angles;
/// points behind the view break the line.
fn polyline(
    points: &[(f32, f32)],
    project: &impl Fn(f32, f32) -> Option<(f32, f32)>,
    width: f32,
    close: bool,
) -> String {
    let mut out = String::new();
    let mut pen_down = false;
    let mut all = true;
    for &(yaw, pitch) in points {
        match project(yaw, pitch) {
            Some((x, y)) => {
                let (x, y) = (
                    (x * width).clamp(-3.0 * width, 4.0 * width),
                    (y * 1000.0).clamp(-3000.0, 4000.0),
                );
                out += &format!("{} {x:.1} {y:.1} ", if pen_down { "L" } else { "M" });
                pen_down = true;
            }
            None => {
                pen_down = false;
                all = false;
            }
        }
    }
    if close && all && !out.is_empty() {
        out += "Z";
    }
    out
}

/// The normalized box of a detection on screen, if all of it is in front
/// of the view and some of it on screen.
fn detection_box(
    d: &ReviewDetection,
    map: &PanoMap,
    project: &impl Fn(f32, f32) -> Option<(f32, f32)>,
) -> Option<(f32, f32, f32, f32)> {
    let (hw, hh) = (d.width * 0.5, d.height * 0.5);
    let mut lo = (f32::INFINITY, f32::INFINITY);
    let mut hi = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (dx, dy) in [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)] {
        let (yaw, pitch) = map.map(d.camera, d.center_x + dx, d.center_y + dy)?;
        let (x, y) = project(yaw, pitch)?;
        lo = (lo.0.min(x), lo.1.min(y));
        hi = (hi.0.max(x), hi.1.max(y));
    }
    let on_screen = hi.0 > 0.0 && lo.0 < 1.0 && hi.1 > 0.0 && lo.1 < 1.0;
    on_screen.then_some((lo.0, lo.1, hi.0 - lo.0, hi.1 - lo.1))
}

/// Opacity for a candidate that has stayed `still_secs` in one place:
/// full up to 3 s, fading to a third by 30 s.
pub fn still_alpha(still_secs: f64) -> f32 {
    let f = ((still_secs - 3.0) / 27.0).clamp(0.0, 1.0) as f32;
    1.0 - 0.67 * f
}

fn ball_kind(fate: &BallFate) -> i32 {
    match fate {
        BallFate::Chosen => KIND_CHOSEN,
        BallFate::NotChosen { score, .. } if *score > 0.0 => KIND_CANDIDATE,
        _ => KIND_IGNORED,
    }
}

/// The overlay at `secs` for a picture rendered so that `project` maps
/// panorama angles to it; `frame_border` is the exported frame's border
/// (panorama angles), if there is a plan. Paths are drawn in a box
/// `1000 * aspect` x 1000, `aspect` being the picture's width / height.
pub fn overlay(
    data: &ReviewData,
    secs: f64,
    project: impl Fn(f32, f32) -> Option<(f32, f32)>,
    frame_border: &[(f32, f32)],
    aspect: f32,
) -> Overlay {
    let width = 1000.0 * aspect.max(0.01);
    let review = &data.review;
    let mut boxes = Vec::new();
    if let Some(step) = review.step_near(secs, STEP_WITHIN_SECS) {
        for p in &step.players {
            if let Some((x, y, w, h)) = detection_box(p, &data.map, &project) {
                boxes.push(OverlayBox {
                    x,
                    y,
                    w,
                    h,
                    kind: KIND_PLAYER,
                    alpha: 1.0,
                    tip: format!("Player ({:.0}%)", p.confidence * 100.0),
                    pick: None,
                });
            }
        }
        for b in &step.balls {
            if let Some((x, y, w, h)) = detection_box(&b.detection, &data.map, &project) {
                // Small balls get a box big enough to see.
                let (cx, cy) = (x + w * 0.5, y + h * 0.5);
                let (w, h) = (w.max(0.012), h.max(0.02));
                boxes.push(OverlayBox {
                    x: cx - w * 0.5,
                    y: cy - h * 0.5,
                    w,
                    h,
                    kind: ball_kind(&b.fate),
                    alpha: if b.fate == BallFate::Chosen {
                        1.0
                    } else {
                        still_alpha(b.fate.still_secs())
                    },
                    tip: format!(
                        "Ball{} ({:.0}%): {}",
                        if b.outside { " outside the mask" } else { "" },
                        b.detection.confidence * 100.0,
                        b.fate.reason()
                    ),
                    pick: Some(BallPick {
                        secs: step.secs,
                        camera: b.detection.camera,
                        x: b.detection.center_x,
                        y: b.detection.center_y,
                        mark: match b.fate {
                            BallFate::MarkedNotBall { mark } => Some(mark),
                            _ => None,
                        },
                        chosen: b.fate == BallFate::Chosen,
                    }),
                });
            }
        }
    }
    // Draw players first, the followed ball last (on top).
    boxes.sort_by_key(|b| match b.kind {
        KIND_PLAYER => 0,
        KIND_IGNORED => 1,
        KIND_CANDIDATE => 2,
        _ => 3,
    });

    let trail: Vec<(f32, f32)> = review
        .steps
        .iter()
        .filter(|s| s.secs <= secs + 1e-6 && s.secs >= secs - TRAIL_SECS)
        .filter_map(chosen)
        .map(|d| (d.yaw, d.pitch))
        .collect();
    let mask = data
        .mask_at(secs)
        .map(|lines| {
            lines
                .iter()
                .map(|l| polyline(l, &project, width, false))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .unwrap_or_default();
    let mut frame_closed = frame_border.to_vec();
    if let Some(&first) = frame_border.first() {
        frame_closed.push(first);
    }
    Overlay {
        boxes,
        frame: polyline(&frame_closed, &project, width, false),
        mask,
        trail: if trail.len() >= 2 {
            polyline(&trail, &project, width, false)
        } else {
            String::new()
        },
    }
}

/// The followed ball at a step.
fn chosen(step: &ReviewStep) -> Option<&ReviewDetection> {
    step.balls
        .iter()
        .find(|b| b.fate == BallFate::Chosen)
        .map(|b| &b.detection)
}

/// The tip of the box under (`x`, `y`) (normalized), the topmost first.
pub fn hit(boxes: &[OverlayBox], x: f32, y: f32) -> Option<&str> {
    const SLACK: f32 = 0.006;
    boxes
        .iter()
        .rev()
        .find(|b| {
            x >= b.x - SLACK && x <= b.x + b.w + SLACK && y >= b.y - SLACK && y <= b.y + b.h + SLACK
        })
        .map(|b| b.tip.as_str())
}

/// The ball under (`x`, `y`) (normalized), the topmost first.
pub fn pick(boxes: &[OverlayBox], x: f32, y: f32) -> Option<BallPick> {
    const SLACK: f32 = 0.006;
    boxes
        .iter()
        .rev()
        .filter(|b| b.pick.is_some())
        .find(|b| {
            x >= b.x - SLACK && x <= b.x + b.w + SLACK && y >= b.y - SLACK && y <= b.y + b.h + SLACK
        })
        .and_then(|b| b.pick)
}

/// Shapes for the timeline strip (`100 * aspect` x 100 box: time
/// across, the court's left side at the top).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Timeline {
    /// First and last second shown.
    pub from: f64,
    /// See `from`.
    pub to: f64,
    /// The planned camera's centre.
    pub camera: String,
    /// The planned frame's left and right edges.
    pub frame_edges: String,
    /// The followed ball.
    pub ball: String,
    /// The players' spread per sighting.
    pub players: String,
    /// Shading where the followed ball is lost.
    pub lost: String,
    /// Shading over the moments the camera was away from most players.
    pub away: String,
}

/// The timeline strip around `secs`, for a strip `aspect` times as wide
/// as it is high.
pub fn timeline(data: &ReviewData, secs: f64, aspect: f64) -> Timeline {
    let width = 100.0 * aspect.max(0.1);
    let review = &data.review;
    let (from, to) = (secs - TIMELINE_HALF_SECS, secs + TIMELINE_HALF_SECS);
    let (lo, hi) = (review.scene.view_yaw_min_deg, review.scene.view_yaw_max_deg);
    let span = (hi - lo).max(1.0);
    let tx = |t: f64| (t - from) / (to - from) * width;
    // Higher yaw is further left: the top of the strip.
    let yy = |deg: f64| ((hi - deg) / span * 100.0).clamp(-5.0, 105.0);

    let mut players = String::new();
    let mut ball = String::new();
    let mut lost = String::new();
    let mut last_seen: Option<f64> = None;
    let mut lost_from: Option<f64> = None;
    for s in review
        .steps
        .iter()
        .filter(|s| s.secs >= from - 5.0 && s.secs <= to)
    {
        let ys: Vec<f64> = s
            .players
            .iter()
            .map(|p| f64::from(p.yaw).to_degrees())
            .collect();
        if s.secs >= from && !ys.is_empty() {
            let a = ys.iter().copied().fold(f64::INFINITY, f64::min);
            let b = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            players += &format!(
                "M {:.1} {:.1} L {:.1} {:.1} ",
                tx(s.secs),
                yy(b),
                tx(s.secs),
                yy(a)
            );
        }
        match chosen(s) {
            Some(d) => {
                if s.secs >= from {
                    let (x, y) = (tx(s.secs), yy(f64::from(d.yaw).to_degrees()));
                    ball += &format!("M {:.1} {y:.1} L {:.1} {y:.1} ", x - 1.5, x + 1.5);
                }
                if let Some(a) = lost_from.take() {
                    push_lost(&mut lost, tx(a.max(from)), tx(s.secs));
                }
                last_seen = Some(s.secs);
            }
            None => {
                if lost_from.is_none()
                    && let Some(seen) = last_seen
                    && s.secs - seen > LOST_SECS
                {
                    lost_from = Some(seen);
                }
            }
        }
    }
    if let Some(a) = lost_from {
        push_lost(&mut lost, tx(a.max(from)), tx(to.min(secs.max(a))));
    }
    let mut away = String::new();
    for m in data
        .moments
        .iter()
        .filter(|m| m.end_secs >= from && m.start_secs <= to)
    {
        push_lost(
            &mut away,
            tx(m.start_secs.max(from)),
            tx(m.end_secs.min(to)),
        );
    }

    let mut camera = String::new();
    let mut edges_l = String::new();
    let mut edges_r = String::new();
    if let Some(plan) = &review.plan {
        let mut pen = false;
        let mut t = from;
        while t <= to {
            if let Some((yaw, fov)) = plan.at(t).filter(|_| {
                review
                    .span()
                    .is_some_and(|(a, b)| t >= a - 1.0 && t <= b + 1.0)
            }) {
                let half = reco_autocam::planner::half_width_from_fov(fov, review.scene.aspect);
                let cmd = if pen { "L" } else { "M" };
                camera += &format!("{cmd} {:.1} {:.1} ", tx(t), yy(yaw));
                edges_l += &format!("{cmd} {:.1} {:.1} ", tx(t), yy(yaw + half));
                edges_r += &format!("{cmd} {:.1} {:.1} ", tx(t), yy(yaw - half));
                pen = true;
            } else {
                pen = false;
            }
            t += 0.25;
        }
    }
    Timeline {
        from,
        to,
        camera,
        frame_edges: format!("{edges_l}{edges_r}"),
        ball,
        players,
        lost,
        away,
    }
}

/// The moment the playhead at `secs` is on: from a jump's landing point
/// before it to a second after it.
pub fn moment_at(moments: &[OffPlay], secs: f64) -> Option<usize> {
    moments
        .iter()
        .position(|m| secs >= m.start_secs - MOMENT_LEAD_SECS - 0.5 && secs <= m.end_secs + 1.0)
}

/// The next (`forward`) or previous moment from `secs` that `skip` does
/// not leave out, past the one the playhead is on.
pub fn step_moment(
    moments: &[OffPlay],
    secs: f64,
    forward: bool,
    skip: impl Fn(&OffPlay) -> bool,
) -> Option<usize> {
    let here = moment_at(moments, secs);
    let mut wanted = moments
        .iter()
        .enumerate()
        .filter(|(i, m)| Some(*i) != here && !skip(m));
    if forward {
        wanted.find(|(_, m)| m.start_secs > secs).map(|(i, _)| i)
    } else {
        wanted
            .filter(|(_, m)| m.start_secs < secs)
            .last()
            .map(|(i, _)| i)
    }
}

/// One line on a moment: how long, how many players were in view, and
/// what the camera was following.
pub fn describe_moment(m: &OffPlay) -> String {
    let what = match m.ball_from_players_deg {
        Some(d) if d >= 15.0 => format!("following a ball {d:.0}° from the middle of the players"),
        Some(_) => "following a ball near the players".to_string(),
        None => "no ball followed".to_string(),
    };
    format!(
        "{:.0} s with {} of {} players in view, {what}",
        m.secs().max(1.0),
        m.in_view,
        m.players
    )
}

fn push_lost(out: &mut String, x0: f64, x1: f64) {
    if x1 > x0 {
        *out += &format!("M {x0:.1} 0 L {x1:.1} 0 L {x1:.1} 100 L {x0:.1} 100 Z ");
    }
}

/// A few lines on why the camera is where it is at `secs`.
pub fn why(data: &ReviewData, secs: f64) -> String {
    let review = &data.review;
    let mut lines = Vec::new();
    if let Some((a, b)) = review.span()
        && (secs < a - 1.0 || secs > b + 1.0)
    {
        lines.push(format!(
            "No saved detections here: they cover {} to {}. Export this part (two passes) to see it.",
            clock(a),
            clock(b)
        ));
        return lines.join("\n");
    }
    match (&review.plan, review.camera_at(secs)) {
        (Some(plan), Some(cam)) => {
            let yaw = f64::from(cam.yaw).to_degrees();
            let fov = f64::from(cam.fov_degrees.unwrap_or(0.0));
            let width = 2.0 * reco_autocam::planner::half_width_from_fov(fov, review.scene.aspect);
            let speed = match (plan.at(secs - 0.25), plan.at(secs + 0.25)) {
                (Some(a), Some(b)) => (b.0 - a.0) / 0.5,
                _ => 0.0,
            };
            let moving = if speed.abs() < 0.5 {
                "holding still".to_string()
            } else {
                format!(
                    "panning {} at {:.0}°/s",
                    if speed > 0.0 { "left" } else { "right" },
                    speed.abs()
                )
            };
            lines.push(format!(
                "Camera: aimed at {yaw:+.0}°, {width:.0}° wide, {moving}."
            ));
        }
        _ => lines.push(format!(
            "No planned camera: {}",
            review.plan_error.as_deref().unwrap_or("nothing to plan")
        )),
    }
    let step = review.step_near(secs, STEP_WITHIN_SECS);
    match step.and_then(chosen) {
        Some(d) => lines.push(format!(
            "Ball: followed at {:+.0}° ({:.0}%). The camera keeps it in frame.",
            f64::from(d.yaw).to_degrees(),
            d.confidence * 100.0
        )),
        None => {
            let seen = review
                .steps
                .iter()
                .rev()
                .filter(|s| s.secs <= secs)
                .find(|s| chosen(s).is_some())
                .map(|s| secs - s.secs);
            lines.push(match seen {
                Some(gap) if gap < 60.0 => format!(
                    "Ball: not followed for {gap:.1} s - the camera frames the players and \
                     bridges to where the ball is seen next."
                ),
                _ => "Ball: not followed here - the camera frames the players.".into(),
            });
        }
    }
    if let Some(step) = step {
        if !step.players.is_empty() {
            let ys: Vec<f64> = step
                .players
                .iter()
                .map(|p| f64::from(p.yaw).to_degrees())
                .collect();
            let a = ys.iter().copied().fold(f64::INFINITY, f64::min);
            let b = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            lines.push(format!(
                "Players: {} seen, spread over {:.0}° ({b:+.0}° to {a:+.0}°).",
                ys.len(),
                b - a
            ));
        }
        let ignored: Vec<String> = step
            .balls
            .iter()
            .filter(|b| b.fate != BallFate::Chosen)
            .map(|b| b.fate.reason())
            .collect();
        if !ignored.is_empty() {
            lines.push(format!("Other ball detections: {}.", ignored.join("; ")));
        }
    }
    if let Some(why) = review.hoop_note {
        lines.push(format!(
            "Note: the ball isn't followed around the hoops: {why}."
        ));
    }
    if let Some(why) = &review.stale {
        lines.push(format!(
            "Note: these detections were made with other settings ({why}); the next export \
             runs the AI again."
        ));
    }
    lines.join("\n")
}

fn clock(secs: f64) -> String {
    let t = secs.max(0.0) as u64;
    if t >= 3600 {
        format!("{}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60)
    } else {
        format!("{}:{:02}", t / 60, t % 60)
    }
}

/// Decides when an open review is re-planned: once what it would be
/// built from (its key) has stayed different from what it was built
/// from for a moment, so a slider drag re-plans once, at the end.
#[derive(Debug, Default)]
pub struct RebuildWatch {
    /// The key the review was last built from; `None` while closed.
    built: Option<String>,
    /// A different key, and when it was first seen.
    changed: Option<(String, std::time::Instant)>,
}

impl RebuildWatch {
    /// The review is being built from `key`.
    pub fn built(&mut self, key: String) {
        self.built = Some(key);
        self.changed = None;
    }

    /// The review closed: nothing to watch.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// `key` is what the review would be built from at `now`: whether
    /// to re-plan it, the key having stayed changed for `settle`.
    pub fn check(
        &mut self,
        key: String,
        now: std::time::Instant,
        settle: std::time::Duration,
    ) -> bool {
        if self.built.as_ref().is_none_or(|b| *b == key) {
            self.changed = None;
            return false;
        }
        match &self.changed {
            Some((k, since)) if *k == key => now.duration_since(*since) >= settle,
            _ => {
                self.changed = Some((key, now));
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unproject_inverts_a_projection() {
        // A smooth, non-linear stand-in for the view: higher yaw is
        // further left, as in the preview.
        let project = |yaw: f32, pitch: f32| {
            let (x, y) = (0.5 - yaw.tan() * 0.8, 0.5 - pitch.sin() * 1.2);
            ((-0.2..=1.2).contains(&x) && (-0.2..=1.2).contains(&y)).then_some((x, y))
        };
        for (yaw, pitch) in [(0.0f32, 0.0f32), (0.31, -0.42), (-0.5, 0.2)] {
            let (x, y) = project(yaw, pitch).unwrap();
            let (u, v) = unproject(project, x, y).unwrap();
            assert!(
                (u - yaw).abs() < 1e-3 && (v - pitch).abs() < 1e-3,
                "{u} {v}"
            );
        }
        // Nothing lands there.
        assert!(unproject(project, 5.0, 5.0).is_none());
    }

    #[test]
    fn flag_ticks_mark_flags_in_the_strip() {
        let ticks = flag_ticks([100.0, 115.0, 200.0], 100.0, 2.0);
        // 60 s across 200 units: the playhead's flag is mid-strip, 15 s
        // on is 50 units right, 200 s is off the strip.
        assert_eq!(ticks, "M 100.0 0 L 100.0 100 M 150.0 0 L 150.0 100 ");
    }

    #[test]
    fn rebuild_watch_waits_for_settings_to_settle() {
        use std::time::{Duration, Instant};
        let settle = Duration::from_secs(1);
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let mut w = RebuildWatch::default();
        assert!(!w.check("a".into(), at(0), settle), "closed: nothing to do");
        w.built("a".into());
        assert!(!w.check("a".into(), at(0), settle));
        // A slider drag: each new value restarts the wait.
        assert!(!w.check("b".into(), at(0), settle));
        assert!(!w.check("c".into(), at(800), settle));
        assert!(!w.check("c".into(), at(1500), settle));
        assert!(w.check("c".into(), at(1800), settle));
        // Changed and back: no rebuild.
        w.built("c".into());
        assert!(!w.check("d".into(), at(2000), settle));
        assert!(!w.check("c".into(), at(3500), settle));
        assert!(!w.check("c".into(), at(5000), settle));
        w.clear();
        assert!(!w.check("e".into(), at(6000), settle));
    }

    fn moment(start: f64, end: f64) -> OffPlay {
        OffPlay {
            start_secs: start,
            end_secs: end,
            worst_secs: start,
            in_view: 2,
            players: 12,
            ball_from_players_deg: Some(31.0),
        }
    }

    #[test]
    fn moments_step_past_the_one_on_screen_and_skip_checked_ones() {
        let ms = [moment(10.0, 13.0), moment(40.0, 42.0), moment(80.0, 85.0)];
        assert_eq!(moment_at(&ms, 8.0), Some(0), "landing before it");
        assert_eq!(moment_at(&ms, 13.5), Some(0));
        assert_eq!(moment_at(&ms, 20.0), None);
        let none = |_: &OffPlay| false;
        assert_eq!(step_moment(&ms, 0.0, true, none), Some(0));
        // On the first, next is the second; back from it is nothing.
        assert_eq!(step_moment(&ms, 8.0, true, none), Some(1));
        assert_eq!(step_moment(&ms, 8.0, false, none), None);
        assert_eq!(step_moment(&ms, 60.0, false, none), Some(1));
        let checked = |m: &OffPlay| m.start_secs == 40.0;
        assert_eq!(step_moment(&ms, 8.0, true, checked), Some(2));
        assert_eq!(step_moment(&ms, 90.0, true, none), None);
    }

    #[test]
    fn moments_read_easily() {
        assert_eq!(
            describe_moment(&moment(10.0, 16.2)),
            "6 s with 2 of 12 players in view, following a ball 31° from the middle of the players"
        );
        let lost = OffPlay {
            ball_from_players_deg: None,
            ..moment(1.0, 1.4)
        };
        assert!(describe_moment(&lost).starts_with("1 s with"));
        assert!(describe_moment(&lost).ends_with("no ball followed"));
    }

    #[test]
    fn still_candidates_fade() {
        assert_eq!(still_alpha(0.0), 1.0);
        assert_eq!(still_alpha(3.0), 1.0);
        assert!(still_alpha(15.0) < 0.8);
        assert!((still_alpha(60.0) - 0.33).abs() < 1e-3);
    }

    #[test]
    fn polylines_break_behind_the_view() {
        let project = |yaw: f32, _pitch: f32| (yaw >= 0.0).then_some((yaw, 0.5));
        let p = polyline(
            &[(0.1, 0.0), (0.2, 0.0), (-1.0, 0.0), (0.3, 0.0)],
            &project,
            1000.0,
            true,
        );
        assert_eq!(p, "M 100.0 500.0 L 200.0 500.0 M 300.0 500.0 ");
        let closed = polyline(&[(0.1, 0.0), (0.2, 0.0)], &project, 1000.0, true);
        assert!(closed.ends_with('Z'));
    }

    #[test]
    fn wide_pictures_get_a_wide_box() {
        // A 2:1 picture: across runs to 2000 so the box has the
        // picture's shape, down still to 1000.
        let project = |x: f32, y: f32| Some((x, y));
        let p = polyline(&[(0.5, 0.5), (1.0, 1.0)], &project, 2000.0, false);
        assert_eq!(p, "M 1000.0 500.0 L 2000.0 1000.0 ");
    }

    #[test]
    fn hit_finds_the_topmost_box() {
        let b = |x: f32, kind: i32, tip: &str| OverlayBox {
            x,
            y: 0.4,
            w: 0.1,
            h: 0.1,
            kind,
            alpha: 1.0,
            tip: tip.into(),
            pick: (kind != KIND_PLAYER).then_some(BallPick {
                secs: 1.0,
                camera: reco_core::detect::detector::CameraId::Left,
                x,
                y: 0.5,
                mark: None,
                chosen: kind == KIND_CHOSEN,
            }),
        };
        let boxes = vec![b(0.40, KIND_PLAYER, "player"), b(0.45, KIND_CHOSEN, "ball")];
        assert_eq!(hit(&boxes, 0.47, 0.45), Some("ball"));
        assert_eq!(hit(&boxes, 0.41, 0.45), Some("player"));
        assert_eq!(hit(&boxes, 0.9, 0.9), None);
        // Only balls can be picked.
        assert_eq!(pick(&boxes, 0.47, 0.45).map(|p| p.x), Some(0.45));
        assert_eq!(pick(&boxes, 0.41, 0.45), None);
        let p = pick(&boxes, 0.47, 0.45).unwrap();
        assert!(p.same(&BallPick { mark: Some(3), ..p }));
        assert!(!p.same(&BallPick { x: 0.5, ..p }));
    }

    #[test]
    fn clock_reads_like_the_timeline() {
        assert_eq!(clock(83.4), "1:23");
        assert_eq!(clock(3725.0), "1:02:05");
    }
}
