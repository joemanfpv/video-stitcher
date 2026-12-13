//! ROI-filtered detector decorator.
//!
//! Wraps any [`UnifiedDetector`] to drop detections whose camera-space
//! position falls outside a playing-field polygon. This moves
//! sports-domain filtering out of `reco-core` (which stays domain-
//! agnostic) into `reco-autocam`.
//!
//! Per-class anchor policy (Step 7c):
//!
//! - [`RoiAnchor::Center`] (default) tests the bounding-box center.
//!   Appropriate for balls and any "the detection is a point-shaped
//!   target" class.
//! - [`RoiAnchor::Bottom`] tests the feet (bottom center) AND the
//!   75th-percentile height. Both must be inside the polygon. Meant
//!   for upright classes (players, refs) so a coach leaning in from
//!   the sideline whose feet are just inside the boundary but whose
//!   body is mostly outside gets rejected.
//! - [`RoiAnchor::Top`] is the upside-down mirror of `Bottom`.
//! - [`RoiAnchor::Feet`] tests only the feet (bottom center). Players
//!   on the far touchline stand inside the field while their bodies
//!   rise above its outline in the image; this keeps them.
//!
//! Every test allows an edge tolerance
//! ([`with_edge_tolerance`](RoiFilteredDetector::with_edge_tolerance)):
//! a point that far outside the outline still counts as inside, for
//! masks drawn slightly tight.
//!
//! Optionally one class (the ball) is not dropped outside the field
//! but re-labelled ([`with_outside_class`](RoiFilteredDetector::with_outside_class))
//! while it is within a band around the field: above it (a high ball
//! on the far side) or just beside it (a throw-in). The ball tracker
//! uses that class only to continue a track, never to start one, so a
//! spare ball by the sideline cannot take over.
//!
//! One decorator covers every residency (CPU / CUDA / Metal) because
//! [`UnifiedDetector`] dispatches internally on the
//! [`DetectorFrame`] variant the backend accepts.

use std::collections::HashMap;

use reco_core::calibration::{FieldMark, FieldRoi, FieldRoiChange, MarkCamera, active_field_roi};
use reco_core::detect::detector::{
    CameraId, Detection, DetectorError, DetectorFrame, UnifiedDetector,
};
use reco_core::projection::point_in_polygon;

/// Where on a detection's bounding box the ROI test samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RoiAnchor {
    /// Sample only `(center_x, center_y)`. Default, appropriate for
    /// balls and other point-shaped targets.
    #[default]
    Center,
    /// Sample the feet `(center_x, center_y + height/2)` AND the
    /// 75th-percentile height `(center_x, center_y + height/4)`.
    /// Both must be inside the polygon. Meant for upright classes.
    Bottom,
    /// Mirror of [`Bottom`](RoiAnchor::Bottom) for upside-down
    /// captures or ceiling-mounted cameras.
    Top,
    /// Sample only the feet `(center_x, center_y + height/2)`: a player
    /// standing on the field counts however much of the body is above
    /// the field outline.
    Feet,
}

/// The zone around the field where a re-labelled class is kept (see
/// [`RoiFilteredDetector::with_outside_class`]). Fractions of the
/// camera frame, in the same normalized coordinates as the polygon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutsideBand {
    /// How far above the field outline (towards the top of the image)
    /// a point may be: a ball in the air above the far half.
    pub above: f64,
    /// How far from the outline in any direction a point may be: a
    /// throw-in, or a ball just over a touchline.
    pub around: f64,
}

impl Default for OutsideBand {
    /// 15% of the frame height above the field, 5% around it.
    fn default() -> Self {
        Self {
            above: 0.15,
            around: 0.05,
        }
    }
}

/// How far around a marked hoop a ball counts as near it, as a fraction
/// of the camera frame's height: the backboard and the arc of a shot.
pub const HOOP_RADIUS: f64 = 0.20;

/// The circle around each marked hoop (a [`FieldRoi`]'s goal marks).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoopCircle {
    /// Radius as a fraction of the frame height.
    pub radius: f64,
    /// Camera frame width / height, so the circle is round in the image.
    pub aspect: f64,
}

impl HoopCircle {
    /// [`HOOP_RADIUS`] on camera frames of `aspect` (width / height).
    pub fn for_aspect(aspect: f64) -> Self {
        Self {
            radius: HOOP_RADIUS,
            aspect,
        }
    }

    /// Whether normalized point `p` of `camera` is near one of `hoops`.
    pub fn contains(&self, hoops: &[FieldMark], camera: CameraId, p: [f64; 2]) -> bool {
        hoops.iter().any(|h| {
            let on = match h.camera {
                MarkCamera::Left => CameraId::Left,
                MarkCamera::Right => CameraId::Right,
            };
            on == camera && ((p[0] - h.x) * self.aspect).hypot(p[1] - h.y) <= self.radius
        })
    }
}

/// Re-label `from` detections near a hoop that the mask would drop.
#[derive(Debug, Clone, Copy)]
struct HoopRelabel {
    from: u16,
    to: u16,
    circle: HoopCircle,
}

/// The areas around the hoops marked on a schedule of field masks.
#[derive(Debug, Clone)]
pub struct HoopAreas {
    schedule: Vec<FieldRoiChange>,
    circle: HoopCircle,
}

impl HoopAreas {
    /// The hoops marked on `schedule`, or `None` when none are.
    pub fn new(mut schedule: Vec<FieldRoiChange>, circle: HoopCircle) -> Option<Self> {
        schedule.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));
        schedule
            .iter()
            .any(|c| !c.roi.goals.is_empty())
            .then_some(Self { schedule, circle })
    }

    /// Whether normalized point (`x`, `y`) of `camera` is near a hoop
    /// marked on the mask in effect at `secs`.
    pub fn contains(&self, secs: f64, camera: CameraId, x: f32, y: f32) -> bool {
        active_field_roi(&self.schedule, secs).is_some_and(|(_, roi)| {
            self.circle
                .contains(&roi.goals, camera, [f64::from(x), f64::from(y)])
        })
    }
}

/// Re-label `from` detections outside the field (but within `band`)
/// as `to` instead of dropping them.
#[derive(Debug, Clone, Copy)]
struct OutsideRelabel {
    from: u16,
    to: u16,
    band: OutsideBand,
}

/// Distance from `p` to the segment `a`-`b`.
fn dist_to_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (cx, cy) = (a[0] + t * dx - p[0], a[1] + t * dy - p[1]);
    (cx * cx + cy * cy).sqrt()
}

/// Distance from `p` to the polygon's outline.
fn dist_to_outline(p: [f64; 2], polygon: &[[f64; 2]]) -> f64 {
    let n = polygon.len();
    (0..n)
        .map(|i| dist_to_segment(p, polygon[i], polygon[(i + 1) % n]))
        .fold(f64::INFINITY, f64::min)
}

/// Inside the polygon, or within `tolerance` of its outline.
fn inside_or_near(p: [f64; 2], polygon: &[[f64; 2]], tolerance: f64) -> bool {
    point_in_polygon(p, polygon) || (tolerance > 0.0 && dist_to_outline(p, polygon) <= tolerance)
}

/// Whether segments `p1`-`p2` and `q1`-`q2` cross or touch.
fn segments_intersect(p1: [f64; 2], p2: [f64; 2], q1: [f64; 2], q2: [f64; 2]) -> bool {
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let (d1, d2) = (cross(q1, q2, p1), cross(q1, q2, p2));
    let (d3, d4) = (cross(p1, p2, q1), cross(p1, p2, q2));
    (d1 * d2 <= 0.0) && (d3 * d4 <= 0.0)
}

/// Whether `p` lies in `band` around the polygon: near its outline, or
/// above it (straight down from `p`, within `band.above`, is the field).
fn in_band(p: [f64; 2], polygon: &[[f64; 2]], band: OutsideBand) -> bool {
    if inside_or_near(p, polygon, band.around) {
        return true;
    }
    if band.above <= 0.0 {
        return false;
    }
    let below = [p[0], p[1] + band.above];
    let n = polygon.len();
    (0..n).any(|i| segments_intersect(p, below, polygon[i], polygon[(i + 1) % n]))
}

impl RoiAnchor {
    /// Return `true` if the detection passes the anchor test against
    /// `polygon`. A polygon with fewer than 3 vertices is treated as
    /// "no filter" by the caller; this method does not re-check that
    /// case.
    fn passes(self, d: &Detection, polygon: &[[f64; 2]], tolerance: f64) -> bool {
        let cx = d.center_x as f64;
        let cy = d.center_y as f64;
        let half_h = (d.height as f64) * 0.5;
        let quarter_h = (d.height as f64) * 0.25;
        let inside = |p: [f64; 2]| inside_or_near(p, polygon, tolerance);
        match self {
            RoiAnchor::Center => inside([cx, cy]),
            RoiAnchor::Bottom => inside([cx, cy + half_h]) && inside([cx, cy + quarter_h]),
            RoiAnchor::Top => inside([cx, cy - half_h]) && inside([cx, cy - quarter_h]),
            RoiAnchor::Feet => inside([cx, cy + half_h]),
        }
    }

    /// The point this anchor tests first, used for the outside band.
    fn point(self, d: &Detection) -> [f64; 2] {
        let (cx, cy, half_h) = (d.center_x as f64, d.center_y as f64, d.height as f64 * 0.5);
        match self {
            RoiAnchor::Center => [cx, cy],
            RoiAnchor::Bottom | RoiAnchor::Feet => [cx, cy + half_h],
            RoiAnchor::Top => [cx, cy - half_h],
        }
    }
}

/// How detections are tested against the mask.
#[derive(Debug, Clone, Default)]
struct Policy {
    class_anchors: HashMap<u16, RoiAnchor>,
    default_anchor: RoiAnchor,
    /// Allowance outside the outline, normalized frame units.
    tolerance: f64,
    outside: Option<OutsideRelabel>,
    hoop: Option<HoopRelabel>,
}

/// Filter detections by field ROI polygon using a per-class anchor
/// policy. Classes without an explicit entry use the default anchor.
fn filter_by_roi(detections: Vec<Detection>, roi: &FieldRoi, policy: &Policy) -> Vec<Detection> {
    detections
        .into_iter()
        .filter_map(|mut d| {
            let polygon = match d.camera {
                CameraId::Left => &roi.left,
                CameraId::Right => &roi.right,
            };
            if polygon.len() < 3 {
                return Some(d);
            }
            let anchor = policy
                .class_anchors
                .get(&d.class_id)
                .copied()
                .unwrap_or(policy.default_anchor);
            if anchor.passes(&d, polygon, policy.tolerance) {
                return Some(d);
            }
            let point = anchor.point(&d);
            match (policy.outside, policy.hoop) {
                (Some(o), _) if o.from == d.class_id && in_band(point, polygon, o.band) => {
                    d.class_id = o.to;
                    Some(d)
                }
                (_, Some(h))
                    if h.from == d.class_id && h.circle.contains(&roi.goals, d.camera, point) =>
                {
                    d.class_id = h.to;
                    Some(d)
                }
                _ => None,
            }
        })
        .collect()
}

/// A field mask (fixed, or changing during the video) and how
/// detections are tested against it: anchors per class, edge tolerance,
/// re-labelling outside the field. [`RoiFilteredDetector`] applies it
/// to a detector's output; [`filter`](Self::filter) applies it to
/// detections from anywhere, such as saved ones.
#[derive(Debug, Clone)]
pub struct FieldMask {
    /// Mask schedule, sorted by start time; one entry for a fixed mask.
    schedule: Vec<FieldRoiChange>,
    policy: Policy,
}

impl FieldMask {
    /// One mask for the whole video. All classes default to
    /// [`RoiAnchor::Center`] until
    /// [`with_class_anchor`](Self::with_class_anchor) overrides them.
    pub fn new(roi: FieldRoi) -> Self {
        Self::scheduled(vec![FieldRoiChange {
            start_secs: 0.0,
            roi,
        }])
    }

    /// Masks that change during the video. Each applies from its
    /// `start_secs` (the earliest also before it). `schedule` must not
    /// be empty.
    pub fn scheduled(mut schedule: Vec<FieldRoiChange>) -> Self {
        assert!(!schedule.is_empty(), "a field mask needs at least one mask");
        schedule.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));
        Self {
            schedule,
            policy: Policy::default(),
        }
    }

    /// Override the anchor for a specific class id. Chainable.
    pub fn with_class_anchor(mut self, class_id: u16, anchor: RoiAnchor) -> Self {
        self.policy.class_anchors.insert(class_id, anchor);
        self
    }

    /// Count points up to `tolerance` outside the outline as inside
    /// (normalized frame units, e.g. `0.01` = 1% of the frame), for a
    /// mask drawn slightly tight. Default 0. Chainable.
    pub fn with_edge_tolerance(mut self, tolerance: f64) -> Self {
        self.policy.tolerance = if tolerance.is_finite() {
            tolerance.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Keep `from` detections that fall outside the field but within
    /// `band` around it, re-labelled as class `to`, instead of dropping
    /// them. Chainable.
    pub fn with_outside_class(mut self, from: u16, to: u16, band: OutsideBand) -> Self {
        self.policy.outside = Some(OutsideRelabel { from, to, band });
        self
    }

    /// Keep `from` detections that fall outside the field (and the
    /// [outside class's](Self::with_outside_class) band) but within
    /// `circle` of a hoop marked on the mask, re-labelled as class `to`,
    /// instead of dropping them. Chainable.
    pub fn with_hoop_class(mut self, from: u16, to: u16, circle: HoopCircle) -> Self {
        self.policy.hoop = Some(HoopRelabel { from, to, circle });
        self
    }

    /// The class detections near a hoop are re-labelled to, if any.
    pub fn hoop_class(&self) -> Option<u16> {
        self.policy.hoop.map(|h| h.to)
    }

    /// Override the default anchor for classes without an explicit
    /// [`with_class_anchor`](Self::with_class_anchor) entry. Chainable.
    pub fn with_default_anchor(mut self, anchor: RoiAnchor) -> Self {
        self.policy.default_anchor = anchor;
        self
    }

    /// The class detections outside the field are re-labelled to, if any.
    pub fn outside_class(&self) -> Option<u16> {
        self.policy.outside.map(|o| o.to)
    }

    /// Index of the mask in effect at `secs` (video time).
    pub fn index_at(&self, secs: f64) -> usize {
        active_field_roi(&self.schedule, secs).map_or(0, |(i, _)| i)
    }

    /// Number of masks in the schedule.
    pub fn mask_count(&self) -> usize {
        self.schedule.len()
    }

    /// `detections` that pass mask `index` (see [`index_at`](Self::index_at)),
    /// with outside ones re-labelled. An index past the schedule uses the
    /// last mask.
    pub fn filter(&self, index: usize, detections: Vec<Detection>) -> Vec<Detection> {
        let i = index.min(self.schedule.len() - 1);
        filter_by_roi(detections, &self.schedule[i].roi, &self.policy)
    }
}

/// An [`UnifiedDetector`] decorator that filters output detections by
/// field ROI polygon using a per-class anchor policy (a [`FieldMask`]).
///
/// Wraps an inner detector and drops detections outside the playing
/// field after each `detect()` call. Works for every residency the
/// inner detector supports (CPU / CUDA / Metal / future variants)
/// because the filter runs on the post-inference `Vec<Detection>`.
///
/// Default anchor is [`RoiAnchor::Center`] (good for balls and
/// point-shaped targets); call
/// [`with_class_anchor`](Self::with_class_anchor) to override per
/// class. Common pattern:
///
/// ```rust,ignore
/// RoiFilteredDetector::new(inner, roi)
///     .with_class_anchor(person_class_id, RoiAnchor::Bottom)
/// ```
///
/// `name()` forwards to the inner detector's name so telemetry
/// still identifies the underlying backend; the ROI wrap is invisible
/// to log consumers.
pub struct RoiFilteredDetector {
    inner: Box<dyn UnifiedDetector>,
    mask: FieldMask,
    /// Index into the mask schedule of the mask in effect.
    active: usize,
    /// Inner class names, extended with the outside class's name.
    names: Option<Vec<String>>,
}

/// `names` with `name` at index `class`, growing it as needed.
pub(crate) fn name_class(names: &mut Vec<String>, class: u16, name: &str) {
    let idx = class as usize;
    if names.len() <= idx {
        names.resize(idx + 1, String::new());
    }
    names[idx] = name.to_string();
}

impl RoiFilteredDetector {
    /// Create a new ROI-filtered detector wrapping `inner`. All
    /// classes default to [`RoiAnchor::Center`] until
    /// [`with_class_anchor`](Self::with_class_anchor) overrides them.
    pub fn new(inner: Box<dyn UnifiedDetector>, roi: FieldRoi) -> Self {
        Self::with_mask(inner, FieldMask::new(roi))
    }

    /// Wrap `inner` with masks that change during the video. Each
    /// applies from its `start_secs` (the earliest also before it); the
    /// mask switches as the session reports frame times through
    /// [`UnifiedDetector::set_frame_time`]. Until a time is reported
    /// the earliest mask is used. `schedule` must not be empty.
    pub fn scheduled(inner: Box<dyn UnifiedDetector>, schedule: Vec<FieldRoiChange>) -> Self {
        Self::with_mask(inner, FieldMask::scheduled(schedule))
    }

    /// Wrap `inner` with `mask`. A re-labelled outside class is not
    /// named until [`with_outside_class`](Self::with_outside_class)
    /// names it.
    pub fn with_mask(inner: Box<dyn UnifiedDetector>, mask: FieldMask) -> Self {
        Self {
            names: inner.class_names().map(<[String]>::to_vec),
            inner,
            mask,
            active: 0,
        }
    }

    /// Index of the mask currently in effect.
    pub fn active_mask(&self) -> usize {
        self.active
    }

    /// Name a class the mask re-labels detections to. Chainable.
    pub fn with_class_name(mut self, class_id: u16, name: &str) -> Self {
        if let Some(names) = self.names.as_mut() {
            name_class(names, class_id, name);
        }
        self
    }

    /// Override the anchor for a specific class id. Chainable.
    pub fn with_class_anchor(mut self, class_id: u16, anchor: RoiAnchor) -> Self {
        self.mask = self.mask.with_class_anchor(class_id, anchor);
        self
    }

    /// Count points up to `tolerance` outside the outline as inside
    /// (normalized frame units, e.g. `0.01` = 1% of the frame), for a
    /// mask drawn slightly tight. Default 0. Chainable.
    pub fn with_edge_tolerance(mut self, tolerance: f64) -> Self {
        self.mask = self.mask.with_edge_tolerance(tolerance);
        self
    }

    /// Keep `from` detections that fall outside the field but within
    /// `band` around it, re-labelled as class `to` (named `to_name`),
    /// instead of dropping them. Meant for the ball: the tracker can
    /// follow it out of the field without starting a track there.
    /// Chainable.
    pub fn with_outside_class(
        mut self,
        from: u16,
        to: u16,
        to_name: &str,
        band: OutsideBand,
    ) -> Self {
        self.mask = self.mask.with_outside_class(from, to, band);
        if let Some(names) = self.names.as_mut() {
            name_class(names, to, to_name);
        }
        self
    }

    /// Override the default anchor for classes without an explicit
    /// [`with_class_anchor`](Self::with_class_anchor) entry. Chainable.
    pub fn with_default_anchor(mut self, anchor: RoiAnchor) -> Self {
        self.mask = self.mask.with_default_anchor(anchor);
        self
    }
}

impl UnifiedDetector for RoiFilteredDetector {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn detect(
        &mut self,
        camera: CameraId,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let detections = self.inner.detect(camera, frame)?;
        Ok(self.mask.filter(self.active, detections))
    }

    fn class_names(&self) -> Option<&[String]> {
        self.names.as_deref()
    }

    fn set_frame_time(&mut self, secs: f64) {
        let idx = self.mask.index_at(secs);
        if idx != self.active {
            log::info!(
                "Field mask {} of {} in effect from {:.1}s",
                idx + 1,
                self.mask.mask_count(),
                secs
            );
            self.active = idx;
        }
        self.inner.set_frame_time(secs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::FieldRoi;
    use reco_core::detect::detector::{CameraId, Detection};

    fn make_detection(camera: CameraId, cx: f32, cy: f32, w: f32, h: f32) -> Detection {
        make_detection_class(camera, 0, cx, cy, w, h)
    }

    fn make_detection_class(
        camera: CameraId,
        class_id: u16,
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
    ) -> Detection {
        Detection {
            camera,
            class_id,
            confidence: 0.9,
            center_x: cx,
            center_y: cy,
            width: w,
            height: h,
        }
    }

    fn full_roi() -> FieldRoi {
        FieldRoi {
            goals: Vec::new(),
            left: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            right: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        }
    }

    fn small_roi() -> FieldRoi {
        FieldRoi {
            goals: Vec::new(),
            left: vec![[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
            right: vec![[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
        }
    }

    fn filter(dets: Vec<Detection>, roi: &FieldRoi) -> Vec<Detection> {
        filter_by_roi(dets, roi, &Policy::default())
    }

    fn policy(class_id: u16, anchor: RoiAnchor) -> Policy {
        let mut p = Policy::default();
        p.class_anchors.insert(class_id, anchor);
        p
    }

    #[test]
    fn detection_inside_roi_passes() {
        let roi = full_roi();
        let det = make_detection(CameraId::Left, 0.5, 0.4, 0.1, 0.2);
        assert_eq!(filter(vec![det], &roi).len(), 1);
    }

    #[test]
    fn detection_outside_roi_filtered() {
        let roi = small_roi();
        let det = make_detection(CameraId::Left, 0.05, 0.05, 0.1, 0.2);
        assert!(filter(vec![det], &roi).is_empty());
    }

    #[test]
    fn empty_polygon_passes_all() {
        let roi = FieldRoi {
            goals: Vec::new(),
            left: vec![],
            right: vec![],
        };
        let det = make_detection(CameraId::Left, 0.5, 0.5, 0.1, 0.2);
        assert_eq!(filter(vec![det], &roi).len(), 1);
    }

    #[test]
    fn degenerate_polygon_passes_all() {
        let roi = FieldRoi {
            goals: Vec::new(),
            left: vec![[0.0, 0.0], [1.0, 1.0]],
            right: vec![],
        };
        let det = make_detection(CameraId::Left, 0.5, 0.5, 0.1, 0.2);
        assert_eq!(filter(vec![det], &roi).len(), 1);
    }

    #[test]
    fn camera_id_selects_correct_polygon() {
        let roi = FieldRoi {
            goals: Vec::new(),
            left: vec![[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
            right: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        };
        let det_left = make_detection(CameraId::Left, 0.05, 0.05, 0.1, 0.2);
        let det_right = make_detection(CameraId::Right, 0.05, 0.05, 0.1, 0.2);
        assert!(filter(vec![det_left], &roi).is_empty());
        assert_eq!(filter(vec![det_right], &roi).len(), 1);
    }

    #[test]
    fn mixed_detections_filter_correctly() {
        let roi = small_roi();
        let inside = make_detection(CameraId::Left, 0.5, 0.4, 0.1, 0.2);
        let outside = make_detection(CameraId::Left, 0.05, 0.05, 0.1, 0.2);
        let filtered = filter(vec![inside, outside], &roi);
        assert_eq!(filtered.len(), 1);
        assert!((filtered[0].center_x - 0.5).abs() < f32::EPSILON);
    }

    // ── Step 7c: per-class anchor policy ─────────────────────────

    #[test]
    fn center_anchor_passes_ball_whose_feet_fall_outside() {
        // Small ROI [0.2, 0.8]^2. Detection centered in-bounds at
        // (0.5, 0.7), height 0.3 -> feet at y=0.85 outside, center
        // at y=0.7 inside. A ball class with Center anchor passes.
        let roi = small_roi();
        let ball = make_detection_class(CameraId::Left, 0, 0.5, 0.7, 0.1, 0.3);
        assert_eq!(filter(vec![ball], &roi).len(), 1);
    }

    #[test]
    fn bottom_anchor_rejects_player_whose_feet_fall_outside() {
        // Same geometry as above but as a Player (class=1) with
        // Bottom anchor: feet at y=0.85 outside -> rejected.
        let roi = small_roi();
        let player = make_detection_class(CameraId::Left, 1, 0.5, 0.7, 0.1, 0.3);
        let anchors = policy(1, RoiAnchor::Bottom);
        let filtered = filter_by_roi(vec![player], &roi, &anchors);
        assert!(filtered.is_empty());
    }

    #[test]
    fn mixed_classes_respect_per_class_policy() {
        // Same frame: a ball and a player at identical bboxes. With
        // Center default + Bottom for players, ball survives and
        // player gets dropped.
        let roi = small_roi();
        let ball = make_detection_class(CameraId::Left, 0, 0.5, 0.7, 0.1, 0.3);
        let player = make_detection_class(CameraId::Left, 1, 0.5, 0.7, 0.1, 0.3);
        let anchors = policy(1, RoiAnchor::Bottom);
        let filtered = filter_by_roi(vec![ball, player], &roi, &anchors);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].class_id, 0, "only the ball should survive");
    }

    #[test]
    fn with_class_anchor_builder_stores_mapping() {
        // Locks the public-API shape: builder method + lookup via
        // detect() path work together.
        let roi = small_roi();
        let det = make_detection_class(CameraId::Left, 7, 0.5, 0.7, 0.1, 0.3);
        let anchors = policy(7, RoiAnchor::Bottom);
        assert!(filter_by_roi(vec![det], &roi, &anchors).is_empty());
    }

    #[test]
    fn feet_anchor_keeps_far_side_player_with_body_above_the_field() {
        // Far touchline at y=0.2: feet at 0.21 inside, body above it.
        let roi = small_roi();
        let player = make_detection_class(CameraId::Left, 1, 0.5, 0.15, 0.03, 0.12);
        assert!(filter_by_roi(vec![player], &roi, &policy(1, RoiAnchor::Bottom)).is_empty());
        assert_eq!(
            filter_by_roi(vec![player], &roi, &policy(1, RoiAnchor::Feet)).len(),
            1
        );
        // Feet above the touchline: not on the field.
        let off = make_detection_class(CameraId::Left, 1, 0.5, 0.1, 0.03, 0.12);
        assert!(filter_by_roi(vec![off], &roi, &policy(1, RoiAnchor::Feet)).is_empty());
    }

    #[test]
    fn edge_tolerance_admits_points_just_outside() {
        let roi = small_roi();
        let det = make_detection(CameraId::Left, 0.5, 0.195, 0.01, 0.01);
        assert!(filter(vec![det], &roi).is_empty());
        let p = Policy {
            tolerance: 0.01,
            ..Policy::default()
        };
        assert_eq!(filter_by_roi(vec![det], &roi, &p).len(), 1);
    }

    #[test]
    fn outside_ball_is_relabelled_within_the_band_only() {
        let roi = small_roi(); // field [0.2, 0.8]^2
        let p = Policy {
            outside: Some(OutsideRelabel {
                from: 0,
                to: 2,
                band: OutsideBand {
                    above: 0.15,
                    around: 0.05,
                },
            }),
            ..Policy::default()
        };
        let ball = |x: f32, y: f32| make_detection_class(CameraId::Left, 0, x, y, 0.01, 0.01);
        let out = filter_by_roi(
            vec![
                ball(0.5, 0.5),  // inside: stays ball
                ball(0.5, 0.08), // 0.12 above the field: kept as outside
                ball(0.83, 0.5), // 0.03 beside it: kept as outside
                ball(0.5, 0.02), // 0.18 above: dropped
                ball(0.9, 0.5),  // 0.10 beside: dropped
                ball(0.5, 0.9),  // 0.10 below the near line: dropped
            ],
            &roi,
            &p,
        );
        let classes: Vec<u16> = out.iter().map(|d| d.class_id).collect();
        assert_eq!(classes, vec![0, 2, 2]);
        // Players are not re-labelled.
        let player = make_detection_class(CameraId::Left, 1, 0.5, 0.08, 0.01, 0.01);
        assert!(filter_by_roi(vec![player], &roi, &p).is_empty());
    }

    /// No detections; reports the given class names.
    struct Named(Vec<String>);

    impl UnifiedDetector for Named {
        fn name(&self) -> &'static str {
            "named"
        }
        fn detect(
            &mut self,
            _camera: CameraId,
            _frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            Ok(Vec::new())
        }
        fn class_names(&self) -> Option<&[String]> {
            Some(&self.0)
        }
    }

    #[test]
    fn outside_class_is_named() {
        let det = RoiFilteredDetector::new(Box::new(Named(vec!["ball".into()])), full_roi())
            .with_outside_class(0, 2, "ball_outside", OutsideBand::default());
        assert_eq!(det.class_names().unwrap(), ["ball", "", "ball_outside"]);
    }

    /// Returns one fixed detection at the frame center.
    struct Center;

    impl UnifiedDetector for Center {
        fn name(&self) -> &'static str {
            "center"
        }
        fn detect(
            &mut self,
            camera: CameraId,
            _frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            Ok(vec![make_detection(camera, 0.5, 0.5, 0.05, 0.05)])
        }
    }

    #[test]
    fn scheduled_masks_switch_with_frame_time() {
        use reco_core::detect::detector::{ChromaFormat, RawFrame};
        let square = |x0: f64, x1: f64| FieldRoi {
            goals: Vec::new(),
            left: vec![[x0, 0.0], [x1, 0.0], [x1, 1.0], [x0, 1.0]],
            right: Vec::new(),
        };
        // First half: field covers the center. After 1800 s (camera
        // moved) the field is on the left and the center is outside.
        let mut det = RoiFilteredDetector::scheduled(
            Box::new(Center),
            vec![
                FieldRoiChange {
                    start_secs: 1800.0,
                    roi: square(0.0, 0.3),
                },
                FieldRoiChange {
                    start_secs: 0.0,
                    roi: square(0.2, 0.8),
                },
            ],
        );
        let (y, uv) = ([0u8; 4], [0u8; 2]);
        let frame = DetectorFrame::Cpu(RawFrame {
            y: &y,
            chroma: ChromaFormat::Nv12 { uv: &uv },
            width: 2,
            height: 2,
        });
        let count = |d: &mut RoiFilteredDetector| d.detect(CameraId::Left, &frame).unwrap().len();
        assert_eq!(
            count(&mut det),
            1,
            "earliest mask before any time is reported"
        );
        det.set_frame_time(1799.0);
        assert_eq!(count(&mut det), 1);
        det.set_frame_time(1800.0);
        assert_eq!(det.active_mask(), 1);
        assert_eq!(count(&mut det), 0, "second-half mask excludes the center");
        // Seeking back (lookahead / re-export) switches back.
        det.set_frame_time(10.0);
        assert_eq!(count(&mut det), 1);
    }

    #[test]
    fn balls_near_a_marked_hoop_are_kept_as_their_own_class() {
        let roi = FieldRoi {
            left: vec![[0.2, 0.6], [0.9, 0.6], [0.9, 0.9], [0.2, 0.9]],
            right: Vec::new(),
            goals: vec![FieldMark {
                camera: MarkCamera::Left,
                x: 0.3,
                y: 0.3,
            }],
        };
        let circle = HoopCircle::for_aspect(2.0);
        let mask = FieldMask::new(roi.clone())
            .with_outside_class(0, 2, OutsideBand::default())
            .with_hoop_class(0, 3, circle);
        let class = |class: u16, x: f32, y: f32| {
            let mut d = make_detection(CameraId::Left, x, y, 0.02, 0.02);
            d.class_id = class;
            mask.filter(0, vec![d]).first().map(|d| d.class_id)
        };
        assert_eq!(class(0, 0.5, 0.7), Some(0), "in the field");
        assert_eq!(class(0, 0.3, 0.48), Some(2), "the band comes first");
        assert_eq!(class(0, 0.3, 0.15), Some(3), "above the hoop");
        assert_eq!(class(0, 0.39, 0.3), Some(3), "0.18 heights beside it");
        assert_eq!(class(0, 0.45, 0.3), None, "0.3 heights beside it");
        assert_eq!(class(1, 0.3, 0.3), None, "players are not kept");

        let at = |start_secs, roi: &FieldRoi| FieldRoiChange {
            start_secs,
            roi: roi.clone(),
        };
        assert!(HoopAreas::new(vec![at(0.0, &roi.outline())], circle).is_none());
        // The second mask has no hoop.
        let areas = HoopAreas::new(vec![at(60.0, &roi.outline()), at(0.0, &roi)], circle).unwrap();
        assert!(areas.contains(30.0, CameraId::Left, 0.3, 0.2));
        assert!(!areas.contains(30.0, CameraId::Right, 0.3, 0.2));
        assert!(!areas.contains(61.0, CameraId::Left, 0.3, 0.2));
    }
}
