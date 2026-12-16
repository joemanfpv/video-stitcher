//! Editing a field mask in the app: the outline points and the hoop mark
//! of each camera, moved, added and removed by hand.
//!
//! [`MaskDraft`] is the mask being edited; the Slint editor shows it and
//! sends every change here. Points are normalized `[0, 1]` image
//! coordinates, as [`FieldRoi`] keeps them. Distances (which edge a click
//! is near) are measured in image proportions, so `aspect` (width /
//! height) is passed where they matter.
//!
//! Pure logic, no Slint types, so it is unit tested here.

use reco_core::calibration::{FieldMark, FieldRoi, MarkCamera};

/// A click closer than this to the outline (in image heights) inserts a
/// point into the edge instead of adding one at the end.
pub const EDGE_TOLERANCE: f64 = 0.02;

/// Most undo steps kept.
const UNDO_DEPTH: usize = 200;

/// A field mask being edited, with its undo history.
#[derive(Debug, Clone, Default)]
pub struct MaskDraft {
    /// The mask as it is now.
    pub roi: FieldRoi,
    undo: Vec<FieldRoi>,
}

impl MaskDraft {
    /// Start editing `roi` (a copy of the mask in effect, or empty).
    pub fn new(roi: FieldRoi) -> Self {
        Self {
            roi,
            undo: Vec::new(),
        }
    }

    /// The outline points of one camera.
    pub fn points(&self, camera: MarkCamera) -> &[[f64; 2]] {
        match camera {
            MarkCamera::Left => &self.roi.left,
            MarkCamera::Right => &self.roi.right,
        }
    }

    fn points_mut(&mut self, camera: MarkCamera) -> &mut Vec<[f64; 2]> {
        match camera {
            MarkCamera::Left => &mut self.roi.left,
            MarkCamera::Right => &mut self.roi.right,
        }
    }

    /// The hoop marked on one camera's image.
    pub fn hoop(&self, camera: MarkCamera) -> Option<[f64; 2]> {
        self.roi
            .goals
            .iter()
            .rev()
            .find(|g| g.camera == camera)
            .map(|g| [g.x, g.y])
    }

    /// Keep the mask as it is now for [`undo`](Self::undo). Called before
    /// every change; a drag calls it once, when it starts.
    pub fn checkpoint(&mut self) {
        if self.undo.last() != Some(&self.roi) {
            self.undo.push(self.roi.clone());
            if self.undo.len() > UNDO_DEPTH {
                self.undo.remove(0);
            }
        }
    }

    /// Whether there is a change to undo.
    pub fn can_undo(&self) -> bool {
        self.undo.iter().any(|r| *r != self.roi)
    }

    /// Go back one change. Returns false when there is none.
    pub fn undo(&mut self) -> bool {
        while let Some(prev) = self.undo.pop() {
            if prev != self.roi {
                self.roi = prev;
                return true;
            }
        }
        false
    }

    /// Add a point where the user clicked: into the outline's edge when
    /// the click is near one, else after the last point. Returns its index.
    pub fn add_point(&mut self, camera: MarkCamera, x: f64, y: f64, aspect: f64) -> usize {
        self.checkpoint();
        let p = [clamp01(x), clamp01(y)];
        let points = self.points_mut(camera);
        let index = match nearest_edge(points, p, aspect) {
            Some((edge, dist)) if dist <= EDGE_TOLERANCE => edge + 1,
            _ => points.len(),
        };
        points.insert(index, p);
        index
    }

    /// Move point `index` to `(x, y)` (kept inside the image).
    pub fn move_point(&mut self, camera: MarkCamera, index: usize, x: f64, y: f64) -> bool {
        match self.points_mut(camera).get_mut(index) {
            Some(p) => {
                *p = [clamp01(x), clamp01(y)];
                true
            }
            None => false,
        }
    }

    /// Remove point `index`.
    pub fn remove_point(&mut self, camera: MarkCamera, index: usize) -> bool {
        if index >= self.points(camera).len() {
            return false;
        }
        self.checkpoint();
        self.points_mut(camera).remove(index);
        true
    }

    /// Remove every outline point of one camera.
    pub fn clear_outline(&mut self, camera: MarkCamera) {
        if !self.points(camera).is_empty() {
            self.checkpoint();
            self.points_mut(camera).clear();
        }
    }

    /// Put the camera's hoop mark at `(x, y)`; there is one per camera.
    pub fn set_hoop(&mut self, camera: MarkCamera, x: f64, y: f64) {
        self.roi.goals.retain(|g| g.camera != camera);
        self.roi.goals.push(FieldMark {
            camera,
            x: clamp01(x),
            y: clamp01(y),
        });
    }

    /// Remove the camera's hoop mark.
    pub fn remove_hoop(&mut self, camera: MarkCamera) -> bool {
        if self.hoop(camera).is_none() {
            return false;
        }
        self.checkpoint();
        self.roi.goals.retain(|g| g.camera != camera);
        true
    }

    /// Why the mask can't be saved as it is, in words, or `None`.
    pub fn problem(&self) -> Option<String> {
        let few = |n: usize| (1..3).contains(&n);
        match (self.roi.left.len(), self.roi.right.len()) {
            (0, 0) => Some("Outline the court on at least one camera.".into()),
            (l, _) if few(l) => Some("The left outline needs at least 3 points.".into()),
            (_, r) if few(r) => Some("The right outline needs at least 3 points.".into()),
            _ => None,
        }
    }
}

fn clamp01(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// The outline edge closest to `p`: its start index and the distance in
/// image heights. The closing edge (last to first point) counts once
/// there are three points.
fn nearest_edge(points: &[[f64; 2]], p: [f64; 2], aspect: f64) -> Option<(usize, f64)> {
    let n = points.len();
    if n < 2 {
        return None;
    }
    let edges = if n >= 3 { n } else { n - 1 };
    let scale = |q: [f64; 2]| [q[0] * aspect, q[1]];
    let p = scale(p);
    (0..edges)
        .map(|i| {
            let a = scale(points[i]);
            let b = scale(points[(i + 1) % n]);
            (i, segment_distance(p, a, b))
        })
        .min_by(|x, y| x.1.total_cmp(&y.1))
}

fn segment_distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (cx, cy) = (a[0] + t * dx, a[1] + t * dy);
    ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()
}

/// SVG path commands for an outline drawn in a `1000 * aspect` by `1000`
/// box, closed once it has three points.
pub fn path_commands(points: &[[f64; 2]], aspect: f64) -> String {
    let mut out = String::new();
    for (i, p) in points.iter().enumerate() {
        let cmd = if i == 0 { 'M' } else { 'L' };
        out.push_str(&format!(
            "{cmd} {:.1} {:.1} ",
            p[0] * 1000.0 * aspect,
            p[1] * 1000.0
        ));
    }
    if points.len() >= 3 {
        out.push('Z');
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: MarkCamera = MarkCamera::Left;

    fn square() -> MaskDraft {
        MaskDraft::new(FieldRoi {
            left: vec![[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
            ..Default::default()
        })
    }

    #[test]
    fn a_click_on_an_edge_inserts_a_point_there() {
        let mut d = square();
        assert_eq!(d.add_point(L, 0.5, 0.205, 1.0), 1);
        assert_eq!(d.points(L)[1], [0.5, 0.205]);
        // The closing edge, last point back to the first.
        assert_eq!(d.add_point(L, 0.2, 0.5, 1.0), 5);
        assert_eq!(d.points(L).len(), 6);
    }

    #[test]
    fn a_click_away_from_the_outline_adds_a_point_at_the_end() {
        let mut d = square();
        assert_eq!(d.add_point(L, 0.5, 0.5, 1.0), 4);
        let mut empty = MaskDraft::default();
        assert_eq!(empty.add_point(L, 0.1, 0.1, 1.0), 0);
        assert_eq!(empty.add_point(L, 0.9, 0.1, 1.0), 1);
    }

    #[test]
    fn edge_distance_uses_the_image_shape() {
        // On a wide image a horizontal offset counts for more.
        let mut d = MaskDraft::new(FieldRoi {
            left: vec![[0.5, 0.1], [0.5, 0.9], [0.9, 0.9]],
            ..Default::default()
        });
        assert_eq!(d.add_point(L, 0.51, 0.5, 1.0), 1);
        let mut wide = d.clone();
        wide.undo();
        assert_eq!(wide.add_point(L, 0.51, 0.5, 4.0), 3);
    }

    #[test]
    fn moves_stay_inside_the_image_and_undo_restores() {
        let mut d = square();
        d.checkpoint();
        assert!(d.move_point(L, 0, -0.3, 1.4));
        assert!(d.move_point(L, 0, 0.1, 1.2));
        assert_eq!(d.points(L)[0], [0.1, 1.0]);
        assert!(d.undo());
        assert_eq!(d.points(L)[0], [0.2, 0.2]);
        assert!(!d.undo());
        assert!(!d.move_point(L, 9, 0.5, 0.5));
    }

    #[test]
    fn one_hoop_per_camera() {
        let mut d = square();
        d.set_hoop(L, 0.3, 0.3);
        d.set_hoop(L, 0.4, 0.3);
        d.set_hoop(MarkCamera::Right, 0.6, 0.2);
        assert_eq!(d.roi.goals.len(), 2);
        assert_eq!(d.hoop(L), Some([0.4, 0.3]));
        assert!(d.remove_hoop(L));
        assert_eq!(d.hoop(L), None);
        assert!(!d.remove_hoop(L));
        assert!(d.undo());
        assert_eq!(d.hoop(L), Some([0.4, 0.3]));
    }

    #[test]
    fn a_mask_needs_a_real_outline() {
        let mut d = MaskDraft::default();
        assert!(d.problem().is_some());
        d.add_point(L, 0.1, 0.1, 1.0);
        d.add_point(L, 0.9, 0.1, 1.0);
        assert!(d.problem().unwrap().contains("left"));
        d.add_point(L, 0.5, 0.9, 1.0);
        assert_eq!(d.problem(), None);
        d.remove_point(L, 0);
        assert!(d.problem().is_some());
        d.clear_outline(L);
        assert!(d.points(L).is_empty());
    }

    #[test]
    fn outline_path_closes_at_three_points() {
        assert_eq!(
            path_commands(&[[0.0, 0.0], [0.5, 1.0]], 2.0),
            "M 0.0 0.0 L 1000.0 1000.0"
        );
        assert!(path_commands(&[[0.0, 0.0], [0.5, 1.0], [0.1, 0.5]], 1.0).ends_with('Z'));
        assert_eq!(path_commands(&[], 1.0), "");
    }
}
