//! Cut list for the export timeline: parts of the clip to drop.
//!
//! The timeline draws cuts as red ranges; the export keeps the in/out
//! window minus the cuts (see [`CutList::keep_ranges`]), which becomes the
//! keep-segments list of the `StitchJob`. Every edit goes through this
//! type so the list stays sorted, non-overlapping, inside the clip, and
//! at least one frame long. Pure logic, no Slint types, so it is unit
//! tested here and the UI glue in `main.rs` stays thin.

/// What the pointer is over, from [`CutList::hit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutHit {
    /// The start edge of cut `index`.
    StartEdge(usize),
    /// The end edge of cut `index`.
    EndEdge(usize),
    /// Inside cut `index`, away from its edges.
    Body(usize),
}

impl CutHit {
    /// Encode for Slint as `index * 4 + kind` (kind 0 = start edge,
    /// 1 = end edge, 2 = body). Slint decodes with `floor(code / 4)`.
    pub fn encode(hit: Option<CutHit>) -> i32 {
        match hit {
            None => -1,
            Some(CutHit::StartEdge(i)) => i as i32 * 4,
            Some(CutHit::EndEdge(i)) => i as i32 * 4 + 1,
            Some(CutHit::Body(i)) => i as i32 * 4 + 2,
        }
    }
}

/// Sorted, non-overlapping list of `(start, end)` cuts in seconds.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CutList {
    cuts: Vec<(f32, f32)>,
}

impl CutList {
    /// The cuts, sorted by start.
    pub fn as_slice(&self) -> &[(f32, f32)] {
        &self.cuts
    }

    /// Number of cuts.
    pub fn len(&self) -> usize {
        self.cuts.len()
    }

    /// True when there are no cuts.
    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty()
    }

    /// Remove every cut.
    pub fn clear(&mut self) {
        self.cuts.clear();
    }

    /// Add a cut between `a` and `b` (either order), clamped to
    /// `[0, duration]`. A cut that overlaps or touches existing cuts is
    /// merged with them. Returns the index of the resulting cut, or `None`
    /// when the clamped cut is shorter than `min_len`.
    pub fn add(&mut self, a: f32, b: f32, duration: f32, min_len: f32) -> Option<usize> {
        if !a.is_finite() || !b.is_finite() || duration <= 0.0 {
            return None;
        }
        let mut start = a.min(b).clamp(0.0, duration);
        let mut end = a.max(b).clamp(0.0, duration);
        if end - start < min_len {
            return None;
        }
        // Absorb every cut that overlaps or touches [start, end].
        self.cuts.retain(|&(s, e)| {
            if s <= end && e >= start {
                start = start.min(s);
                end = end.max(e);
                false
            } else {
                true
            }
        });
        let index = self.cuts.partition_point(|&(s, _)| s < start);
        self.cuts.insert(index, (start, end));
        Some(index)
    }

    /// Move the start (`edge == 0`) or end (`edge == 1`) of cut `index` to
    /// `t`. The edge is clamped so the cut stays at least `min_len` long,
    /// inside `[0, duration]`, and does not cross its neighbours, so cut
    /// indices never change during a drag. Returns the new edge time.
    pub fn move_edge(
        &mut self,
        index: usize,
        edge: u8,
        t: f32,
        duration: f32,
        min_len: f32,
    ) -> Option<f32> {
        if !t.is_finite() {
            return None;
        }
        let prev_end = index
            .checked_sub(1)
            .and_then(|i| self.cuts.get(i))
            .map_or(0.0, |c| c.1);
        let next_start = self.cuts.get(index + 1).map_or(duration, |c| c.0);
        let cut = self.cuts.get_mut(index)?;
        match edge {
            0 => {
                let hi = (cut.1 - min_len).max(prev_end);
                cut.0 = t.clamp(prev_end, hi);
                Some(cut.0)
            }
            1 => {
                let lo = (cut.0 + min_len).min(next_start);
                cut.1 = t.clamp(lo, next_start);
                Some(cut.1)
            }
            _ => None,
        }
    }

    /// Remove cut `index`. Returns false when there is no such cut.
    pub fn remove(&mut self, index: usize) -> bool {
        if index < self.cuts.len() {
            self.cuts.remove(index);
            true
        } else {
            false
        }
    }

    /// Remove the cuts that still are the `made` ones: both edges where a
    /// made cut put them. Made cuts that touched were merged, so the two
    /// edges may come from different made cuts. Cuts changed since stay.
    /// Returns how many were removed.
    pub fn remove_unchanged(&mut self, made: &[(f32, f32)]) -> usize {
        const SAME: f32 = 0.05;
        let before = self.cuts.len();
        self.cuts.retain(|&(s, e)| {
            !(made.iter().any(|m| (m.0 - s).abs() < SAME)
                && made.iter().any(|m| (m.1 - e).abs() < SAME))
        });
        before - self.cuts.len()
    }

    /// Remove every cut that overlaps a `made` one, also when it was
    /// changed or merged with another cut since. Returns how many were
    /// removed.
    pub fn remove_overlapping(&mut self, made: &[(f32, f32)]) -> usize {
        let before = self.cuts.len();
        self.cuts
            .retain(|&(s, e)| !made.iter().any(|m| s < m.1 && e > m.0));
        before - self.cuts.len()
    }

    /// What is at time `t`: an edge within `tolerance` seconds (the closer
    /// edge wins), otherwise the body of a cut containing `t`.
    pub fn hit(&self, t: f32, tolerance: f32) -> Option<CutHit> {
        let mut best: Option<(f32, CutHit)> = None;
        for (i, &(s, e)) in self.cuts.iter().enumerate() {
            for (dist, hit) in [
                ((t - s).abs(), CutHit::StartEdge(i)),
                ((t - e).abs(), CutHit::EndEdge(i)),
            ] {
                if dist <= tolerance && best.is_none_or(|(d, _)| dist < d) {
                    best = Some((dist, hit));
                }
            }
        }
        if let Some((_, hit)) = best {
            return Some(hit);
        }
        self.containing(t).map(CutHit::Body)
    }

    /// Index of the cut with `start <= t < end`.
    pub fn containing(&self, t: f32) -> Option<usize> {
        self.cuts.iter().position(|&(s, e)| t >= s && t < e)
    }

    /// The window `[start, end]` minus the cuts, as `(start, end)` ranges.
    pub fn keep_ranges(&self, start: f32, end: f32) -> Vec<(f32, f32)> {
        let mut out = Vec::new();
        let mut cursor = start;
        for &(s, e) in &self.cuts {
            if e <= cursor {
                continue;
            }
            if s >= end {
                break;
            }
            if s > cursor {
                out.push((cursor, s));
            }
            cursor = cursor.max(e);
        }
        if cursor < end {
            out.push((cursor, end));
        }
        out
    }

    /// Seconds kept by [`keep_ranges`](Self::keep_ranges).
    pub fn kept_secs(&self, start: f32, end: f32) -> f32 {
        self.keep_ranges(start, end)
            .iter()
            .map(|(s, e)| e - s)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: f32 = 1.0 / 30.0;

    fn list(cuts: &[(f32, f32)]) -> CutList {
        let mut l = CutList::default();
        for &(a, b) in cuts {
            l.add(a, b, 100.0, FRAME);
        }
        l
    }

    #[test]
    fn add_sorts_clamps_and_rejects_tiny_cuts() {
        let mut l = CutList::default();
        assert_eq!(l.add(50.0, 40.0, 100.0, FRAME), Some(0)); // reversed order
        assert_eq!(l.add(10.0, 20.0, 100.0, FRAME), Some(0)); // sorts before
        assert_eq!(l.add(90.0, 120.0, 100.0, FRAME), Some(2)); // clamped to duration
        assert_eq!(l.as_slice(), &[(10.0, 20.0), (40.0, 50.0), (90.0, 100.0)]);
        assert_eq!(l.add(60.0, 60.01, 100.0, FRAME), None);
        assert_eq!(l.len(), 3);
    }

    #[test]
    fn add_merges_overlapping_and_touching_cuts() {
        let mut l = list(&[(10.0, 20.0), (30.0, 40.0), (60.0, 70.0)]);
        assert_eq!(l.add(15.0, 30.0, 100.0, FRAME), Some(0));
        assert_eq!(l.as_slice(), &[(10.0, 40.0), (60.0, 70.0)]);
    }

    #[test]
    fn unchanged_made_cuts_go_and_changed_ones_stay() {
        let made = [(10.0, 20.0), (20.0, 25.0), (40.0, 50.0), (60.0, 70.0)];
        let mut l = list(&made); // the first two touch: merged
        l.move_edge(1, 1, 55.0, 100.0, FRAME);
        l.add(80.0, 90.0, 100.0, FRAME);
        assert_eq!(l.remove_unchanged(&made), 2);
        assert_eq!(l.as_slice(), &[(40.0, 55.0), (80.0, 90.0)]);
    }

    #[test]
    fn removing_made_cuts_takes_changed_and_merged_ones() {
        let made = [(10.0, 20.0), (40.0, 50.0), (60.0, 70.0)];
        let mut l = list(&made);
        l.move_edge(0, 0, 12.0, 100.0, FRAME);
        l.add(45.0, 55.0, 100.0, FRAME);
        l.add(70.5, 90.0, 100.0, FRAME); // made by hand, next to a made one
        assert_eq!(l.remove_overlapping(&made), 3);
        assert_eq!(l.as_slice(), &[(70.5, 90.0)]);
    }

    #[test]
    fn move_edge_stays_between_neighbours() {
        let mut l = list(&[(10.0, 20.0), (30.0, 40.0)]);
        // End of cut 0 can't pass the start of cut 1.
        assert_eq!(l.move_edge(0, 1, 35.0, 100.0, FRAME), Some(30.0));
        // Start of cut 1 can't pass the end of cut 0 (now 30).
        assert_eq!(l.move_edge(1, 0, 5.0, 100.0, FRAME), Some(30.0));
        // A cut keeps at least one frame.
        let start = l.move_edge(1, 0, 45.0, 100.0, FRAME).unwrap();
        assert!((start - (40.0 - FRAME)).abs() < 1e-4);
        // Bounds and bad input.
        assert_eq!(l.move_edge(0, 0, -5.0, 100.0, FRAME), Some(0.0));
        assert_eq!(l.move_edge(5, 0, 1.0, 100.0, FRAME), None);
        assert_eq!(l.move_edge(0, 2, 1.0, 100.0, FRAME), None);
    }

    #[test]
    fn hit_prefers_the_closest_edge_then_the_body() {
        let l = list(&[(10.0, 20.0), (20.5, 30.0)]);
        assert_eq!(l.hit(10.1, 0.3), Some(CutHit::StartEdge(0)));
        assert_eq!(l.hit(20.1, 0.3), Some(CutHit::EndEdge(0)));
        assert_eq!(l.hit(20.4, 0.3), Some(CutHit::StartEdge(1)));
        assert_eq!(l.hit(15.0, 0.3), Some(CutHit::Body(0)));
        assert_eq!(l.hit(50.0, 0.3), None);
        assert_eq!(CutHit::encode(l.hit(15.0, 0.3)), 2);
        assert_eq!(CutHit::encode(l.hit(20.4, 0.3)), 4);
        assert_eq!(CutHit::encode(None), -1);
    }

    #[test]
    fn keep_ranges_subtract_cuts_from_the_window() {
        let l = list(&[(10.0, 20.0), (30.0, 40.0), (90.0, 95.0)]);
        assert_eq!(
            l.keep_ranges(0.0, 100.0),
            vec![(0.0, 10.0), (20.0, 30.0), (40.0, 90.0), (95.0, 100.0)]
        );
        // Cuts partly outside the window are clipped by it.
        assert_eq!(l.keep_ranges(15.0, 35.0), vec![(20.0, 30.0)]);
        assert_eq!(l.kept_secs(15.0, 35.0), 10.0);
        // Window entirely inside a cut keeps nothing.
        assert!(l.keep_ranges(12.0, 18.0).is_empty());
        // No cuts: the whole window.
        assert_eq!(CutList::default().keep_ranges(5.0, 8.0), vec![(5.0, 8.0)]);
    }

    #[test]
    fn remove_and_containing() {
        let mut l = list(&[(10.0, 20.0), (30.0, 40.0)]);
        assert_eq!(l.containing(35.0), Some(1));
        assert_eq!(l.containing(20.0), None);
        assert!(l.remove(0));
        assert!(!l.remove(5));
        assert_eq!(l.as_slice(), &[(30.0, 40.0)]);
        l.clear();
        assert!(l.is_empty());
    }
}
