//! Temporal sync between the two cameras, per recording.
//!
//! A match is often several recordings: the cameras are stopped and
//! restarted (half-time, a battery swap), and each restart starts the two
//! cameras at slightly different moments. One sync offset for the whole
//! match then leaves the later recordings out of sync.
//!
//! A [`SyncPlan`] holds the offset in effect from each point of the left
//! camera's input on. Offsets use the calibration's convention: the
//! right input's frame `left + offset` pairs with the left input's frame
//! `left` (positive: the right camera started first, so right frames are
//! skipped; negative: left frames are skipped). Frame numbers count
//! decoded frames across all files of an input (chained segments).
//!
//! When the offset rises at a change, right frames are skipped; when it
//! falls, left frames are skipped. Either way the frames in between are
//! dropped once, which is unnoticeable at a restart (usually a cut).
//! [`SyncCursor`] walks a plan for a decode loop; [`SyncPlan::cursor_at`]
//! finds where each camera's input stands at a point of the stitched
//! timeline (for seeking).

use serde::{Deserialize, Serialize};

/// The offset in effect from left input frame `left_frame` on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncPoint {
    /// First left input frame (counted across chained files) this offset
    /// applies to.
    pub left_frame: u64,
    /// Right frame minus left frame for the frames paired from here on.
    pub offset: i64,
}

/// Errors building a [`SyncPlan`].
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SyncPlanError {
    /// Two changes at the same left frame.
    #[error("two sync changes at left frame {0}")]
    Duplicate(u64),
    /// An offset is out of the realistic range.
    #[error("sync offset {0} frames is out of range (at most {max} either way)", max = crate::calibration::MAX_SYNC_OFFSET_FRAMES)]
    OutOfRange(i64),
}

/// Sync offsets over a match: a base offset from the start and changes
/// at later points of the left input (see the [module docs](self)).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncPlan {
    /// Sorted by `left_frame`; the first is at frame 0.
    points: Vec<SyncPoint>,
}

impl Default for SyncPlan {
    fn default() -> Self {
        Self::constant(0)
    }
}

impl From<i64> for SyncPlan {
    fn from(offset: i64) -> Self {
        Self::constant(offset)
    }
}

impl SyncPlan {
    /// One offset for the whole match.
    pub fn constant(offset: i64) -> Self {
        Self {
            points: vec![SyncPoint {
                left_frame: 0,
                offset,
            }],
        }
    }

    /// `base` from the start, then each `(left_frame, offset)` change.
    /// A change at frame 0 replaces `base`; changes that keep the offset
    /// in effect are dropped.
    pub fn new(
        base: i64,
        changes: impl IntoIterator<Item = (u64, i64)>,
    ) -> Result<Self, SyncPlanError> {
        let max = crate::calibration::MAX_SYNC_OFFSET_FRAMES;
        let mut changes: Vec<(u64, i64)> = changes.into_iter().collect();
        changes.sort_by_key(|c| c.0);
        for w in changes.windows(2) {
            if w[0].0 == w[1].0 {
                return Err(SyncPlanError::Duplicate(w[0].0));
            }
        }
        let mut points = vec![SyncPoint {
            left_frame: 0,
            offset: base,
        }];
        for (left_frame, offset) in changes {
            if left_frame == 0 {
                points[0].offset = offset;
            } else if points.last().is_some_and(|p| p.offset != offset) {
                points.push(SyncPoint { left_frame, offset });
            }
        }
        if let Some(p) = points.iter().find(|p| p.offset.abs() > max) {
            return Err(SyncPlanError::OutOfRange(p.offset));
        }
        Ok(Self { points })
    }

    /// The offset at the start.
    pub fn base(&self) -> i64 {
        self.points[0].offset
    }

    /// True when the offset never changes.
    pub fn is_constant(&self) -> bool {
        self.points.len() == 1
    }

    /// Every point, the first at frame 0.
    pub fn points(&self) -> &[SyncPoint] {
        &self.points
    }

    /// The offset in effect at left input frame `left_frame`.
    pub fn offset_at(&self, left_frame: u64) -> i64 {
        let i = self.points.partition_point(|p| p.left_frame <= left_frame);
        self.points[i.saturating_sub(1)].offset
    }

    /// A cursor at the start of both inputs.
    pub fn cursor(&self) -> SyncCursor {
        SyncCursor {
            plan: self.clone(),
            left: 0,
            right: 0,
        }
    }

    /// The cursor after `timeline_frame` stitched frames have been paired
    /// from the start: where to seek each input to resume there.
    pub fn cursor_at(&self, timeline_frame: u64) -> SyncCursor {
        let mut c = self.cursor();
        if self.is_constant() {
            let (l, r) = c.skips();
            c.left = l + timeline_frame;
            c.right = r + timeline_frame;
            return c;
        }
        // Walk change to change: between changes both inputs advance
        // together.
        let mut left_to_go = timeline_frame;
        loop {
            let (l, r) = c.skips();
            c.skipped(l, r);
            let next = self
                .points
                .iter()
                .find(|p| p.left_frame > c.left)
                .map(|p| p.left_frame);
            let run = next.map_or(left_to_go, |n| (n - c.left).min(left_to_go));
            c.left += run;
            c.right += run;
            left_to_go -= run;
            if left_to_go == 0 {
                return c;
            }
        }
    }
}

/// Where a decode loop stands in each input while it pairs frames by a
/// [`SyncPlan`]. Before each pair, drop [`skips`](Self::skips) frames
/// from each input, then call [`paired`](Self::paired).
#[derive(Debug, Clone)]
pub struct SyncCursor {
    plan: SyncPlan,
    left: u64,
    right: u64,
}

impl SyncCursor {
    /// Next frame of each input (frames counted across chained files).
    pub fn positions(&self) -> (u64, u64) {
        (self.left, self.right)
    }

    /// `(left, right)` frames to drop before the next pair. At most one
    /// is nonzero.
    pub fn skips(&self) -> (u64, u64) {
        let offset = self.plan.offset_at(self.left);
        let target = self.left as i64 + offset;
        let right = self.right as i64;
        if right < target {
            return (0, (target - right) as u64);
        }
        if right == target {
            return (0, 0);
        }
        // The right input is ahead: drop left frames until the left
        // catches up with the offset in effect where it lands.
        let mut left = self.left;
        loop {
            let need = right - (left as i64 + self.plan.offset_at(left));
            if need <= 0 {
                return (left - self.left, 0);
            }
            let next = self
                .plan
                .points
                .iter()
                .find(|p| p.left_frame > left)
                .map(|p| p.left_frame);
            let step = next.map_or(need as u64, |n| (need as u64).min(n - left));
            left += step;
        }
    }

    /// Record that `left` and `right` frames were dropped.
    pub fn skipped(&mut self, left: u64, right: u64) {
        self.left += left;
        self.right += right;
    }

    /// Record one paired frame.
    pub fn paired(&mut self) {
        self.left += 1;
        self.right += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pair `n` frames, returning the (left, right) input frames paired.
    fn run(plan: &SyncPlan, n: usize) -> Vec<(u64, u64)> {
        let mut c = plan.cursor();
        let mut out = Vec::new();
        for _ in 0..n {
            let (l, r) = c.skips();
            c.skipped(l, r);
            out.push(c.positions());
            c.paired();
        }
        out
    }

    #[test]
    fn constant_offsets_skip_the_early_camera_once() {
        assert_eq!(run(&SyncPlan::constant(3), 2), vec![(0, 3), (1, 4)]);
        assert_eq!(run(&SyncPlan::constant(-2), 2), vec![(2, 0), (3, 1)]);
        assert_eq!(run(&SyncPlan::constant(0), 1), vec![(0, 0)]);
    }

    #[test]
    fn a_rising_offset_skips_right_frames_at_the_change() {
        let plan = SyncPlan::new(0, [(5, 3)]).unwrap();
        let pairs = run(&plan, 8);
        assert_eq!(&pairs[..5], &[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]);
        assert_eq!(&pairs[5..], &[(5, 8), (6, 9), (7, 10)]);
    }

    #[test]
    fn a_falling_offset_skips_left_frames_at_the_change() {
        let plan = SyncPlan::new(2, [(5, -1)]).unwrap();
        let pairs = run(&plan, 7);
        assert_eq!(&pairs[..5], &[(0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]);
        // Right is at 7; left must reach 8 for 8 - 1 = 7.
        assert_eq!(&pairs[5..], &[(8, 7), (9, 8)]);
    }

    #[test]
    fn cursor_at_matches_pairing_from_the_start() {
        let plans = [
            SyncPlan::constant(4),
            SyncPlan::constant(-4),
            SyncPlan::new(1, [(10, 5), (20, -3), (21, 0)]).unwrap(),
            SyncPlan::new(-2, [(3, 2), (12, -6)]).unwrap(),
        ];
        for plan in &plans {
            let pairs = run(plan, 40);
            for (t, want) in pairs.iter().enumerate() {
                let mut c = plan.cursor_at(t as u64);
                let (l, r) = c.skips();
                c.skipped(l, r);
                assert_eq!(c.positions(), *want, "{plan:?} at {t}");
            }
        }
    }

    #[test]
    fn plans_drop_redundant_changes_and_reject_bad_ones() {
        let plan = SyncPlan::new(2, [(100, 1), (200, 5), (0, 1)]).unwrap();
        assert_eq!(plan.base(), 1);
        assert_eq!(plan.points().len(), 2);
        assert_eq!(plan.offset_at(199), 1);
        assert_eq!(plan.offset_at(200), 5);
        assert_eq!(
            SyncPlan::new(0, [(5, 1), (5, 2)]),
            Err(SyncPlanError::Duplicate(5))
        );
        assert!(matches!(
            SyncPlan::new(0, [(5, i64::MAX)]),
            Err(SyncPlanError::OutOfRange(_))
        ));
    }
}
