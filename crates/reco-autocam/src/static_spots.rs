//! Static-spot suppression: drops detections that sit at the same
//! place in the camera frame for a long time.
//!
//! The cameras do not move during a match, so a "ball" detected at one
//! spot for 20 s or more is almost always something that only looks
//! like one: a cone, a spare ball by the sideline, a light, a logo.
//! [`StaticSpotFilter`] remembers where each watched class has been
//! detected and, once a spot has been seen continuously for
//! [`StaticSpotConfig::min_secs`], drops further detections there.
//!
//! It uses only the detections' positions, with no image work, so it
//! costs next to nothing. A real ball that rests longer (a long
//! stoppage) is dropped too until it moves: the moved detection no
//! longer matches the spot and passes again at once. Players are not
//! meant to be watched; a goalkeeper standing still is real.
//!
//! Time comes from the frame times the session reports through
//! [`UnifiedDetector::set_frame_time`], so it follows the video, not
//! the speed of the export. Sources that report no frame time (live
//! cameras) use the wall clock instead, which matches the video there.

use std::time::Instant;

use reco_core::detect::detector::{
    CameraId, Detection, DetectorError, DetectorFrame, UnifiedDetector,
};

/// Default time a spot must be seen before it is ignored, seconds.
pub const DEFAULT_STATIC_SPOT_SECS: f64 = 20.0;

/// Tuning for [`StaticSpotFilter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSpotConfig {
    /// A spot seen continuously this long (seconds) is ignored.
    pub min_secs: f64,
    /// A spot not seen for this long (seconds) is forgotten, so its
    /// time starts again if something appears there later.
    pub forget_secs: f64,
    /// Detections within this distance (normalized frame units, or half
    /// the box size if larger) count as the same spot.
    pub radius: f64,
    /// Minimum number of detections at a spot before it can be ignored,
    /// so a moving ball that happens to cross one place a few times
    /// does not create a spot.
    pub min_hits: u32,
}

impl Default for StaticSpotConfig {
    fn default() -> Self {
        Self {
            min_secs: DEFAULT_STATIC_SPOT_SECS,
            forget_secs: 10.0,
            radius: 0.006,
            min_hits: 8,
        }
    }
}

/// Most spots remembered at once; the longest-unseen one goes first.
const MAX_SPOTS: usize = 512;

/// A place where a watched class keeps being detected.
#[derive(Debug, Clone)]
struct Spot {
    camera: CameraId,
    x: f64,
    y: f64,
    first_secs: f64,
    last_secs: f64,
    hits: u32,
    /// Already logged as ignored.
    reported: bool,
}

/// An [`UnifiedDetector`] decorator that drops detections of the
/// watched classes at spots where they have stayed for a long time.
/// See the [module docs](self).
pub struct StaticSpotFilter {
    inner: Box<dyn UnifiedDetector>,
    classes: Vec<u16>,
    config: StaticSpotConfig,
    spots: Vec<Spot>,
    /// Latest frame time reported by the session.
    frame_secs: Option<f64>,
    /// Wall-clock fallback when no frame time is reported.
    started: Instant,
}

impl StaticSpotFilter {
    /// Wrap `inner`, watching detections of `classes`.
    pub fn new(inner: Box<dyn UnifiedDetector>, classes: &[u16], config: StaticSpotConfig) -> Self {
        Self {
            inner,
            classes: classes.to_vec(),
            config,
            spots: Vec::new(),
            frame_secs: None,
            started: Instant::now(),
        }
    }

    fn now(&self) -> f64 {
        self.frame_secs
            .unwrap_or_else(|| self.started.elapsed().as_secs_f64())
    }

    /// Record `detections` at time `now` and drop those at static spots.
    fn filter(&mut self, detections: Vec<Detection>, now: f64) -> Vec<Detection> {
        let cfg = self.config;
        self.spots.retain(|s| now - s.last_secs <= cfg.forget_secs);
        detections
            .into_iter()
            .filter(|d| {
                if !self.classes.contains(&d.class_id) {
                    return true;
                }
                let (x, y) = (d.center_x as f64, d.center_y as f64);
                let radius = cfg.radius.max(0.5 * d.width.max(d.height) as f64);
                let nearest = self
                    .spots
                    .iter_mut()
                    .filter(|s| s.camera == d.camera)
                    .map(|s| {
                        let dist = ((s.x - x).powi(2) + (s.y - y).powi(2)).sqrt();
                        (dist, s)
                    })
                    .filter(|(dist, _)| *dist <= radius)
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                match nearest {
                    Some((_, spot)) => {
                        // Follow slow drift (wind on a flag, compression).
                        spot.x = 0.9 * spot.x + 0.1 * x;
                        spot.y = 0.9 * spot.y + 0.1 * y;
                        spot.last_secs = now;
                        spot.hits = spot.hits.saturating_add(1);
                        let is_static =
                            now - spot.first_secs >= cfg.min_secs && spot.hits >= cfg.min_hits;
                        if is_static && !spot.reported {
                            spot.reported = true;
                            log::info!(
                                "Ignoring a static detection (class {}) at ({:.3}, {:.3}) on \
                                 the {:?} camera: there since {:.1}s",
                                d.class_id,
                                spot.x,
                                spot.y,
                                d.camera,
                                spot.first_secs
                            );
                        }
                        !is_static
                    }
                    None => {
                        if self.spots.len() >= MAX_SPOTS
                            && let Some(oldest) = self
                                .spots
                                .iter()
                                .enumerate()
                                .min_by(|a, b| a.1.last_secs.total_cmp(&b.1.last_secs))
                                .map(|(i, _)| i)
                        {
                            self.spots.swap_remove(oldest);
                        }
                        self.spots.push(Spot {
                            camera: d.camera,
                            x,
                            y,
                            first_secs: now,
                            last_secs: now,
                            hits: 1,
                            reported: false,
                        });
                        true
                    }
                }
            })
            .collect()
    }
}

impl UnifiedDetector for StaticSpotFilter {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn detect(
        &mut self,
        camera: CameraId,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let detections = self.inner.detect(camera, frame)?;
        let now = self.now();
        Ok(self.filter(detections, now))
    }

    fn class_names(&self) -> Option<&[String]> {
        self.inner.class_names()
    }

    fn set_frame_time(&mut self, secs: f64) {
        // A jump back (re-export, seek) invalidates what was seen.
        if self.frame_secs.is_some_and(|prev| secs + 1.0 < prev) {
            self.spots.clear();
        }
        self.frame_secs = Some(secs);
        self.inner.set_frame_time(secs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Nothing;

    impl UnifiedDetector for Nothing {
        fn name(&self) -> &'static str {
            "nothing"
        }
        fn detect(
            &mut self,
            _camera: CameraId,
            _frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            Ok(Vec::new())
        }
    }

    fn ball(class_id: u16, x: f32, y: f32) -> Detection {
        Detection {
            camera: CameraId::Left,
            class_id,
            confidence: 0.8,
            center_x: x,
            center_y: y,
            width: 0.005,
            height: 0.005,
        }
    }

    fn filter() -> StaticSpotFilter {
        StaticSpotFilter::new(Box::new(Nothing), &[0], StaticSpotConfig::default())
    }

    #[test]
    fn spot_seen_for_long_is_ignored_until_it_moves() {
        let mut f = filter();
        let mut kept_at = Vec::new();
        // A cone at one place, detected twice a second for 30 s.
        for i in 0..60 {
            let t = i as f64 * 0.5;
            if !f.filter(vec![ball(0, 0.3, 0.4)], t).is_empty() {
                kept_at.push(t);
            }
        }
        assert_eq!(kept_at.last().copied(), Some(19.5), "ignored from 20 s");
        // The thing there moves away: kept again at once.
        assert_eq!(f.filter(vec![ball(0, 0.35, 0.4)], 30.0).len(), 1);
    }

    #[test]
    fn moving_ball_is_never_ignored() {
        let mut f = filter();
        for i in 0..200 {
            let t = i as f64 * 0.5;
            let x = 0.1 + (i % 50) as f32 * 0.015;
            assert_eq!(f.filter(vec![ball(0, x, 0.5)], t).len(), 1);
        }
    }

    #[test]
    fn spot_unseen_for_a_while_starts_over() {
        let mut f = filter();
        for i in 0..30 {
            f.filter(vec![ball(0, 0.3, 0.4)], i as f64 * 0.5);
        }
        // Gone for 12 s (> forget_secs), back at 27 s: a fresh spot.
        assert_eq!(f.filter(vec![ball(0, 0.3, 0.4)], 27.0).len(), 1);
    }

    #[test]
    fn other_classes_are_not_watched() {
        let mut f = filter();
        for i in 0..100 {
            assert_eq!(f.filter(vec![ball(1, 0.3, 0.4)], i as f64 * 0.5).len(), 1);
        }
    }

    #[test]
    fn seeking_back_forgets_spots() {
        let mut f = filter();
        f.set_frame_time(100.0);
        for i in 0..60 {
            f.set_frame_time(100.0 + i as f64 * 0.5);
            let now = f.now();
            f.filter(vec![ball(0, 0.3, 0.4)], now);
        }
        f.set_frame_time(10.0);
        assert!(f.spots.is_empty());
    }
}
