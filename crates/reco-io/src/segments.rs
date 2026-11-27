//! Keep-segments: export only selected time ranges of the input, back to back.
//!
//! A match recording has long stretches of downtime (warm-up, half-time,
//! stoppages). [`StitchJob::segments`](crate::StitchJob::segments) takes a
//! list of [`TimeRange`]s to keep; the job converts them to frame ranges
//! and wraps its source in a [`SegmentedSource`], which yields only the
//! frames inside those ranges and skips the frames between them. The
//! encoder numbers frames consecutively, so the kept ranges play back to
//! back in the output. Audio passthrough is cut at the same boundaries (see
//! `EncoderConfig::audio_ranges`).
//!
//! The plain start/end processing window uses the same machinery as a
//! single range.

use std::ops::Range;

use reco_core::source::{FrameSource, SourceError, SourceInfo, StereoFrame};

/// A time range of the input in seconds: `start` inclusive, `end` exclusive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeRange {
    /// Range start, seconds from the beginning of the (chained) input.
    pub start: f64,
    /// Range end, seconds from the beginning of the (chained) input.
    pub end: f64,
}

impl TimeRange {
    /// Create a range from `start` to `end` seconds.
    pub fn new(start: f64, end: f64) -> Self {
        Self { start, end }
    }

    /// Length of the range in seconds.
    pub fn duration(&self) -> f64 {
        self.end - self.start
    }
}

/// Parse a clock time: seconds (`95`, `95.5`), `m:ss` (`1:35`) or
/// `h:mm:ss` (`1:01:35.5`). Minutes and seconds after the first field
/// must be below 60.
pub fn parse_clock(text: &str) -> Result<f64, String> {
    let text = text.trim();
    let parts: Vec<&str> = text.split(':').collect();
    if parts.is_empty() || parts.len() > 3 || parts.iter().any(|p| p.trim().is_empty()) {
        return Err(format!(
            "invalid time '{text}' (use seconds, m:ss or h:mm:ss)"
        ));
    }
    let mut total = 0.0;
    for (i, part) in parts.iter().enumerate() {
        let value: f64 = part
            .trim()
            .parse()
            .map_err(|_| format!("invalid time '{text}' (use seconds, m:ss or h:mm:ss)"))?;
        if !value.is_finite() || value < 0.0 {
            return Err(format!("invalid time '{text}'"));
        }
        if i > 0 && value >= 60.0 {
            return Err(format!(
                "invalid time '{text}': minutes and seconds must be below 60"
            ));
        }
        total = total * 60.0 + value;
    }
    Ok(total)
}

impl std::str::FromStr for TimeRange {
    type Err = String;

    /// Parse `START-END`, each side a [`parse_clock`] time, e.g.
    /// `5:00-47:30` or `300-2850`.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (start, end) = text.split_once('-').ok_or_else(|| {
            format!("invalid range '{text}' (expected START-END, e.g. 5:00-47:30)")
        })?;
        let range = TimeRange::new(parse_clock(start)?, parse_clock(end)?);
        if range.end <= range.start {
            return Err(format!("invalid range '{text}': end must be after start"));
        }
        Ok(range)
    }
}

/// Check a keep-segment list supplied by a caller.
///
/// Segments must be non-empty, finite, start at or after 0, have
/// `end > start`, and be sorted without overlapping (touching is fine).
pub fn validate_segments(segments: &[TimeRange]) -> Result<(), String> {
    if segments.is_empty() {
        return Err("segment list is empty".into());
    }
    let mut prev_end = 0.0_f64;
    for (i, seg) in segments.iter().enumerate() {
        if !seg.start.is_finite() || !seg.end.is_finite() {
            return Err(format!("segment {i} has a non-finite bound ({seg:?})"));
        }
        if seg.start < 0.0 {
            return Err(format!("segment {i} starts before 0 ({:.3}s)", seg.start));
        }
        if seg.end <= seg.start {
            return Err(format!(
                "segment {i} ends ({:.3}s) at or before its start ({:.3}s)",
                seg.end, seg.start
            ));
        }
        if i > 0 && seg.start < prev_end {
            return Err(format!(
                "segment {i} ({:.3}s-{:.3}s) overlaps or precedes the previous one (ends {prev_end:.3}s); \
                 segments must be sorted and non-overlapping",
                seg.start, seg.end
            ));
        }
        prev_end = seg.end;
    }
    Ok(())
}

/// Convert time ranges to source frame ranges at `fps`.
///
/// Each bound rounds to the nearest frame. An infinite `end` maps to
/// `u64::MAX` (run to the end of the source). Ranges that round to zero
/// frames are dropped and ranges that touch are merged, so the result is
/// sorted, non-empty per range, and non-overlapping for sorted input.
pub fn to_frame_ranges(ranges: &[TimeRange], fps: f64) -> Vec<Range<u64>> {
    let fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        30.0
    };
    let to_frame = |secs: f64| -> u64 {
        if secs == f64::INFINITY {
            u64::MAX
        } else {
            (secs.max(0.0) * fps).round() as u64
        }
    };
    let mut out: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
    for r in ranges {
        let (start, end) = (to_frame(r.start), to_frame(r.end));
        if end <= start {
            continue;
        }
        match out.last_mut() {
            Some(last) if start <= last.end => last.end = last.end.max(end),
            _ => out.push(start..end),
        }
    }
    out
}

/// Cap frame ranges so they contain at most `max_frames` frames in total.
pub fn cap_frame_ranges(ranges: &mut Vec<Range<u64>>, max_frames: u64) {
    let mut remaining = max_frames;
    let mut keep = 0;
    for r in ranges.iter_mut() {
        if remaining == 0 {
            break;
        }
        let len = r.end - r.start;
        if len > remaining {
            r.end = r.start + remaining;
        }
        remaining -= r.end - r.start;
        keep += 1;
    }
    ranges.truncate(keep);
}

/// Total frames in a frame-range list, saturating at `u64::MAX` for
/// open-ended ranges.
pub fn total_frames(ranges: &[Range<u64>]) -> u64 {
    ranges
        .iter()
        .fold(0u64, |acc, r| acc.saturating_add(r.end - r.start))
}

/// [`FrameSource`] decorator that yields only frames inside a list of
/// source frame ranges, skipping the frames between them.
///
/// Gaps are skipped with the inner source's [`FrameSource::skip_frames`],
/// which decodes and discards (GPU zero-copy sources release their decode
/// slots). After the last range it reports end-of-stream.
pub struct SegmentedSource {
    inner: Box<dyn FrameSource>,
    ranges: Vec<Range<u64>>,
    /// Index of the next frame the inner source will produce.
    position: u64,
    /// Index into `ranges` of the range being read.
    current: usize,
    /// Set once the last range is done or the inner source ended.
    done: bool,
    /// Position of the frame most recently yielded.
    last_position: Option<u64>,
}

impl SegmentedSource {
    /// Wrap `inner`, keeping only frames in `ranges`.
    ///
    /// `position` is the index of the next frame `inner` will produce
    /// (non-zero when the caller already skipped ahead to the first
    /// range). `ranges` must be sorted and non-overlapping (as produced by
    /// [`to_frame_ranges`]); empty ranges are ignored.
    pub fn new(inner: Box<dyn FrameSource>, ranges: Vec<Range<u64>>, position: u64) -> Self {
        let ranges: Vec<Range<u64>> = ranges.into_iter().filter(|r| r.end > r.start).collect();
        debug_assert!(
            ranges.windows(2).all(|w| w[0].end <= w[1].start),
            "SegmentedSource ranges must be sorted and non-overlapping"
        );
        let done = ranges.is_empty();
        Self {
            inner,
            ranges,
            position,
            current: 0,
            done,
            last_position: None,
        }
    }

    /// Frames this source will yield, if the ranges are all finite.
    pub fn kept_frames(&self) -> u64 {
        total_frames(&self.ranges)
    }

    /// Make sure the inner source is positioned inside the current range,
    /// skipping a gap if needed. Returns `false` when no range is left or
    /// the inner source ended during the skip.
    fn enter_range(&mut self) -> Result<bool, SourceError> {
        loop {
            let Some(range) = self.ranges.get(self.current).cloned() else {
                return Ok(false);
            };
            if self.position >= range.end {
                self.current += 1;
                continue;
            }
            if self.position < range.start {
                let gap = range.start - self.position;
                log::info!(
                    "segments: skipping {gap} frames to reach segment {} (frame {})",
                    self.current + 1,
                    range.start
                );
                let skipped = self.inner.skip_frames(gap)?;
                self.position += skipped;
                if skipped < gap {
                    log::warn!(
                        "segments: source ended at frame {} while skipping to segment {} (frame {})",
                        self.position,
                        self.current + 1,
                        range.start
                    );
                    return Ok(false);
                }
            }
            return Ok(true);
        }
    }

    fn read(&mut self, blocking: bool) -> Result<Option<StereoFrame>, SourceError> {
        if self.done {
            return Ok(None);
        }
        if !self.enter_range()? {
            self.done = true;
            return Ok(None);
        }
        let frame = if blocking {
            self.inner.next_frame()?
        } else {
            self.inner.try_next_frame()?
        };
        match frame {
            Some(f) => {
                self.last_position = Some(self.position);
                self.position += 1;
                Ok(Some(f))
            }
            None => {
                if blocking || self.inner.is_exhausted() {
                    self.done = true;
                }
                Ok(None)
            }
        }
    }
}

impl FrameSource for SegmentedSource {
    fn info(&self) -> SourceInfo {
        self.inner.info()
    }

    fn next_frame(&mut self) -> Result<Option<StereoFrame>, SourceError> {
        self.read(true)
    }

    fn try_next_frame(&mut self) -> Result<Option<StereoFrame>, SourceError> {
        self.read(false)
    }

    fn is_gpu_resident(&self) -> bool {
        self.inner.is_gpu_resident()
    }

    fn gpu_pixel_format(&self) -> reco_core::render::renderer::GpuPixelFormat {
        self.inner.gpu_pixel_format()
    }

    fn is_full_range(&self) -> bool {
        self.inner.is_full_range()
    }

    fn left_rotation(&self) -> i32 {
        self.inner.left_rotation()
    }

    fn right_rotation(&self) -> i32 {
        self.inner.right_rotation()
    }

    fn total_frames(&self) -> Option<u64> {
        match self.inner.total_frames() {
            Some(total) => Some(
                self.ranges
                    .iter()
                    .map(|r| r.end.min(total).saturating_sub(r.start.min(total)))
                    .sum(),
            ),
            None if self.ranges.iter().all(|r| r.end != u64::MAX) => Some(self.kept_frames()),
            None => None,
        }
    }

    fn is_exhausted(&self) -> bool {
        self.done || self.inner.is_exhausted()
    }

    fn frame_position(&self) -> Option<u64> {
        self.last_position
    }

    fn start_decoding(&mut self) {
        self.inner.start_decoding();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_accepts_sorted_touching_segments() {
        let segs = [
            TimeRange::new(0.0, 10.0),
            TimeRange::new(10.0, 20.0),
            TimeRange::new(30.0, 31.5),
        ];
        assert!(validate_segments(&segs).is_ok());
    }

    #[test]
    fn validate_rejects_bad_segments() {
        assert!(validate_segments(&[]).is_err());
        assert!(validate_segments(&[TimeRange::new(-1.0, 2.0)]).is_err());
        assert!(validate_segments(&[TimeRange::new(5.0, 5.0)]).is_err());
        assert!(validate_segments(&[TimeRange::new(0.0, f64::NAN)]).is_err());
        assert!(validate_segments(&[TimeRange::new(0.0, f64::INFINITY)]).is_err());
        // Overlap and wrong order.
        assert!(
            validate_segments(&[TimeRange::new(0.0, 10.0), TimeRange::new(9.0, 12.0)]).is_err()
        );
        assert!(
            validate_segments(&[TimeRange::new(20.0, 30.0), TimeRange::new(0.0, 10.0)]).is_err()
        );
    }

    #[test]
    fn parses_clock_times_and_ranges() {
        assert_eq!(parse_clock("95").unwrap(), 95.0);
        assert_eq!(parse_clock("1:35.5").unwrap(), 95.5);
        assert_eq!(parse_clock("1:01:35").unwrap(), 3695.0);
        assert!(parse_clock("1:75").is_err());
        assert!(parse_clock("").is_err());
        assert!(parse_clock("a:10").is_err());
        assert_eq!(
            "5:00-47:30".parse::<TimeRange>().unwrap(),
            TimeRange::new(300.0, 2850.0)
        );
        assert!("10-5".parse::<TimeRange>().is_err());
        assert!("10".parse::<TimeRange>().is_err());
    }

    #[test]
    fn frame_ranges_round_merge_and_drop_empty() {
        let ranges = to_frame_ranges(
            &[
                TimeRange::new(0.0, 1.0),
                TimeRange::new(1.0, 2.0),  // touches: merged
                TimeRange::new(5.0, 5.01), // rounds to zero frames: dropped
                TimeRange::new(10.0, f64::INFINITY),
            ],
            30.0,
        );
        assert_eq!(ranges, vec![0..60, 300..u64::MAX]);
    }

    #[test]
    fn cap_truncates_across_ranges() {
        let mut r = vec![0..10, 20..30, 40..50];
        cap_frame_ranges(&mut r, 15);
        assert_eq!(r, vec![0..10, 20..25]);
        let mut r: Vec<Range<u64>> = std::iter::once(0..10).collect();
        cap_frame_ranges(&mut r, 100);
        assert_eq!(r, [0..10, 20..20][..1]);
    }

    /// Test source producing frames 0..len. The frame index is stored
    /// in the first luma byte so tests can see which frames came through.
    struct Counting {
        len: u64,
        next: u64,
    }

    impl FrameSource for Counting {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                width: 2,
                height: 2,
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: Some(self.len),
            }
        }
        fn next_frame(&mut self) -> Result<Option<StereoFrame>, SourceError> {
            if self.next >= self.len {
                return Ok(None);
            }
            self.next += 1;
            Ok(Some(test_frame(self.next - 1)))
        }
        fn total_frames(&self) -> Option<u64> {
            Some(self.len)
        }
    }

    fn test_frame(index: u64) -> StereoFrame {
        let plane = |first: u8| reco_core::source::YuvData {
            y: vec![first, 0, 0, 0],
            u: vec![0],
            v: vec![0],
        };
        StereoFrame::Yuv420p(reco_core::source::FramePair {
            left: plane(index as u8),
            right: plane(0),
        })
    }

    fn frame_index(frame: &StereoFrame) -> u64 {
        match frame {
            StereoFrame::Yuv420p(pair) => u64::from(pair.left.y[0]),
            _ => panic!("unexpected frame variant"),
        }
    }

    #[test]
    fn reports_the_position_of_each_yielded_frame() {
        let inner = Box::new(Counting { len: 20, next: 0 });
        let mut src = SegmentedSource::new(inner, vec![2..4, 7..9], 0);
        assert_eq!(src.frame_position(), None);
        let mut seen = Vec::new();
        while let Some(f) = src.next_frame().unwrap() {
            assert_eq!(src.frame_position(), Some(frame_index(&f)));
            seen.push(src.frame_position().unwrap());
        }
        assert_eq!(seen, vec![2, 3, 7, 8]);
    }

    fn collect(src: &mut SegmentedSource) -> Vec<u64> {
        let mut out = Vec::new();
        while let Some(f) = src.next_frame().unwrap() {
            out.push(frame_index(&f));
        }
        out
    }

    #[test]
    fn yields_only_frames_inside_ranges() {
        let inner = Box::new(Counting { len: 20, next: 0 });
        let mut src = SegmentedSource::new(inner, vec![2..4, 7..9, 15..16], 0);
        assert_eq!(src.total_frames(), Some(5));
        assert_eq!(collect(&mut src), vec![2, 3, 7, 8, 15]);
        assert!(src.is_exhausted());
        assert!(src.next_frame().unwrap().is_none());
    }

    #[test]
    fn stops_when_source_ends_inside_or_before_a_range() {
        let inner = Box::new(Counting { len: 10, next: 0 });
        let mut src = SegmentedSource::new(inner, vec![8..12, 15..20], 0);
        assert_eq!(src.total_frames(), Some(2));
        assert_eq!(collect(&mut src), vec![8, 9]);
    }

    #[test]
    fn starts_from_a_pre_skipped_position() {
        // Caller already skipped to frame 5; the wrapper only skips the gap.
        let mut inner = Box::new(Counting { len: 20, next: 0 });
        inner.skip_frames(5).unwrap();
        let mut src = SegmentedSource::new(inner, vec![5..7, 10..11], 5);
        assert_eq!(collect(&mut src), vec![5, 6, 10]);
    }

    #[test]
    fn open_ended_range_runs_to_source_end() {
        let inner = Box::new(Counting { len: 6, next: 0 });
        let mut src = SegmentedSource::new(inner, std::iter::once(3..u64::MAX).collect(), 0);
        assert_eq!(src.total_frames(), Some(3));
        assert_eq!(collect(&mut src), vec![3, 4, 5]);
    }
}
