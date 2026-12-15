//! When each video frame was really shown, across chained files.
//!
//! The pipeline numbers frames and turns them into times at the *nominal*
//! rate the file declares ("timeline seconds": trim, cuts, masks, saved
//! detections). Some cameras declare a round rate and run slightly off it
//! (59 declared, 59.15 real), or drop frames, so timeline seconds drift
//! from real time: about 7 s over a 45-minute game. Anything that meets
//! real time - sound, seeking, a phone's clock, an encoder's frame rate -
//! must convert with a [`FrameClock`].

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use ffmpeg_next as ffmpeg;
use ffmpeg_next::ffi;

use super::decoder::{DecodeError, is_plausible_rate, pick_frame_rate};
use crate::stitch_job::InputPath;

/// How far (relative) a measured rate may be from the nominal one before
/// it is taken for a broken or variable-rate file and ignored.
const MAX_RATE_DEVIATION: f64 = 0.02;

/// `AVINDEX_DISCARD_FRAME`: an indexed frame the demuxer doesn't show.
const INDEX_DISCARD_FRAME: i32 = 0x0002;

/// What a cached clock was read from: each file's path, size and
/// modification time.
type CacheKey = Vec<(PathBuf, u64, Option<SystemTime>)>;

/// The real time of every frame of an input (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct FrameClock {
    /// Each frame's time on the joined input, seconds, rising.
    times: Vec<f64>,
    /// Where each file starts: `(first frame, seconds)`.
    files: Vec<(u64, f64)>,
    /// Frames per second the input declares (its first file's).
    nominal: f64,
    /// Frames per second frames really come at, on average.
    rate: f64,
}

/// One file's frames, as read from its header.
struct FileFrames {
    times: Vec<f64>,
    /// Container start time, subtracted when files are joined.
    start: f64,
    /// Container duration, which places the next file.
    duration: f64,
    nominal: f64,
}

impl FrameClock {
    /// Read the clock of `input` from the files' headers (no decoding).
    /// Cached until a file changes, so this is cheap to call again.
    pub fn open(input: &InputPath) -> Result<Arc<Self>, DecodeError> {
        static CACHE: OnceLock<Mutex<HashMap<CacheKey, Arc<FrameClock>>>> = OnceLock::new();
        let paths = input.all_paths();
        let key: CacheKey = paths
            .iter()
            .map(|p| {
                let meta = std::fs::metadata(p).ok();
                (
                    p.clone(),
                    meta.as_ref().map_or(0, |m| m.len()),
                    meta.and_then(|m| m.modified().ok()),
                )
            })
            .collect();
        let cache = CACHE.get_or_init(Default::default);
        let cached = || cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(clock) = cached().get(&key) {
            return Ok(Arc::clone(clock));
        }
        let files = paths
            .iter()
            .map(|p| read_file(p))
            .collect::<Result<Vec<_>, _>>()?;
        let clock = Arc::new(Self::join(files).ok_or_else(|| {
            DecodeError::Ffmpeg(format!(
                "no frame times in {}",
                input.first_path().display()
            ))
        })?);
        if (clock.rate / clock.nominal - 1.0).abs() > 1e-5 {
            log::info!(
                "{}: declared {:.3} fps, really {:.4} fps ({:+.2} s over {} frames)",
                input.first_path().display(),
                clock.nominal,
                clock.rate,
                clock.frames() as f64 / clock.nominal - clock.duration_secs(),
                clock.frames()
            );
        }
        cached().insert(key, Arc::clone(&clock));
        Ok(clock)
    }

    /// Join files the way the concat demuxer does: each starts where the
    /// container duration of the one before ends.
    fn join(files: Vec<FileFrames>) -> Option<Self> {
        let nominal = files.first()?.nominal;
        // The demuxer removes a file's own start time only when joining.
        let chained = files.len() > 1;
        let mut times = Vec::with_capacity(files.iter().map(|f| f.times.len()).sum());
        let mut starts = Vec::with_capacity(files.len());
        let (mut at, mut shown) = (0.0, 0.0);
        for f in &files {
            let shift = if chained { at - f.start } else { 0.0 };
            starts.push((times.len() as u64, at));
            times.extend(f.times.iter().map(|t| t + shift));
            if let (Some(a), Some(b)) = (f.times.first(), f.times.last()) {
                shown += b - a;
            }
            at += f.duration;
        }
        // Steps between frames, not counting the joins.
        let steps = times.len().checked_sub(files.len())?;
        let rate = if steps > 0 && shown > 0.0 {
            steps as f64 / shown
        } else {
            nominal
        };
        (!times.is_empty()).then_some(Self {
            times,
            files: starts,
            nominal,
            rate,
        })
    }

    /// Number of frames.
    pub fn frames(&self) -> u64 {
        self.times.len() as u64
    }

    /// Frames per second the input declares; timeline seconds are frame
    /// numbers at this rate.
    pub fn nominal_fps(&self) -> f64 {
        self.nominal
    }

    /// Frames per second frames really come at, on average.
    pub fn real_fps(&self) -> f64 {
        self.rate
    }

    /// Real length, seconds: from the first frame to the end of the last.
    pub fn duration_secs(&self) -> f64 {
        self.secs(self.frames()) - self.times[0]
    }

    /// Where file `index` starts on the joined input, real seconds.
    pub fn file_start_secs(&self, index: usize) -> f64 {
        self.files
            .get(index)
            .map_or(self.secs(self.frames()), |f| f.1)
    }

    /// The file holding `frame`, and the frame's number within it.
    pub fn file_of(&self, frame: u64) -> (usize, u64) {
        let i = self
            .files
            .partition_point(|f| f.0 <= frame)
            .saturating_sub(1);
        (i, frame - self.files[i].0)
    }

    /// When `frame` is shown, real seconds: what to seek to for it. Past
    /// the end it goes on at the average rate.
    pub fn secs(&self, frame: u64) -> f64 {
        self.secs_at(frame as f64)
    }

    /// [`Self::secs`] between frames.
    fn secs_at(&self, frame: f64) -> f64 {
        let last = self.times.len() - 1;
        let f = frame.max(0.0);
        if f >= last as f64 {
            return self.times[last] + (f - last as f64) / self.rate;
        }
        let i = f as usize;
        let (a, b) = (self.times[i], self.times[i + 1]);
        a + (b - a) * (f - i as f64)
    }

    /// The frame on screen nearest to real second `secs`.
    pub fn frame_at(&self, secs: f64) -> u64 {
        self.position(secs).round() as u64
    }

    /// Real second `secs` as a frame number with a fraction.
    fn position(&self, secs: f64) -> f64 {
        let last = self.times.len() - 1;
        let next = self.times.partition_point(|t| *t <= secs);
        if next == 0 {
            return 0.0;
        }
        if next > last {
            return last as f64 + (secs - self.times[last]) * self.rate;
        }
        let (a, b) = (self.times[next - 1], self.times[next]);
        (next - 1) as f64 + (secs - a) / (b - a).max(1e-9)
    }

    /// Real seconds as timeline seconds (frame number / nominal rate).
    pub fn to_timeline(&self, real_secs: f64) -> f64 {
        self.position(real_secs) / self.nominal
    }

    /// Timeline seconds (frame number / nominal rate) as real seconds.
    pub fn to_real(&self, timeline_secs: f64) -> f64 {
        self.secs_at(timeline_secs * self.nominal)
    }

    /// The rate that plays frame `ranges` back to back in the time they
    /// really took, so copied sound stays with the picture. `None` when
    /// the nominal rate does (within half a frame over all of them), or
    /// the measured one is too far from it to be believed.
    pub fn playback_rate(&self, ranges: &[std::ops::Range<u64>]) -> Option<(i32, i32)> {
        let (mut frames, mut secs) = (0u64, 0.0);
        for r in ranges {
            let end = r.end.min(self.frames());
            if end > r.start {
                frames += end - r.start;
                secs += self.secs(end) - self.secs(r.start);
            }
        }
        let drift = frames as f64 / self.nominal - secs;
        if secs <= 0.0 || drift.abs() < 0.5 / self.nominal {
            return None;
        }
        let rate = frames as f64 / secs;
        const DEN: f64 = 10_000.0;
        ((rate / self.nominal - 1.0).abs() <= MAX_RATE_DEVIATION)
            .then_some(((rate * DEN).round() as i32, DEN as i32))
    }
}

/// Read one file's frame times from its header.
fn read_file(path: &Path) -> Result<FileFrames, DecodeError> {
    super::init();
    let mut input = ffmpeg::format::input(path)?;
    // SAFETY: plain field of the open context.
    let start = match unsafe { (*input.as_ptr()).start_time } {
        ffi::AV_NOPTS_VALUE => 0.0,
        t => t as f64 / f64::from(ffi::AV_TIME_BASE),
    };
    let container = input.duration() as f64 / f64::from(ffi::AV_TIME_BASE);
    let stream = input
        .streams()
        .best(ffmpeg::media::Type::Video)
        .ok_or_else(|| DecodeError::Ffmpeg(format!("no video in {}", path.display())))?;
    let index = stream.index();
    let tb = f64::from(stream.time_base());
    let nominal = pick_frame_rate(Some(stream.rate()), Some(stream.avg_frame_rate()), None)
        .map_or(30.0, f64::from);
    let average = Some(stream.avg_frame_rate())
        .filter(is_plausible_rate)
        .map(f64::from);
    let declared = stream.frames().max(0) as usize;
    let first = (stream.start_time() != ffi::AV_NOPTS_VALUE).then(|| stream.start_time());

    let mut times = indexed_times(&mut input, index, tb, first);
    let usable =
        declared > 0 && times.len() + 2 >= declared && times.windows(2).all(|w| w[1] > w[0]);
    if !usable {
        // No full index (not MP4/MOV): even spacing at the average rate.
        let rate = even_rate(nominal, average);
        let n = if declared > 0 {
            declared
        } else {
            (container.max(0.0) * rate).round() as usize
        };
        let t0 = first.map_or(0.0, |t| t as f64 * tb);
        times = (0..n).map(|i| t0 + i as f64 / rate).collect();
    }
    let shown = times
        .first()
        .zip(times.last())
        .map_or(0.0, |(a, b)| b - a + 1.0 / nominal);
    Ok(FileFrames {
        times,
        start,
        duration: if container > 0.0 { container } else { shown },
        nominal,
    })
}

/// Frame times in the demuxer's index of stream `index` (every frame for
/// MP4/MOV, keyframes only or nothing for others), in shown order.
fn indexed_times(
    input: &mut ffmpeg::format::context::Input,
    index: usize,
    tb: f64,
    first_pts: Option<i64>,
) -> Vec<f64> {
    let mut stamps: Vec<i64> = Vec::new();
    // SAFETY: the stream belongs to the open `input`; entries are only
    // read while it is borrowed here, and null entries are skipped.
    unsafe {
        let stream = *(*input.as_mut_ptr()).streams.add(index);
        let n = ffi::avformat_index_get_entries_count(stream);
        stamps.reserve(n.max(0) as usize);
        for i in 0..n {
            let e = ffi::avformat_index_get_entry(stream, i);
            if let Some(e) = e.as_ref()
                && e.flags() & INDEX_DISCARD_FRAME == 0
            {
                stamps.push(e.timestamp);
            }
        }
    }
    // The index holds decode times: with reordered frames they run a
    // constant delay ahead of the shown times.
    let Some(&first) = stamps.first() else {
        return Vec::new();
    };
    let delay = first_pts.map_or(0, |p| p - first);
    stamps.iter().map(|t| (t + delay) as f64 * tb).collect()
}

/// The rate to space frames at without an index: the average when it is
/// close to the nominal rate (a camera slightly off its declared rate),
/// else the nominal (an average skewed by gaps is no better).
fn even_rate(nominal: f64, average: Option<f64>) -> f64 {
    match average {
        Some(a) if a.is_finite() && a > 0.0 && (a / nominal - 1.0).abs() <= MAX_RATE_DEVIATION => a,
        _ => nominal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL: f64 = 59.154;

    /// 59 fps declared, 59.154 real: two 15-minute files whose sound runs
    /// 20 ms longer than the picture.
    fn camera() -> FrameClock {
        let file = || FileFrames {
            times: (0..53281).map(|i| f64::from(i) / REAL).collect(),
            start: 0.0,
            duration: 53281.0 / REAL + 0.02,
            nominal: 59.0,
        };
        FrameClock::join(vec![file(), file()]).unwrap()
    }

    #[test]
    fn real_and_timeline_seconds_drift_apart_and_convert_back() {
        let c = camera();
        assert!((c.real_fps() - REAL).abs() < 1e-6);
        // 25 minutes in, the timeline is almost 4 s ahead.
        let t = c.to_timeline(1500.0);
        assert!((t - 1500.0 * REAL / 59.0).abs() < 0.03, "{t}");
        assert!((c.to_real(t) - 1500.0).abs() < 1e-6);
        // Past both ends.
        assert_eq!(c.to_timeline(-1.0), 0.0);
        let past = c.duration_secs() + 10.0;
        assert!((c.to_real(c.to_timeline(past)) - past).abs() < 1e-6);
    }

    #[test]
    fn the_second_file_starts_where_the_first_files_container_ends() {
        let c = camera();
        assert_eq!(c.file_of(53280), (0, 53280));
        assert_eq!(c.file_of(53281), (1, 0));
        assert!((c.secs(53281) - (53281.0 / REAL + 0.02)).abs() < 1e-9);
        assert_eq!(c.secs(53281), c.file_start_secs(1));
        assert_eq!(c.frame_at(c.secs(70_000)), 70_000);
    }

    #[test]
    fn dropped_frames_move_only_what_follows() {
        let mut times: Vec<f64> = (0..1000).map(|i| f64::from(i) / 60.0).collect();
        times[500..].iter_mut().for_each(|t| *t += 2.0);
        let c = FrameClock::join(vec![FileFrames {
            times,
            start: 0.0,
            duration: 1000.0 / 60.0 + 2.0,
            nominal: 60.0,
        }])
        .unwrap();
        assert!((c.secs(499) - 499.0 / 60.0).abs() < 1e-9);
        assert!((c.secs(500) - (500.0 / 60.0 + 2.0)).abs() < 1e-9);
        assert_eq!(c.frame_at(c.secs(700)), 700);
    }

    #[test]
    fn playback_rate_matches_the_time_the_kept_frames_took() {
        let c = camera();
        let ranges = [1000..20_000, 60_000..u64::MAX];
        let (n, d) = c.playback_rate(&ranges).unwrap();
        assert!((f64::from(n) / f64::from(d) - REAL).abs() < 1e-3);
        // A camera that keeps its rate gets its exact declared rate.
        let exact = FrameClock::join(vec![FileFrames {
            times: (0..3000).map(|i| f64::from(i) / 30.0).collect(),
            start: 0.0,
            duration: 100.0,
            nominal: 30.0,
        }])
        .unwrap();
        assert_eq!(
            exact.playback_rate(std::slice::from_ref(&(0..u64::MAX))),
            None
        );
    }

    #[test]
    fn without_an_index_a_close_average_is_used() {
        let real = 532_360_000.0 / 9_001_429.0;
        assert_eq!(even_rate(59.0, Some(real)), real);
        assert_eq!(even_rate(59.0, Some(50.0)), 59.0);
        assert_eq!(even_rate(30.0, None), 30.0);
        assert_eq!(even_rate(30.0, Some(f64::NAN)), 30.0);
    }
}
