//! Game logs from the phone companion app (`companion/` in the
//! repository): the taps one person made during a game - start and end,
//! pauses and resumes, scores, the sync tone - timed by the phone's clock.
//!
//! Importing a log places it on the match's timeline and turns it into
//! the export's start/end and cuts:
//!
//! 1. Each recording (each time the cameras were started) is placed on
//!    the phone's clock: by the sync tone heard in its sound when there is
//!    one ([`reco_calibrate::sync_tone`]), else by the camera's clock (the
//!    files' times), corrected by what the tones showed about how far the
//!    camera's clock is from the phone's. The user can line it up by hand
//!    (an event at the playhead).
//! 2. Stoppages (pause to resume) long enough to matter become cuts,
//!    keeping a little play on each side; the game's start and end set
//!    the export range.
//!
//! The log and the placement are saved with the match ([`crate::edit_file`])
//! so cuts can be redone with other padding; the scores drive the
//! scoreboard overlay ([`crate::scoreboard`]). Pure data, no Slint types, so it is unit tested
//! here; [`start_scan`] runs the tone search on a background thread.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;

use reco_io::stitch_job::InputPath;
use serde::{Deserialize, Serialize};

use crate::edit_file::CutEntry;

/// Newest log format version understood.
pub const VERSION: u32 = 1;
/// Slack when checking that recordings don't overlap in time, ms.
const OVERLAP_SLACK_MS: f64 = 3000.0;
/// A tone event within this of a heard tone confirms a placement, ms.
const CONFIRM_MS: f64 = 500.0;
/// Placements tried before falling back to a simple in-order pairing.
const MAX_COMBINATIONS: usize = 200_000;

/// A team as entered on the phone.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Team {
    /// Full name.
    pub name: String,
    /// Short name for the scoreboard.
    pub short: String,
    /// Color, `#rrggbb`.
    pub color: String,
}

impl Team {
    /// The scoreboard name.
    pub fn label(&self) -> &str {
        if self.short.is_empty() {
            &self.name
        } else {
            &self.short
        }
    }
}

/// One tap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogEvent {
    /// Phone clock, Unix ms.
    pub ms: i64,
    /// `start`, `end`, `pause`, `resume`, `score`, `tone`, `whistle`.
    pub kind: String,
    /// For `score`: `home` or `away`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub team: Option<String>,
    /// For `score`: points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<i32>,
}

/// A `.recolog.json` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GameLog {
    /// Always `reco-game-log`.
    pub format: String,
    /// Format version.
    pub version: u32,
    /// The app that wrote it.
    #[serde(default)]
    pub app: String,
    /// `soccer` or `basketball`.
    #[serde(default)]
    pub sport: String,
    /// Home team.
    #[serde(default)]
    pub home: Team,
    /// Away team.
    #[serde(default)]
    pub away: Team,
    /// When the game was set up, phone clock, Unix ms.
    #[serde(default)]
    pub created_ms: i64,
    /// The phone's time zone, minutes east of UTC.
    #[serde(default)]
    pub tz_offset_min: i32,
    /// Taps, in time order.
    pub events: Vec<LogEvent>,
}

impl GameLog {
    /// Read a log, or say why it can't be used.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut log: GameLog = serde_json::from_str(text.strip_prefix('\u{feff}').unwrap_or(text))
            .map_err(|e| format!("not a game log: {e}"))?;
        if log.format != "reco-game-log" {
            return Err("not a game log from the Reco phone app".into());
        }
        if log.version > VERSION {
            return Err(format!(
                "made by a newer version of the phone app (format {}); update Reco",
                log.version
            ));
        }
        log.events.sort_by_key(|e| e.ms);
        Ok(log)
    }

    /// Times of the sync tones, ms.
    fn tones(&self) -> Vec<f64> {
        self.times("tone")
    }

    fn times(&self, kind: &str) -> Vec<f64> {
        self.events
            .iter()
            .filter(|e| e.kind == kind)
            .map(|e| e.ms as f64)
            .collect()
    }

    /// Final score `(home, away)`.
    pub fn score(&self) -> (i32, i32) {
        let mut s = (0, 0);
        for e in self.events.iter().filter(|e| e.kind == "score") {
            let p = e.points.unwrap_or(0);
            match e.team.as_deref() {
                Some("home") => s.0 += p,
                Some("away") => s.1 += p,
                _ => {}
            }
        }
        s
    }

    /// One line about the game, e.g. "RIV 2-1 HU (soccer), 3 stoppages".
    pub fn summary(&self) -> String {
        let (h, a) = self.score();
        let stops = self.events.iter().filter(|e| e.kind == "pause").count();
        let tones = self.events.iter().filter(|e| e.kind == "tone").count();
        format!(
            "{} {h}-{a} {} ({}), {stops} pause(s), {tones} sync tone(s)",
            self.home.label(),
            self.away.label(),
            if self.sport.is_empty() {
                "game"
            } else {
                &self.sport
            }
        )
    }

    /// Readable name of an event, e.g. "Resume at 15:04:31".
    pub fn describe(&self, e: &LogEvent) -> String {
        let what = match e.kind.as_str() {
            "start" => "Start".to_string(),
            "end" => "End".to_string(),
            "pause" => "Pause".to_string(),
            "resume" => "Resume".to_string(),
            "tone" => "Sync tone".to_string(),
            "whistle" => "Whistle".to_string(),
            "score" => {
                let team = match e.team.as_deref() {
                    Some("home") => self.home.label(),
                    Some("away") => self.away.label(),
                    _ => "?",
                };
                format!("{team} +{}", e.points.unwrap_or(0))
            }
            other => other.to_string(),
        };
        let local = e.ms / 1000 + i64::from(self.tz_offset_min) * 60;
        let day = local.rem_euclid(86_400);
        format!(
            "{what} at {:02}:{:02}:{:02}",
            day / 3600,
            day / 60 % 60,
            day % 60
        )
    }
}

/// How a recording was placed on the phone's clock.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Placed {
    /// Not placed: its taps are not used.
    #[default]
    No,
    /// By a sync tone heard in its sound.
    Tone,
    /// By the camera's clock, corrected by the tones of other recordings.
    CameraClock,
    /// By the camera's clock alone (no tone heard anywhere): check it.
    CameraClockOnly,
    /// Lined up by hand.
    Manual,
}

/// A tone heard in a recording.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeardTone {
    /// On the match timeline, seconds.
    pub secs: f64,
    /// Match score (0..1).
    pub score: f64,
}

/// A recording's place on the timeline and on the phone's clock.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recording {
    /// Where it starts on the timeline, seconds.
    pub start_secs: f64,
    /// Its length on the timeline, seconds.
    pub secs: f64,
    /// Its length in real time, seconds. The timeline counts frames at the
    /// rate the camera declares; one running off it makes the two differ
    /// by seconds over a game, and the phone's clock is real time. `None`
    /// in logs saved before this was measured (see [`fit_real_time`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub real_secs: Option<f64>,
    /// When it started by the camera's clock, Unix ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clock_ms: Option<f64>,
    /// Sync tones heard in it.
    #[serde(default)]
    pub tones: Vec<HeardTone>,
    /// The phone's clock at `start_secs`, ms, once placed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phone_ms: Option<f64>,
    /// How it was placed.
    #[serde(default)]
    pub placed: Placed,
}

impl Recording {
    /// Timeline seconds per real second (1 when not measured).
    fn rate(&self) -> f64 {
        match self.real_secs {
            Some(r) if r > 0.0 && self.secs > 0.0 => self.secs / r,
            _ => 1.0,
        }
    }

    /// Real milliseconds from its start to timeline `secs`.
    pub fn real_ms_to(&self, secs: f64) -> f64 {
        (secs - self.start_secs) / self.rate() * 1000.0
    }

    /// Timeline seconds `real_ms` real milliseconds after its start.
    pub fn timeline_at(&self, real_ms: f64) -> f64 {
        self.start_secs + real_ms / 1000.0 * self.rate()
    }

    /// Its real length, ms.
    fn real_ms(&self) -> f64 {
        self.secs / self.rate() * 1000.0
    }

    fn end_ms(&self) -> Option<f64> {
        self.phone_ms.map(|p| p + self.real_ms())
    }

    /// What the user sees about it.
    pub fn describe(&self, index: usize) -> (String, bool) {
        let at = fmt_secs(self.start_secs);
        let text = match self.placed {
            Placed::Tone => format!(
                "Recording {} (from {at}): lined up by the sync tone",
                index + 1
            ),
            Placed::CameraClock => format!(
                "Recording {} (from {at}): no tone heard, placed by the camera's clock - check it",
                index + 1
            ),
            Placed::CameraClockOnly => format!(
                "Recording {} (from {at}): no tone heard anywhere, placed by the camera's clock \
                 alone - check it, and line it up by hand if it is off",
                index + 1
            ),
            Placed::Manual => format!("Recording {} (from {at}): lined up by hand", index + 1),
            Placed::No => format!(
                "Recording {} (from {at}): not lined up - line it up by hand",
                index + 1
            ),
        };
        (text, !matches!(self.placed, Placed::Tone | Placed::Manual))
    }
}

/// `h:mm:ss` / `m:ss`.
pub fn fmt_secs(secs: f64) -> String {
    let s = secs.max(0.0).round() as i64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

/// Place each recording on the phone's clock (fills `phone_ms` and
/// `placed`; recordings placed by hand stay). See the module docs.
pub fn place(log: &GameLog, recs: &mut [Recording]) {
    let tones = log.tones();
    for r in recs.iter_mut().filter(|r| r.placed != Placed::Manual) {
        r.phone_ms = None;
        r.placed = Placed::No;
    }
    // Candidates: the loudest tone heard in a recording is one of the
    // phone's tone taps.
    let options: Vec<Vec<Option<f64>>> = recs
        .iter()
        .map(|r| {
            if r.placed == Placed::Manual {
                return vec![r.phone_ms];
            }
            let mut v = vec![None];
            if let Some(best) = r.tones.iter().max_by(|a, b| a.score.total_cmp(&b.score)) {
                let into = r.real_ms_to(best.secs);
                v.extend(tones.iter().map(|t| Some(t - into)));
            }
            v
        })
        .collect();
    let combos: usize = options
        .iter()
        .map(Vec::len)
        .try_fold(1usize, |a, n| a.checked_mul(n))
        .unwrap_or(usize::MAX);
    let mut best: Option<(f64, Vec<Option<f64>>)> = None;
    if combos <= MAX_COMBINATIONS {
        let mut pick = vec![0usize; recs.len()];
        loop {
            let starts: Vec<Option<f64>> = pick.iter().zip(&options).map(|(&i, o)| o[i]).collect();
            if let Some(score) = score_placement(&tones, recs, &starts)
                && best.as_ref().is_none_or(|b| score > b.0)
            {
                best = Some((score, starts));
            }
            // Next combination.
            let mut k = 0;
            while k < pick.len() {
                pick[k] += 1;
                if pick[k] < options[k].len() {
                    break;
                }
                pick[k] = 0;
                k += 1;
            }
            if k == pick.len() {
                break;
            }
        }
    } else {
        // Too many to try: pair tones and recordings in order.
        let mut next = 0;
        let starts = options
            .iter()
            .map(|o| {
                let s = o.get(next + 1).copied().flatten();
                if s.is_some() {
                    next += 1;
                }
                s
            })
            .collect();
        best = Some((0.0, starts));
    }
    let starts = best.map(|b| b.1).unwrap_or_else(|| vec![None; recs.len()]);
    for (r, s) in recs.iter_mut().zip(&starts) {
        if r.placed != Placed::Manual && s.is_some() {
            r.phone_ms = *s;
            r.placed = Placed::Tone;
        }
    }
    // The rest by the camera's clock, corrected by the placed ones.
    let mut deltas: Vec<f64> = recs
        .iter()
        .filter_map(|r| Some(r.phone_ms? - r.clock_ms?))
        .collect();
    deltas.sort_by(f64::total_cmp);
    let delta = deltas.get(deltas.len() / 2).copied();
    for r in recs.iter_mut().filter(|r| r.placed == Placed::No) {
        if let Some(clock) = r.clock_ms {
            r.phone_ms = Some(clock + delta.unwrap_or(0.0));
            r.placed = if delta.is_some() {
                Placed::CameraClock
            } else {
                Placed::CameraClockOnly
            };
        }
    }
}

/// How well recording starts (phone ms; `None`: not placed by a tone)
/// fit the log, or `None` when impossible (overlapping recordings, one
/// tone used twice).
fn score_placement(tones: &[f64], recs: &[Recording], starts: &[Option<f64>]) -> Option<f64> {
    // Placed recordings must follow each other in time.
    let mut last_end = f64::MIN;
    let mut used = Vec::new();
    for (r, s) in recs.iter().zip(starts) {
        if let Some(s) = s {
            if *s < last_end - OVERLAP_SLACK_MS {
                return None;
            }
            last_end = s + r.real_ms();
            used.push(*s);
        }
    }
    let placed = used.len() as f64;
    // Other tones heard where the phone says a tone was played.
    let mut confirmed = 0.0;
    for (r, s) in recs.iter().zip(starts) {
        let Some(s) = s else { continue };
        for h in &r.tones {
            let at = s + r.real_ms_to(h.secs);
            if tones.iter().any(|t| (t - at).abs() <= CONFIRM_MS) {
                confirmed += 1.0;
            }
        }
    }
    // Tone taps that fall inside some recording (placed, or predicted by
    // the camera clock shifted like the placed ones).
    let mut deltas: Vec<f64> = recs
        .iter()
        .zip(starts)
        .filter_map(|(r, s)| Some((*s)? - r.clock_ms?))
        .collect();
    deltas.sort_by(f64::total_cmp);
    let delta = deltas.get(deltas.len() / 2).copied();
    let spans: Vec<(f64, f64)> = recs
        .iter()
        .zip(starts)
        .filter_map(|(r, s)| {
            let p = s.or_else(|| Some(r.clock_ms? + delta?))?;
            Some((p, p + r.real_ms()))
        })
        .collect();
    let explained = tones
        .iter()
        .filter(|&&t| {
            spans
                .iter()
                .any(|&(a, b)| t >= a - OVERLAP_SLACK_MS && t <= b + OVERLAP_SLACK_MS)
        })
        .count() as f64;
    // The camera's clock should be off by the same amount everywhere.
    let spread: f64 = delta.map_or(0.0, |d| {
        recs.iter()
            .zip(starts)
            .filter_map(|(r, s)| Some(((*s)? - r.clock_ms? - d).abs()))
            .sum()
    });
    Some(100.0 * placed + 10.0 * confirmed + 5.0 * explained - spread / 60_000.0)
}

/// Where a phone time falls on the timeline, if a placed recording was
/// running then.
pub fn timeline_secs(recs: &[Recording], ms: f64) -> Option<f64> {
    recs.iter().find_map(|r| {
        let off = ms - r.phone_ms?;
        (0.0..=r.real_ms())
            .contains(&off)
            .then(|| r.timeline_at(off))
    })
}

/// Measure recordings of a log saved before [`Recording::real_secs`] was
/// known, on the left input they were found in. Returns how far the log
/// was off at worst, timeline seconds (0 when nothing was missing).
pub fn fit_real_time(recs: &mut [Recording], left: &InputPath) -> f64 {
    if recs.iter().all(|r| r.real_secs.is_some()) {
        return 0.0;
    }
    match reco_io::ffmpeg::frame_clock::FrameClock::open(left) {
        Ok(clock) => fit_to(recs, |secs| clock.to_real(secs)),
        Err(e) => {
            log::warn!("Game log: can't measure the recordings' real length: {e}");
            0.0
        }
    }
}

/// [`fit_real_time`] with `to_real` turning timeline into real seconds.
fn fit_to(recs: &mut [Recording], to_real: impl Fn(f64) -> f64) -> f64 {
    let mut worst = 0.0f64;
    for r in recs.iter_mut().filter(|r| r.real_secs.is_none()) {
        let real = to_real(r.start_secs + r.secs) - to_real(r.start_secs);
        worst = worst.max((r.secs - real).abs());
        r.real_secs = Some(real);
    }
    worst
}

/// Line the recording at timeline `secs` up so that phone time `ms` falls
/// there. Returns the recording's index.
pub fn line_up(recs: &mut [Recording], secs: f64, ms: f64) -> Option<usize> {
    let i = recs
        .iter()
        .position(|r| secs >= r.start_secs && secs <= r.start_secs + r.secs)?;
    let r = &mut recs[i];
    r.phone_ms = Some(ms - r.real_ms_to(secs));
    r.placed = Placed::Manual;
    Some(i)
}

/// How much play to keep around a stoppage, and which are cut.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Padding {
    /// Kept after a pause tap (and after the end), seconds.
    pub after_pause_secs: f64,
    /// Kept before a resume tap (and before the start), seconds.
    pub before_resume_secs: f64,
    /// Stoppages shorter than this are kept, seconds.
    pub min_stoppage_secs: f64,
}

impl Default for Padding {
    fn default() -> Self {
        Self {
            after_pause_secs: 1.0,
            before_resume_secs: 3.0,
            min_stoppage_secs: 5.0,
        }
    }
}

/// What a log does to the export.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LogEdit {
    /// Export start, when the log has a start.
    pub start_secs: Option<f64>,
    /// Export end, when the log has an end.
    pub end_secs: Option<f64>,
    /// Stoppages to cut, timeline seconds, sorted.
    pub cuts: Vec<CutEntry>,
    /// Stoppages of the log that fall outside the placed footage.
    pub unplaced_stoppages: usize,
}

/// Cuts shorter than this after padding are dropped, seconds.
const MIN_CUT_SECS: f64 = 0.5;

/// The start/end range and cuts a log gives, with `pad`.
pub fn edit(log: &GameLog, recs: &[Recording], pad: &Padding) -> LogEdit {
    let mut out = LogEdit::default();
    let placed: Vec<&Recording> = recs.iter().filter(|r| r.phone_ms.is_some()).collect();
    if placed.is_empty() {
        return out;
    }
    let first = log.events.iter().find(|e| e.kind == "start");
    let end = log.events.iter().rev().find(|e| e.kind == "end");
    let limit = |forward: bool, ms: f64| -> f64 {
        // Inside a recording: there. Between recordings: the next one's
        // start (forward) or the previous one's end.
        if let Some(t) = timeline_secs(recs, ms) {
            return t;
        }
        let mut best: Option<(f64, f64)> = None;
        for r in &placed {
            let (a, b) = (r.phone_ms.unwrap_or(0.0), r.end_ms().unwrap_or(0.0));
            let (edge_ms, t) = if forward {
                (a, r.start_secs)
            } else {
                (b, r.start_secs + r.secs)
            };
            let ok = if forward {
                edge_ms >= ms
            } else {
                edge_ms <= ms
            };
            let gap = (edge_ms - ms).abs();
            if ok && best.is_none_or(|b| gap < b.0) {
                best = Some((gap, t));
            }
        }
        best.map_or(if forward { 0.0 } else { f64::MAX }, |b| b.1)
    };
    out.start_secs = first.map(|e| limit(true, e.ms as f64 - pad.before_resume_secs * 1000.0));
    out.end_secs = end
        .map(|e| limit(false, e.ms as f64 + pad.after_pause_secs * 1000.0))
        .filter(|t| *t < f64::MAX);
    // Stoppages on the phone's clock.
    let mut stops: Vec<(f64, f64)> = Vec::new();
    let mut paused: Option<f64> = None;
    for e in &log.events {
        match e.kind.as_str() {
            "pause" => paused = paused.or(Some(e.ms as f64)),
            "resume" | "end" => {
                if let Some(p) = paused.take()
                    && e.kind == "resume"
                {
                    stops.push((p, e.ms as f64));
                }
            }
            _ => {}
        }
    }
    let footage_end = placed
        .iter()
        .filter_map(|r| r.end_ms())
        .fold(f64::MIN, f64::max);
    if let Some(p) = paused {
        // Paused to the end of the footage.
        stops.push((p, footage_end.max(p) + pad.before_resume_secs * 1000.0));
    }
    for (p, r) in stops {
        if (r - p) / 1000.0 < pad.min_stoppage_secs {
            continue;
        }
        let (a, b) = (
            p + pad.after_pause_secs * 1000.0,
            r - pad.before_resume_secs * 1000.0,
        );
        let mut any = false;
        for rec in &placed {
            let (ra, rb) = (rec.phone_ms.unwrap_or(0.0), rec.end_ms().unwrap_or(0.0));
            let (ca, cb) = (a.max(ra), b.min(rb));
            if (cb - ca) / 1000.0 >= MIN_CUT_SECS {
                out.cuts.push(CutEntry {
                    start: rec.timeline_at(ca - ra),
                    end: rec.timeline_at(cb - ra),
                });
                any = true;
            }
        }
        if !any && (b - a) / 1000.0 >= MIN_CUT_SECS {
            let inside = placed.iter().any(|rec| {
                let (ra, rb) = (rec.phone_ms.unwrap_or(0.0), rec.end_ms().unwrap_or(0.0));
                a < rb && b > ra
            });
            if !inside {
                out.unplaced_stoppages += 1;
            }
        }
    }
    out.cuts.sort_by(|x, y| x.start.total_cmp(&y.start));
    out
}

/// An imported log, saved with the match.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GameLogEntry {
    /// The log file's name.
    pub file: String,
    /// The log.
    pub log: GameLog,
    /// The match's recordings and where they sit on the phone's clock.
    pub recordings: Vec<Recording>,
    /// Padding used for the cuts.
    #[serde(default)]
    pub padding: Padding,
    /// The cuts last made from the log (replaced when they are redone).
    #[serde(default)]
    pub cuts: Vec<CutEntry>,
    /// The user's scoreboard corrections (team names, scores).
    #[serde(default)]
    pub scoreboard: crate::scoreboard::ScoreEdits,
}

/// A running tone search.
pub struct ScanJob {
    /// The match's recordings with the tones heard, when done.
    pub rx: Receiver<Result<Vec<Recording>, String>>,
    /// Set to stop early.
    pub cancel: Arc<AtomicBool>,
    /// The log being imported.
    pub log: GameLog,
    /// Its file name.
    pub file: String,
}

fn files(input: &InputPath) -> Vec<PathBuf> {
    match input {
        InputPath::Single(p) => vec![p.clone()],
        InputPath::Chained(v) => v.clone(),
    }
}

/// Find the recordings and the tones in the left camera's sound on a
/// background thread; `progress` gets status text.
pub fn start_scan(
    left: &InputPath,
    right: &InputPath,
    log: GameLog,
    file: String,
    progress: impl Fn(String) + Send + 'static,
) -> ScanJob {
    let (left, right) = (files(left), files(right));
    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let stop = Arc::clone(&cancel);
    std::thread::Builder::new()
        .name("game_log_scan".into())
        .spawn(move || {
            let result = reco_calibrate::sync_tone::find_tones(
                &left,
                &right,
                &mut |f, msg| progress(format!("{:.0}% - {msg}", f * 100.0)),
                &stop,
            )
            .map(|found| {
                found
                    .into_iter()
                    .map(|r| Recording {
                        start_secs: r.start_secs,
                        secs: r.secs,
                        real_secs: Some(r.real_secs),
                        clock_ms: r.clock_start_ms,
                        tones: r
                            .tones
                            .iter()
                            .map(|h| HeardTone {
                                secs: h.secs,
                                score: h.score,
                            })
                            .collect(),
                        phone_ms: None,
                        placed: Placed::No,
                    })
                    .collect()
            });
            let _ = tx.send(result);
        })
        .expect("spawn game log scan thread");
    ScanJob {
        rx,
        cancel,
        log,
        file,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0: i64 = 1_800_000_000_000;

    fn ev(secs: f64, kind: &str) -> LogEvent {
        LogEvent {
            ms: T0 + (secs * 1000.0) as i64,
            kind: kind.into(),
            team: None,
            points: None,
        }
    }

    fn log(events: Vec<LogEvent>) -> GameLog {
        GameLog {
            format: "reco-game-log".into(),
            version: 1,
            app: String::new(),
            sport: "soccer".into(),
            home: Team::default(),
            away: Team::default(),
            created_ms: T0,
            tz_offset_min: 0,
            events,
        }
    }

    /// A recording `secs` long at timeline `start`, started at phone time
    /// `phone` (s after T0), with the camera clock `clock_off` s off, and
    /// tones heard at these phone times (s after T0).
    fn rec(start: f64, secs: f64, phone: f64, clock_off: f64, heard: &[f64]) -> Recording {
        Recording {
            start_secs: start,
            secs,
            real_secs: None,
            clock_ms: Some(T0 as f64 + (phone + clock_off) * 1000.0),
            tones: heard
                .iter()
                .map(|h| HeardTone {
                    secs: start + h - phone,
                    score: 0.8,
                })
                .collect(),
            phone_ms: None,
            placed: Placed::No,
        }
    }

    /// A 59 fps camera that really runs at 59.15: the timeline gains on
    /// real time, and the log has to follow it.
    #[test]
    fn a_camera_off_its_declared_rate_keeps_the_log_in_place() {
        let stretch = 59.15 / 59.0;
        let log = log(vec![
            ev(20.0, "tone"),
            ev(60.0, "start"),
            ev(2400.0, "pause"),
            ev(2460.0, "resume"),
            ev(2700.0, "end"),
        ]);
        let mut recs = vec![rec(0.0, 2710.0 * stretch, 0.0, 0.0, &[])];
        recs[0].tones.push(HeardTone {
            secs: 20.0 * stretch,
            score: 0.8,
        });
        // As saved by an older version: the length in real time is missing.
        place(&log, &mut recs);
        let pad = Padding {
            after_pause_secs: 0.0,
            before_resume_secs: 0.0,
            min_stoppage_secs: 4.0,
        };
        assert!((edit(&log, &recs, &pad).cuts[0].start - 2400.0).abs() < 0.1);
        // Measured, the cut lands on the stoppage's frames.
        let off = fit_to(&mut recs, |t| t / stretch);
        assert!((off - 2710.0 * (stretch - 1.0)).abs() < 1e-6, "{off}");
        assert_eq!(fit_to(&mut recs, |_| 0.0), 0.0);
        place(&log, &mut recs);
        let made = edit(&log, &recs, &pad);
        assert!((made.cuts[0].start - 2400.0 * stretch).abs() < 0.01);
        assert!((made.cuts[0].end - 2460.0 * stretch).abs() < 0.01);
        assert!((made.end_secs.unwrap() - 2700.0 * stretch).abs() < 0.01);
        // Lining up by hand late in the game holds at the start too.
        let ms = (T0 + 2_400_000) as f64;
        line_up(&mut recs, 2400.0 * stretch, ms).unwrap();
        let start = timeline_secs(&recs, (T0 + 60_000) as f64).unwrap();
        assert!((start - 60.0 * stretch).abs() < 0.01, "{start}");
    }

    #[test]
    fn reads_the_phone_apps_file() {
        let text = r##"{"format":"reco-game-log","version":1,"app":"reco-companion 0.1","sport":"basketball","home":{"name":"Riverside Hawks","short":"RH","color":"#1e6fd9"},"away":{"name":"Hill United","short":"HU","color":"#d93a1e"},"created_ms":1796222476408,"tz_offset_min":-420,"events":[{"ms":1796222486734,"kind":"tone"},{"ms":1796222488933,"kind":"start"},{"ms":1796222489504,"kind":"score","team":"home","points":2},{"ms":1796222491064,"kind":"score","team":"away","points":2},{"ms":1796222491836,"kind":"pause"},{"ms":1796222520257,"kind":"resume"},{"ms":1796222529354,"kind":"end"}]}"##;
        let log = GameLog::parse(text).unwrap();
        assert_eq!(log.score(), (2, 2));
        assert_eq!(log.events.len(), 7);
        assert!(log.summary().starts_with("RH 2-2 HU (basketball)"));
        assert!(log.describe(&log.events[1]).starts_with("Start at "));
        assert!(GameLog::parse(r#"{"format":"x","version":1,"events":[]}"#).is_err());
        assert!(GameLog::parse(r#"{"format":"reco-game-log","version":9,"events":[]}"#).is_err());
    }

    #[test]
    fn tones_place_each_half_and_stoppages_become_padded_cuts() {
        // Half 1: cameras start at phone 0 s, tone at 20 s, kick-off at
        // 60 s, a 30 s stoppage at 600 s, half-time pause at 1500 s.
        // Half 2: cameras restart at phone 2400 s, tone at 2410 s, resume
        // at 2500 s, end at 3900 s. The camera's clock is 1 h off.
        let l = log(vec![
            ev(20.0, "tone"),
            ev(60.0, "start"),
            ev(600.0, "pause"),
            ev(630.0, "resume"),
            ev(700.0, "pause"),
            ev(703.0, "resume"), // too short to cut
            ev(1500.0, "pause"),
            ev(2410.0, "tone"),
            ev(2500.0, "resume"),
            ev(3900.0, "end"),
        ]);
        let mut recs = vec![
            rec(0.0, 1600.0, 0.0, 3600.0, &[20.0]),
            rec(1600.0, 1600.0, 2400.0, 3600.0, &[2410.0]),
        ];
        place(&l, &mut recs);
        assert!(recs.iter().all(|r| r.placed == Placed::Tone), "{recs:?}");
        assert!((recs[1].phone_ms.unwrap() - (T0 as f64 + 2_400_000.0)).abs() < 1.0);
        let e = edit(&l, &recs, &Padding::default());
        assert_eq!(e.start_secs, Some(57.0));
        assert_eq!(e.end_secs, Some(1600.0 + 1501.0));
        let cuts: Vec<(f64, f64)> = e.cuts.iter().map(|c| (c.start, c.end)).collect();
        assert_eq!(
            cuts,
            vec![
                (601.0, 627.0),
                // Half-time: the rest of the first recording and the
                // second's start up to 3 s before the resume.
                (1501.0, 1600.0),
                (1600.0, 1600.0 + 97.0),
            ]
        );
    }

    #[test]
    fn a_recording_without_a_tone_follows_the_camera_clock_of_the_others() {
        // The second half's tone was not heard: the camera clock (2 min
        // off, the same in both halves) places it.
        let l = log(vec![
            ev(20.0, "tone"),
            ev(2410.0, "tone"),
            ev(2500.0, "resume"),
        ]);
        let mut recs = vec![
            rec(0.0, 1600.0, 0.0, -120.0, &[20.0]),
            rec(1600.0, 1600.0, 2400.0, -120.0, &[]),
        ];
        place(&l, &mut recs);
        assert_eq!(recs[0].placed, Placed::Tone);
        assert_eq!(recs[1].placed, Placed::CameraClock);
        assert!((recs[1].phone_ms.unwrap() - (T0 as f64 + 2_400_000.0)).abs() < 1.0);
        // Only the second half's tone heard: it must not be taken for the
        // first tap (that would put the first half an hour off the log).
        let mut recs = vec![
            rec(0.0, 1600.0, 0.0, -120.0, &[]),
            rec(1600.0, 1600.0, 2400.0, -120.0, &[2410.0]),
        ];
        place(&l, &mut recs);
        assert_eq!(recs[1].placed, Placed::Tone);
        assert!((recs[1].phone_ms.unwrap() - (T0 as f64 + 2_400_000.0)).abs() < 1.0);
        assert!((recs[0].phone_ms.unwrap() - T0 as f64).abs() < 1.0);
    }

    #[test]
    fn without_tones_the_camera_clock_is_used_and_can_be_lined_up_by_hand() {
        let l = log(vec![
            ev(60.0, "start"),
            ev(300.0, "pause"),
            ev(400.0, "resume"),
        ]);
        let mut recs = vec![rec(0.0, 1000.0, 0.0, 7.0, &[])];
        place(&l, &mut recs);
        assert_eq!(recs[0].placed, Placed::CameraClockOnly);
        // The user finds kick-off at 60 s on the timeline.
        assert_eq!(line_up(&mut recs, 60.0, T0 as f64 + 60_000.0), Some(0));
        assert_eq!(recs[0].placed, Placed::Manual);
        place(&l, &mut recs); // keeps the manual placement
        assert_eq!(recs[0].placed, Placed::Manual);
        assert_eq!(timeline_secs(&recs, T0 as f64 + 300_000.0), Some(300.0));
        let e = edit(&l, &recs, &Padding::default());
        assert_eq!(e.cuts.len(), 1);
        assert_eq!((e.cuts[0].start, e.cuts[0].end), (301.0, 397.0));
    }
}
