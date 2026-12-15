//! Scoreboard overlay from the game log.
//!
//! The scores the phone app logged (corrected by the user, see
//! [`ScoreEdits`]) are placed on the timeline through the log's
//! recording placement ([`crate::game_log::timeline_secs`]); each score
//! change becomes one image of the scoreboard bar, drawn here on the CPU
//! with a bundled font, and the export shows them over the video by
//! source time ([`reco_core::render::overlay`]). The preview shows the
//! same image for the playhead.
//!
//! Layout is measured at a 1080-pixel-high frame and scaled to the
//! output, so the bar keeps its proportions at any resolution.

use std::sync::{Arc, OnceLock};

use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use reco_core::render::overlay::{OverlayImage, OverlayTrack};
use serde::{Deserialize, Serialize};

use crate::game_log::{GameLogEntry, LogEvent, Recording, Team, timeline_secs};

/// Most characters shown for a team name.
pub const NAME_MAX_CHARS: usize = 20;
/// Size range, percent of the default.
pub const SIZE_RANGE: std::ops::RangeInclusive<f32> = 50.0..=200.0;

/// Where the bar sits on the frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Position {
    /// Top left corner.
    TopLeft,
    /// Top edge, centered.
    TopCenter,
    /// Top right corner.
    TopRight,
    /// Bottom left corner.
    BottomLeft,
    /// Bottom edge, centered.
    #[default]
    BottomCenter,
    /// Bottom right corner.
    BottomRight,
}

impl Position {
    /// Every position, in the order the GUI lists them.
    pub const ALL: [Position; 6] = [
        Position::TopLeft,
        Position::TopCenter,
        Position::TopRight,
        Position::BottomLeft,
        Position::BottomCenter,
        Position::BottomRight,
    ];

    /// Index in [`Self::ALL`].
    pub fn index(self) -> usize {
        Self::ALL.iter().position(|p| *p == self).unwrap_or(4)
    }
}

/// How the scoreboard looks (app-wide, saved in the settings).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScoreboardStyle {
    /// Where the bar sits.
    pub position: Position,
    /// Size, percent of the default (see [`SIZE_RANGE`]).
    pub size: f32,
    /// Text color, `#rrggbb`.
    pub text_color: String,
    /// Box color, `#rrggbb`.
    pub box_color: String,
    /// Box opacity, 0..=1.
    pub box_opacity: f32,
    /// Soft shadow under the box and the text.
    pub shadow: bool,
    /// A strip of each team's color at its end of the bar.
    pub team_colors: bool,
}

impl Default for ScoreboardStyle {
    fn default() -> Self {
        Self {
            position: Position::BottomCenter,
            size: 100.0,
            text_color: "#ffffff".into(),
            box_color: "#101014".into(),
            box_opacity: 0.8,
            shadow: true,
            team_colors: true,
        }
    }
}

impl ScoreboardStyle {
    /// The style with every value in range (bad colors fall back to the
    /// defaults).
    pub fn sanitized(&self) -> Self {
        let d = Self::default();
        let color = |c: &str, fallback: &str| {
            if parse_color(c).is_some() {
                c.to_string()
            } else {
                fallback.to_string()
            }
        };
        Self {
            position: self.position,
            size: if self.size.is_finite() {
                self.size.clamp(*SIZE_RANGE.start(), *SIZE_RANGE.end())
            } else {
                d.size
            },
            text_color: color(&self.text_color, &d.text_color),
            box_color: color(&self.box_color, &d.box_color),
            box_opacity: if self.box_opacity.is_finite() {
                self.box_opacity.clamp(0.0, 1.0)
            } else {
                d.box_opacity
            },
            shadow: self.shadow,
            team_colors: self.team_colors,
        }
    }
}

/// The user's corrections to a log's scoreboard, saved with the match.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScoreEdits {
    /// Home team as shown (replaces the log's).
    pub home: Option<Team>,
    /// Away team as shown.
    pub away: Option<Team>,
    /// Every score event, replacing the log's when set.
    pub scores: Option<Vec<LogEvent>>,
}

/// `#rrggbb` (or `rrggbb`) to RGB.
pub fn parse_color(s: &str) -> Option<[u8; 3]> {
    let h = s.trim().trim_start_matches('#');
    if h.len() != 6 || !h.is_ascii() {
        return None;
    }
    let v = u32::from_str_radix(h, 16).ok()?;
    Some([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

/// A name cut to [`NAME_MAX_CHARS`], trimmed.
pub fn clamp_name(name: &str) -> String {
    name.trim().chars().take(NAME_MAX_CHARS).collect::<String>()
}

/// The teams as shown: the user's edits, else the log's.
pub fn teams(entry: &GameLogEntry) -> (Team, Team) {
    let edits = &entry.scoreboard;
    (
        edits.home.clone().unwrap_or_else(|| entry.log.home.clone()),
        edits.away.clone().unwrap_or_else(|| entry.log.away.clone()),
    )
}

/// The score events in effect (edited, else the log's), in time order.
pub fn score_events(entry: &GameLogEntry) -> Vec<LogEvent> {
    let mut events: Vec<LogEvent> = match &entry.scoreboard.scores {
        Some(edited) => edited.clone(),
        None => entry
            .log
            .events
            .iter()
            .filter(|e| e.kind == "score")
            .cloned()
            .collect(),
    };
    events.sort_by_key(|e| e.ms);
    events
}

/// Add one event's points to a running score.
pub fn add_points(score: (i32, i32), e: &LogEvent) -> (i32, i32) {
    let p = e.points.unwrap_or(0);
    match e.team.as_deref() {
        Some("home") => (score.0 + p, score.1),
        Some("away") => (score.0, score.1 + p),
        _ => score,
    }
}

/// The score from a timeline time on: `(from_secs, (home, away))`.
pub type ScoreChange = (f64, (i32, i32));

/// The score over the timeline: `(from_secs, (home, away))`, starting
/// with 0-0 at 0 s, plus how many scores fell outside every placed
/// recording (they still count toward the later totals).
pub fn score_changes(events: &[LogEvent], recs: &[Recording]) -> (Vec<ScoreChange>, usize) {
    let mut out = vec![(0.0, (0, 0))];
    let mut score = (0, 0);
    let mut unplaced = 0;
    for e in events {
        score = add_points(score, e);
        match timeline_secs(recs, e.ms as f64) {
            Some(secs) => out.push((secs.max(0.0), score)),
            None => unplaced += 1,
        }
    }
    // Recordings placed out of order could put later scores earlier.
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    (out, unplaced)
}

/// The score showing at timeline `secs`.
pub fn score_at(changes: &[ScoreChange], secs: f64) -> (i32, i32) {
    let n = changes.partition_point(|(t, _)| *t <= secs);
    n.checked_sub(1).map(|i| changes[i].1).unwrap_or((0, 0))
}

/// Phone time for timeline `secs`, through the recording playing then.
pub fn phone_ms_at(recs: &[Recording], secs: f64) -> Option<i64> {
    recs.iter().find_map(|r| {
        let phone = r.phone_ms?;
        (secs >= r.start_secs && secs <= r.start_secs + r.secs)
            .then(|| (phone + r.real_ms_to(secs)).round() as i64)
    })
}

/// One team as drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct Side {
    /// Name (cut to [`NAME_MAX_CHARS`]).
    pub name: String,
    /// Team color.
    pub color: Option<[u8; 3]>,
}

impl Side {
    /// A team from the log as drawn.
    pub fn of(team: &Team) -> Self {
        let name = clamp_name(team.label());
        Self {
            name: if name.is_empty() { "?".into() } else { name },
            color: parse_color(&team.color),
        }
    }
}

const FONT_BYTES: &[u8] = include_bytes!("../assets/fonts/DejaVuSans.ttf");

fn font() -> &'static FontRef<'static> {
    static FONT: OnceLock<FontRef<'static>> = OnceLock::new();
    FONT.get_or_init(|| FontRef::try_from_slice(FONT_BYTES).expect("bundled font parses"))
}

/// A premultiplied RGBA canvas, `f32` per channel.
struct Canvas {
    w: usize,
    h: usize,
    px: Vec<[f32; 4]>,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            px: vec![[0.0; 4]; w * h],
        }
    }

    /// Paint `rgb` at `alpha` (times each pixel's coverage) over the canvas.
    fn paint(&mut self, cover: &[f32], rgb: [u8; 3], alpha: f32) {
        let c = rgb.map(|v| f32::from(v) / 255.0);
        for (p, &k) in self.px.iter_mut().zip(cover) {
            let a = (k * alpha).clamp(0.0, 1.0);
            if a <= 0.0 {
                continue;
            }
            for i in 0..3 {
                p[i] = c[i] * a + p[i] * (1.0 - a);
            }
            p[3] = a + p[3] * (1.0 - a);
        }
    }

    /// Straight-alpha sRGB bytes.
    fn into_rgba(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.w * self.h * 4);
        for p in self.px {
            let a = p[3];
            for &v in &p[..3] {
                let s = if a > 0.0 { v / a } else { 0.0 };
                out.push((s.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            out.push((a.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        out
    }
}

/// Coverage of a rounded rectangle (anti-aliased edge), clipped to
/// `x0..x1` when given.
fn rounded_rect(
    w: usize,
    h: usize,
    rect: [f32; 4],
    radius: f32,
    clip_x: Option<(f32, f32)>,
) -> Vec<f32> {
    let [rx, ry, rw, rh] = rect;
    let r = radius.min(rw / 2.0).min(rh / 2.0);
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            if let Some((a, b)) = clip_x
                && (px < a || px >= b)
            {
                continue;
            }
            // Signed distance to the rounded rectangle.
            let qx = (px - (rx + rw / 2.0)).abs() - (rw / 2.0 - r);
            let qy = (py - (ry + rh / 2.0)).abs() - (rh / 2.0 - r);
            let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
            let d = outside + qx.max(qy).min(0.0) - r;
            out[y * w + x] = (0.5 - d).clamp(0.0, 1.0);
        }
    }
    out
}

/// Three box blurs of `radius` (close to a Gaussian).
fn blur(cover: &mut [f32], w: usize, h: usize, radius: usize) {
    if radius == 0 {
        return;
    }
    let mut tmp = vec![0.0; cover.len()];
    for _ in 0..3 {
        for (line, stride, len, count) in [(w, 1, w, h), (1, w, h, w)] {
            for i in 0..count {
                let base = i * line;
                let get = |k: isize, c: &[f32]| {
                    let k = k.clamp(0, len as isize - 1) as usize;
                    c[base + k * stride]
                };
                let mut sum: f32 = (-(radius as isize)..=radius as isize)
                    .map(|k| get(k, cover))
                    .sum();
                let n = (2 * radius + 1) as f32;
                for k in 0..len {
                    tmp[base + k * stride] = sum / n;
                    sum += get(k as isize + radius as isize + 1, cover)
                        - get(k as isize - radius as isize, cover);
                }
            }
            cover.copy_from_slice(&tmp);
        }
    }
}

/// Grow coverage by `r` pixels (synthetic bold).
fn dilate(cover: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return cover.to_vec();
    }
    let mut out = cover.to_vec();
    for y in 0..h {
        for x in 0..w {
            let mut m = cover[y * w + x];
            for dy in -(r as isize)..=r as isize {
                for dx in -(r as isize)..=r as isize {
                    if dx * dx + dy * dy > (r * r) as isize {
                        continue;
                    }
                    let (xx, yy) = (x as isize + dx, y as isize + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                        m = m.max(cover[yy as usize * w + xx as usize]);
                    }
                }
            }
            out[y * w + x] = m;
        }
    }
    out
}

/// Width of `text` at `px`, pixels.
fn text_width(text: &str, px: f32) -> f32 {
    let f = font().as_scaled(PxScale::from(px));
    let mut width = 0.0;
    let mut prev = None;
    for ch in text.chars() {
        let id = f.glyph_id(ch);
        if let Some(p) = prev {
            width += f.kern(p, id);
        }
        width += f.h_advance(id);
        prev = Some(id);
    }
    width
}

/// Coverage of `text` with its left end at `x` and its capitals centered
/// on `cy`.
fn text_cover(w: usize, h: usize, text: &str, px: f32, x: f32, cy: f32) -> Vec<f32> {
    let f = font().as_scaled(PxScale::from(px));
    let cap = f
        .outline_glyph(f.scaled_glyph('H'))
        .map(|g| g.px_bounds().height())
        .unwrap_or(px * 0.72);
    let baseline = cy + cap / 2.0;
    let mut out = vec![0.0; w * h];
    let mut pen = x;
    let mut prev = None;
    for ch in text.chars() {
        let id = f.glyph_id(ch);
        if let Some(p) = prev {
            pen += f.kern(p, id);
        }
        let glyph = id.with_scale_and_position(PxScale::from(px), ab_glyph::point(pen, baseline));
        pen += f.h_advance(id);
        prev = Some(id);
        let Some(outline) = font().outline_glyph(glyph) else {
            continue;
        };
        let b = outline.px_bounds();
        outline.draw(|gx, gy, c| {
            let (xx, yy) = (b.min.x as i64 + gx as i64, b.min.y as i64 + gy as i64);
            if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                let o = &mut out[yy as usize * w + xx as usize];
                *o = (*o + c).min(1.0);
            }
        });
    }
    out
}

fn luma(c: [u8; 3]) -> f32 {
    0.299 * f32::from(c[0]) + 0.587 * f32::from(c[1]) + 0.114 * f32::from(c[2])
}

/// Draw the scoreboard for `score` on a `frame_w` x `frame_h` frame.
pub fn render(
    style: &ScoreboardStyle,
    home: &Side,
    away: &Side,
    score: (i32, i32),
    frame_w: u32,
    frame_h: u32,
) -> Result<OverlayImage, String> {
    let style = style.sanitized();
    let k = frame_h.max(1) as f32 / 1080.0 * style.size / 100.0;
    let name_px = 40.0 * k;
    let score_px = 48.0 * k;
    let pad = 20.0 * k;
    let gap = 22.0 * k;
    let chip = if style.team_colors { 12.0 * k } else { 0.0 };
    let bar_h = (70.0 * k).round();
    let radius = 12.0 * k;
    let margin = 40.0 * k;
    let shadow_room = if style.shadow { (16.0 * k).ceil() } else { 0.0 };

    let (hs, as_) = (score.0.to_string(), score.1.to_string());
    let parts = [
        (home.name.as_str(), name_px),
        (hs.as_str(), score_px),
        ("\u{2013}", score_px),
        (as_.as_str(), score_px),
        (away.name.as_str(), name_px),
    ];
    let widths: Vec<f32> = parts.iter().map(|(t, s)| text_width(t, *s)).collect();
    let content: f32 = widths.iter().sum::<f32>() + gap * (parts.len() - 1) as f32;
    let bar_w = (content + 2.0 * (pad + chip)).round();

    let w = (bar_w + 2.0 * shadow_room) as usize;
    let h = (bar_h + 2.0 * shadow_room) as usize;
    let mut canvas = Canvas::new(w, h);
    let bar = [shadow_room, shadow_room, bar_w, bar_h];
    let text_rgb = parse_color(&style.text_color).unwrap_or([255; 3]);
    let box_rgb = parse_color(&style.box_color).unwrap_or([16, 16, 20]);

    if style.shadow {
        let off = (3.0 * k, 5.0 * k);
        let mut s = rounded_rect(
            w,
            h,
            [bar[0] + off.0, bar[1] + off.1, bar[2], bar[3]],
            radius,
            None,
        );
        blur(&mut s, w, h, (5.0 * k).round().max(1.0) as usize);
        canvas.paint(&s, [0, 0, 0], 0.45 * style.box_opacity.max(0.3));
    }
    canvas.paint(
        &rounded_rect(w, h, bar, radius, None),
        box_rgb,
        style.box_opacity,
    );
    if style.team_colors {
        for (side, from, to) in [
            (home, bar[0], bar[0] + chip),
            (away, bar[0] + bar_w - chip, bar[0] + bar_w),
        ] {
            let Some(mut c) = side.color else { continue };
            // A team color close to the box would vanish: lighten it.
            if (luma(c) - luma(box_rgb)).abs() < 40.0 {
                c = c.map(|v| (f32::from(v) + (255.0 - f32::from(v)) * 0.45) as u8);
            }
            let cover = rounded_rect(w, h, bar, radius, Some((from, to)));
            canvas.paint(&cover, c, 1.0);
        }
    }

    let cy = bar[1] + bar_h / 2.0;
    let bold = (k * 1.2).round() as usize;
    let mut x = bar[0] + chip + pad;
    let dim = text_rgb.map(|v| (f32::from(v) * 0.85) as u8);
    for (i, ((text, px), width)) in parts.iter().zip(&widths).enumerate() {
        let mut cover = text_cover(w, h, text, *px, x, cy);
        cover = dilate(&cover, w, h, bold);
        if style.shadow {
            let o = (2.0 * k).round().max(1.0) as usize;
            let mut shadow = vec![0.0; w * h];
            for y in 0..h.saturating_sub(o) {
                for xx in 0..w.saturating_sub(o) {
                    shadow[(y + o) * w + xx + o] = cover[y * w + xx];
                }
            }
            canvas.paint(&shadow, [0, 0, 0], 0.6);
        }
        let rgb = match i {
            0 | 4 => dim,
            2 => text_rgb.map(|v| (f32::from(v) * 0.6) as u8),
            _ => text_rgb,
        };
        canvas.paint(&cover, rgb, 1.0);
        x += width + gap;
    }

    let (fw, fh) = (frame_w as f32, frame_h as f32);
    let box_x = match style.position {
        Position::TopLeft | Position::BottomLeft => margin,
        Position::TopCenter | Position::BottomCenter => (fw - bar_w) / 2.0,
        Position::TopRight | Position::BottomRight => fw - margin - bar_w,
    };
    let box_y = match style.position {
        Position::TopLeft | Position::TopCenter | Position::TopRight => margin,
        _ => fh - margin - bar_h,
    };
    OverlayImage::new(
        (box_x - shadow_room).round() as i32,
        (box_y - shadow_room).round() as i32,
        w as u32,
        h as u32,
        canvas.into_rgba(),
    )
}

/// The export's overlay: one image per score change.
pub fn overlay_track(
    style: &ScoreboardStyle,
    entry: &GameLogEntry,
    frame_w: u32,
    frame_h: u32,
) -> Result<OverlayTrack, String> {
    let (home, away) = teams(entry);
    let (home, away) = (Side::of(&home), Side::of(&away));
    let (changes, _) = score_changes(&score_events(entry), &entry.recordings);
    let mut cache: std::collections::HashMap<(i32, i32), Arc<OverlayImage>> = Default::default();
    let mut entries = Vec::with_capacity(changes.len());
    for (secs, score) in changes {
        let image = match cache.get(&score) {
            Some(img) => img.clone(),
            None => {
                let img = Arc::new(render(style, &home, &away, score, frame_w, frame_h)?);
                cache.insert(score, img.clone());
                img
            }
        };
        entries.push((secs, Some(image)));
    }
    OverlayTrack::new(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game_log::Placed;

    fn score(ms: i64, team: &str, points: i32) -> LogEvent {
        LogEvent {
            ms,
            kind: "score".into(),
            team: Some(team.into()),
            points: Some(points),
        }
    }

    fn rec(start_secs: f64, secs: f64, phone_ms: f64) -> Recording {
        Recording {
            start_secs,
            secs,
            real_secs: None,
            clock_ms: None,
            tones: vec![],
            phone_ms: Some(phone_ms),
            placed: Placed::Tone,
        }
    }

    #[test]
    fn colors_parse() {
        assert_eq!(parse_color("#ff8000"), Some([255, 128, 0]));
        assert_eq!(parse_color("00ff00"), Some([0, 255, 0]));
        assert_eq!(parse_color("#fff"), None);
        assert_eq!(parse_color("#gg0000"), None);
    }

    #[test]
    fn names_are_cut_to_the_limit() {
        let long = "Riverside Hawks Under Twelve Blue";
        assert_eq!(clamp_name(long).chars().count(), NAME_MAX_CHARS);
        assert_eq!(clamp_name("  PHE "), "PHE");
    }

    #[test]
    fn scores_run_up_on_the_timeline() {
        // One recording: timeline 100 s is phone 1_000_000 ms.
        let recs = [rec(100.0, 600.0, 1_000_000.0)];
        let events = [
            score(1_010_000, "home", 2),
            score(1_020_000, "away", 3),
            score(5_000_000, "home", 1), // after the recording: unplaced
            score(1_030_000, "home", 2),
        ];
        let mut sorted = events.to_vec();
        sorted.sort_by_key(|e| e.ms);
        let (changes, unplaced) = score_changes(&sorted, &recs);
        assert_eq!(unplaced, 1);
        assert_eq!(
            changes,
            vec![
                (0.0, (0, 0)),
                (110.0, (2, 0)),
                (120.0, (2, 3)),
                (130.0, (4, 3))
            ]
        );
        assert_eq!(score_at(&changes, 50.0), (0, 0));
        assert_eq!(score_at(&changes, 125.0), (2, 3));
        assert_eq!(phone_ms_at(&recs, 110.0), Some(1_010_000));
        assert_eq!(phone_ms_at(&recs, 50.0), None);
    }

    #[test]
    fn style_is_sanitized() {
        let s = ScoreboardStyle {
            size: 900.0,
            text_color: "red".into(),
            box_opacity: f32::NAN,
            ..Default::default()
        }
        .sanitized();
        assert_eq!(s.size, 200.0);
        assert_eq!(s.text_color, "#ffffff");
        assert_eq!(s.box_opacity, 0.8);
    }

    #[test]
    fn bar_sits_where_asked_and_scales_with_the_frame() {
        let home = Side {
            name: "PHE".into(),
            color: Some([255, 0, 0]),
        };
        let away = Side {
            name: "100".into(),
            color: Some([0, 0, 0]),
        };
        let style = ScoreboardStyle::default();
        let img = render(&style, &home, &away, (24, 18), 1920, 1080).unwrap();
        // Bottom center: centered, near the bottom, inside the frame.
        let mid = img.x() + img.width() as i32 / 2;
        assert!((mid - 960).abs() <= 1, "centered: {mid}");
        assert!(img.y() + img.height() as i32 <= 1080);
        assert!(img.y() > 900);
        // Some of it is opaque (box and text), the corners clear.
        assert!(img.rgba().chunks(4).any(|p| p[3] > 200));
        assert_eq!(img.rgba()[3], 0);
        // Twice the frame height: twice the size.
        let big = render(&style, &home, &away, (24, 18), 3840, 2160).unwrap();
        let ratio = big.width() as f32 / img.width() as f32;
        assert!((ratio - 2.0).abs() < 0.05, "{ratio}");
        // Top left.
        let tl = render(
            &ScoreboardStyle {
                position: Position::TopLeft,
                ..style
            },
            &home,
            &away,
            (0, 0),
            1920,
            1080,
        )
        .unwrap();
        assert!(tl.x() < 60 && tl.y() < 60);
    }

    #[test]
    fn a_longer_name_makes_a_wider_bar() {
        let style = ScoreboardStyle::default();
        let side = |n: &str| Side {
            name: n.into(),
            color: None,
        };
        let short = render(&style, &side("PHE"), &side("100"), (0, 0), 1920, 1080).unwrap();
        let long = render(
            &style,
            &side("Phenoms"),
            &side("100% Basketball"),
            (0, 0),
            1920,
            1080,
        )
        .unwrap();
        assert!(long.width() > short.width() + 200);
    }
}
