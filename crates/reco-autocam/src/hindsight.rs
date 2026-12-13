//! Hindsight ball path: choose the ball's path through a whole run of
//! saved detections at once, instead of the frame-by-frame greedy
//! choice the live ball tracker makes.
//!
//! Every ball detection (both cameras, mapped to panorama angles) at
//! every detection step is a candidate. The chosen path is the
//! highest-scoring sequence of candidates in time order, found by
//! dynamic programming over the steps:
//!
//! - **Node score**: confidence above [`BallPathConfig::conf_offset`]
//!   counts for the path, a weak detection barely; a detection that has
//!   stayed in one place a long time counts against it
//!   ([`still`](BallPathConfig::still_free_secs)), more so with no player
//!   near (a spare ball by the line, an old ball after play resumed with
//!   another). A detection outside the field mask that stays put longer
//!   than [`outside_still_max_secs`](BallPathConfig::outside_still_max_secs)
//!   is never the ball: a spare ball by the bench, even with players
//!   sitting next to it. Nor is one that never links to play: outside
//!   detections only count when a ball in the field is seen close by
//!   just before or after them (a ball held for an inbound, a high ball
//!   over the mask's edge). Near a marked hoop a looser rule also admits
//!   a ball that is joined to one in the field by a chain of sightings
//!   (see [`link_hoop_balls`]): a shot or rebound can be outside for
//!   seconds.
//! - **Moves**: between two candidates up to
//!   [`max_gap_secs`](BallPathConfig::max_gap_secs) apart the ball may
//!   move at most [`max_speed_rad_s`](BallPathConfig::max_speed_rad_s)
//!   (plus [`jump_slack_rad`](BallPathConfig::jump_slack_rad)); anything
//!   else needs a *restart* (the ball left view and came back somewhere
//!   else, a throw-in, a new ball), which costs
//!   [`restart_cost`](BallPathConfig::restart_cost).
//! - **Gaps** between path steps cost
//!   [`gap_cost_per_sec`](BallPathConfig::gap_cost_per_sec), so the path
//!   prefers to stay with a ball it keeps seeing.
//!
//! The result is one chosen candidate (or none) per step.

/// One ball detection at a step, in panorama angles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathCand {
    /// Panorama yaw, radians.
    pub yaw: f32,
    /// Panorama pitch, radians.
    pub pitch: f32,
    /// Detection confidence.
    pub conf: f32,
    /// Outside the field mask (the continuation class).
    pub outside: bool,
    /// Marked "not the ball" by the user: the index of the mark covering
    /// it (see [`reject_tracks`]). Never on the path.
    pub rejected: Option<usize>,
    /// For a detection outside the field mask: whether it is near a
    /// marked hoop, and what that makes of it.
    pub hoop: HoopBall,
}

/// What being near a marked hoop makes of a detection outside the field
/// mask (see [`link_hoop_balls`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HoopBall {
    /// Not near a hoop: the rules for outside detections apply.
    #[default]
    No,
    /// Near a hoop and near the field: admitted when linked, else the
    /// rules for outside detections apply.
    NearField,
    /// Near a hoop but away from the field: admitted only when linked.
    HoopOnly,
    /// Near a hoop and joined to a ball in the field by a chain of
    /// sightings: may be the ball.
    Linked,
}

/// One detection step: its time, ball candidates and player positions.
#[derive(Debug, Clone, Default)]
pub struct PathStep {
    /// Source time, seconds.
    pub t: f64,
    /// Ball candidates.
    pub cands: Vec<PathCand>,
    /// Player positions (yaw, pitch), radians, for the stationary rule.
    pub players: Vec<(f32, f32)>,
}

/// Tuning for [`choose_ball_path`].
#[derive(Debug, Clone, PartialEq)]
pub struct BallPathConfig {
    /// Confidence a detection needs before it adds to a path.
    pub conf_offset: f32,
    /// Fastest the ball may move between path steps, radians/second.
    pub max_speed_rad_s: f32,
    /// Allowance on top of the speed limit (detection jitter), radians.
    pub jump_slack_rad: f32,
    /// Longest gap a move may bridge; longer needs a restart, seconds.
    pub max_gap_secs: f64,
    /// Cost per second between path steps with no detection on the path.
    pub gap_cost_per_sec: f32,
    /// Cost of a restart: picking the ball up somewhere unrelated.
    pub restart_cost: f32,
    /// A detection seen in one place (within `still_radius_rad`) for up
    /// to this long is not penalised, seconds (set pieces, a held ball).
    pub still_free_secs: f64,
    /// Radius within which repeated detections count as one place.
    pub still_radius_rad: f32,
    /// Penalty per second of stillness beyond `still_free_secs`.
    pub still_cost_per_sec: f32,
    /// A player within this distance halves the stillness penalty.
    pub still_player_rad: f32,
    /// Extra penalty factor for a still detection outside the field.
    pub still_outside_factor: f32,
    /// A detection outside the field mask that stays in one place this
    /// long (seconds) is left out of the path altogether. Long enough
    /// for a held inbound or throw-in.
    pub outside_still_max_secs: f64,
    /// Longest gap in sightings (seconds) that still counts as the same
    /// stillness outside the field mask: a spare ball is often seen only
    /// now and then.
    pub outside_still_gap_secs: f64,
    /// An outside detection counts only if a ball inside the field is
    /// seen this soon (seconds) before or after the outside sightings at
    /// that place...
    pub outside_link_secs: f64,
    /// ...and within this distance of it, radians.
    pub outside_link_rad: f32,
    /// Near a hoop: the longest time between sightings (seconds) that
    /// still joins them in a chain, see [`link_hoop_balls`].
    pub hoop_link_secs: f64,
    /// Near a hoop: the farthest apart two joined sightings may be,
    /// radians, however fast the ball.
    pub hoop_link_rad: f32,
    /// Near a hoop: a spot that has a ball for more than this many
    /// seconds in all within [`hoop_spot_window_secs`](Self::hoop_spot_window_secs)
    /// is not the ball (a spare ball, the hoop itself).
    pub hoop_spot_max_secs: f64,
    /// Time before and after a sighting over which its spot is judged.
    pub hoop_spot_window_secs: f64,
}

impl Default for BallPathConfig {
    fn default() -> Self {
        Self {
            conf_offset: 0.10,
            max_speed_rad_s: 60.0_f32.to_radians(),
            jump_slack_rad: 3.0_f32.to_radians(),
            max_gap_secs: 2.0,
            gap_cost_per_sec: 0.5,
            restart_cost: 1.5,
            still_free_secs: 3.0,
            still_radius_rad: 1.0_f32.to_radians(),
            still_cost_per_sec: 0.15,
            still_player_rad: 3.0_f32.to_radians(),
            still_outside_factor: 2.0,
            outside_still_max_secs: 6.0,
            outside_still_gap_secs: 5.0,
            outside_link_secs: 1.0,
            outside_link_rad: 15.0_f32.to_radians(),
            hoop_link_secs: 1.0,
            hoop_link_rad: 25.0_f32.to_radians(),
            hoop_spot_max_secs: 5.0,
            hoop_spot_window_secs: 60.0,
        }
    }
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// The run of steps around `i` that have a candidate within `r` of
/// candidate `c`, allowing gaps of up to `max_gap` seconds: the first
/// and last step of the run.
fn still_run(steps: &[PathStep], i: usize, c: &PathCand, r: f32, max_gap: f64) -> (usize, usize) {
    let at = |j: usize| {
        steps[j]
            .cands
            .iter()
            .any(|d| dist((d.yaw, d.pitch), (c.yaw, c.pitch)) <= r)
    };
    let (mut first, mut last) = (i, i);
    let mut j = i;
    while j > 0 {
        j -= 1;
        if steps[j].t < steps[first].t - max_gap {
            break;
        }
        if at(j) {
            first = j;
        }
    }
    let mut j = i;
    while j + 1 < steps.len() {
        j += 1;
        if steps[j].t > steps[last].t + max_gap {
            break;
        }
        if at(j) {
            last = j;
        }
    }
    (first, last)
}

/// Whether a ball inside the field is seen within `secs` before step
/// `first` or after step `last`, within `rad` of `c`.
fn links_to_play(
    steps: &[PathStep],
    (first, last): (usize, usize),
    c: &PathCand,
    secs: f64,
    rad: f32,
) -> bool {
    let near = |j: usize| {
        steps[j]
            .cands
            .iter()
            .any(|d| !d.outside && dist((d.yaw, d.pitch), (c.yaw, c.pitch)) <= rad)
    };
    let before = (0..first)
        .rev()
        .take_while(|&j| steps[j].t >= steps[first].t - secs)
        .any(near);
    let after = (last + 1..steps.len())
        .take_while(|&j| steps[j].t <= steps[last].t + secs)
        .any(near);
    before || after
}

/// Find the balls near a hoop that are connected to play, and mark them
/// [`HoopBall::Linked`].
///
/// A ball in the field is connected. An outside sighting is connected
/// when a connected one is within
/// [`hoop_link_secs`](BallPathConfig::hoop_link_secs) of it, before or
/// after, no farther away than a ball can travel in that time - so a whole
/// shot and rebound is connected through its sightings, however long it
/// lasts. A spot that keeps having a ball (see
/// [`hoop_spot_max_secs`](BallPathConfig::hoop_spot_max_secs)) and a
/// detection marked "not the ball" never connect. Sightings away from the
/// hoop can carry the chain but are not themselves admitted by it.
///
/// Returns how many were linked.
pub fn link_hoop_balls(steps: &mut [PathStep], cfg: &BallPathConfig) -> usize {
    let hoop = |c: &PathCand| matches!(c.hoop, HoopBall::NearField | HoopBall::HoopOnly);
    if !steps.iter().any(|s| s.cands.iter().any(hoop)) {
        return 0;
    }
    // How long one sighting stands for: the usual time between steps.
    let mut gaps: Vec<f64> = steps.windows(2).map(|w| w[1].t - w[0].t).collect();
    gaps.sort_by(f64::total_cmp);
    let step_secs = gaps.get(gaps.len() / 2).copied().unwrap_or(0.0);

    /// What a candidate is to the chain.
    #[derive(Clone, Copy, PartialEq)]
    enum Link {
        Never,
        Open,
        Joined,
    }
    let pos = |c: &PathCand| (c.yaw, c.pitch);
    let crowded = |i: usize, c: &PathCand| {
        let from = steps.partition_point(|s| s.t < steps[i].t - cfg.hoop_spot_window_secs);
        let seen = steps[from..]
            .iter()
            .take_while(|s| s.t <= steps[i].t + cfg.hoop_spot_window_secs)
            .filter(|s| {
                s.cands
                    .iter()
                    .any(|d| dist(pos(d), pos(c)) <= cfg.still_radius_rad)
            })
            .count();
        seen as f64 * step_secs > cfg.hoop_spot_max_secs
    };
    let mut links: Vec<Vec<Link>> = steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            s.cands
                .iter()
                .map(|c| {
                    if c.rejected.is_some() {
                        Link::Never
                    } else if !c.outside {
                        Link::Joined
                    } else if crowded(i, c) {
                        Link::Never
                    } else {
                        Link::Open
                    }
                })
                .collect()
        })
        .collect();
    // A pass joins chains that reach play on one side in time; the third
    // catches those that turn around (out with one ball's track, back with
    // another sighting of it).
    for forward in [true, false, true] {
        for n in 0..steps.len() {
            let i = if forward { n } else { steps.len() - 1 - n };
            for k in 0..steps[i].cands.len() {
                if links[i][k] != Link::Open {
                    continue;
                }
                let joins = |j: usize| {
                    let dt = (steps[j].t - steps[i].t).abs();
                    let reach = (cfg.max_speed_rad_s * dt as f32 + cfg.still_radius_rad)
                        .min(cfg.hoop_link_rad);
                    steps[j].cands.iter().zip(&links[j]).any(|(d, l)| {
                        *l == Link::Joined && dist(pos(d), pos(&steps[i].cands[k])) <= reach
                    })
                };
                let near = |j: &usize| (steps[*j].t - steps[i].t).abs() <= cfg.hoop_link_secs;
                let joined = if forward {
                    (0..i).rev().take_while(near).any(joins)
                } else {
                    (i + 1..steps.len()).take_while(near).any(joins)
                };
                if joined {
                    links[i][k] = Link::Joined;
                }
            }
        }
    }
    let mut linked = 0;
    for (s, l) in steps.iter_mut().zip(&links) {
        for (c, l) in s.cands.iter_mut().zip(l) {
            if hoop(c) && *l == Link::Joined {
                c.hoop = HoopBall::Linked;
                linked += 1;
            }
        }
    }
    linked
}

/// How [`choose_ball_path`] sees one candidate before choosing the path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Assessment {
    /// Marked "not the ball" by the user.
    Rejected {
        /// The index of the mark covering it.
        mark: usize,
    },
    /// Outside the field mask and in one place longer than
    /// [`outside_still_max_secs`](BallPathConfig::outside_still_max_secs):
    /// never the ball.
    OutsideStill {
        /// How long it stayed in one place, seconds.
        still_secs: f64,
    },
    /// Outside the field mask with no ball in the field seen near it just
    /// before or after: never the ball.
    OutsideUnlinked,
    /// Near a marked hoop but away from the field, and not joined to a
    /// ball in the field (see [`link_hoop_balls`]): never the ball.
    HoopUnlinked,
    /// A candidate the path may use, with what it adds to a path.
    Scored {
        /// Confidence above the offset, less the stillness penalty.
        score: f32,
        /// How long it stayed in one place, seconds.
        still_secs: f64,
        /// The stillness penalty taken off the score.
        still_penalty: f32,
        /// A player was near it (halving the penalty).
        player_near: bool,
    },
}

/// How [`choose_ball_path`] scores candidate `c` of step `i`.
pub fn assess(steps: &[PathStep], i: usize, c: &PathCand, cfg: &BallPathConfig) -> Assessment {
    if let Some(mark) = c.rejected {
        return Assessment::Rejected { mark };
    }
    if c.outside && c.hoop == HoopBall::HoopOnly {
        return Assessment::HoopUnlinked;
    }
    // A ball near the hoop joined to play counts like one in the field.
    let outside = c.outside && c.hoop != HoopBall::Linked;
    let gap = if outside {
        cfg.outside_still_gap_secs
    } else {
        1.0
    };
    let run = still_run(steps, i, c, cfg.still_radius_rad, gap);
    let still = steps[run.1].t - steps[run.0].t;
    if outside {
        if still > cfg.outside_still_max_secs {
            return Assessment::OutsideStill { still_secs: still };
        }
        if !links_to_play(steps, run, c, cfg.outside_link_secs, cfg.outside_link_rad) {
            return Assessment::OutsideUnlinked;
        }
    }
    let player_near = steps[i]
        .players
        .iter()
        .any(|&p| dist(p, (c.yaw, c.pitch)) <= cfg.still_player_rad);
    let mut penalty = (still - cfg.still_free_secs).max(0.0) as f32 * cfg.still_cost_per_sec;
    if penalty > 0.0 {
        if player_near {
            penalty *= 0.5;
        }
        if outside {
            penalty *= cfg.still_outside_factor;
        }
    }
    Assessment::Scored {
        score: c.conf - cfg.conf_offset - penalty,
        still_secs: still,
        still_penalty: penalty,
        player_near,
    }
}

/// The ball path: for each step, the index of the chosen candidate or
/// `None`. See the [module docs](self).
pub fn choose_ball_path(steps: &[PathStep], cfg: &BallPathConfig) -> Vec<Option<usize>> {
    // Flatten candidates into nodes in time order.
    struct Node {
        step: usize,
        cand: usize,
        t: f64,
        pos: (f32, f32),
        score: f32,
    }
    let mut nodes: Vec<Node> = Vec::new();
    for (i, s) in steps.iter().enumerate() {
        for (k, c) in s.cands.iter().enumerate() {
            let Assessment::Scored { score, .. } = assess(steps, i, c, cfg) else {
                continue;
            };
            nodes.push(Node {
                step: i,
                cand: k,
                t: s.t,
                pos: (c.yaw, c.pitch),
                score,
            });
        }
    }
    let mut out = vec![None; steps.len()];
    if nodes.is_empty() {
        return out;
    }

    // best[v]: best path score ending at v (gap costs measured from the
    // start). Restarts use a running maximum of best[u] + gap * t_u over
    // earlier steps, so they cost O(1) each.
    let g = cfg.gap_cost_per_sec as f64;
    let t0 = nodes[0].t;
    let mut best = vec![f64::NEG_INFINITY; nodes.len()];
    let mut prev: Vec<Option<usize>> = vec![None; nodes.len()];
    let mut restart_best = f64::NEG_INFINITY; // max over finished steps of best[u] + g*t_u
    let mut restart_arg: Option<usize> = None;
    let mut window_start = 0;
    let mut step_start = 0;
    while step_start < nodes.len() {
        // Nodes of this step: [step_start, step_end).
        let mut step_end = step_start;
        while step_end < nodes.len() && nodes[step_end].step == nodes[step_start].step {
            step_end += 1;
        }
        // Earlier steps within the move window.
        while nodes[window_start].t < nodes[step_start].t - cfg.max_gap_secs {
            window_start += 1;
        }
        for v in step_start..step_end {
            let (tv, pv) = (nodes[v].t, nodes[v].pos);
            // Start fresh here: the time before is all gap.
            let mut b = -(tv - t0) * g;
            let mut arg = None;
            // Restart after any earlier step.
            if restart_arg.is_some() {
                let r = restart_best - g * tv - cfg.restart_cost as f64;
                if r > b {
                    b = r;
                    arg = restart_arg;
                }
            }
            // A plausible move from a recent node.
            for u in window_start..step_start {
                let dt = tv - nodes[u].t;
                let reach = cfg.max_speed_rad_s * dt as f32 + cfg.jump_slack_rad;
                if dist(nodes[u].pos, pv) > reach {
                    continue;
                }
                // One step apart costs nothing; longer gaps cost per second.
                let step_dt = steps
                    .get(nodes[u].step + 1)
                    .map_or(dt, |s| s.t - nodes[u].t);
                let cand = best[u] - (dt - step_dt).max(0.0) * g;
                if cand > b {
                    b = cand;
                    arg = Some(u);
                }
            }
            best[v] = b + nodes[v].score as f64;
            prev[v] = arg;
        }
        // These nodes can now be restarted from by later steps.
        for (u, n) in nodes.iter().enumerate().take(step_end).skip(step_start) {
            let r = best[u] + g * n.t;
            if r > restart_best {
                restart_best = r;
                restart_arg = Some(u);
            }
        }
        step_start = step_end;
    }

    // End anywhere: the time after the last path node is gap.
    let t_end = nodes.last().map_or(t0, |n| n.t);
    let mut end = None;
    // The empty path: all gap. Every path pays for the gaps from `t0`, so
    // this must too - a run spanning a long time (saved detections from
    // ranges far apart) would otherwise always prefer choosing no ball.
    let mut end_score = -(t_end - t0) * g;
    for (v, n) in nodes.iter().enumerate() {
        let s = best[v] - (t_end - n.t) * g;
        if s > end_score {
            end_score = s;
            end = Some(v);
        }
    }
    let mut v = end;
    while let Some(i) = v {
        out[nodes[i].step] = Some(nodes[i].cand);
        v = prev[i];
    }
    out
}

/// A ball detection the user marked "not the ball": the camera image
/// point (normalized `[0, 1]`) of a saved detection at a source time.
/// It and its whole track are left out of the ball path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NotBallMark {
    /// Source time, seconds.
    pub secs: f64,
    /// The camera it was seen in.
    pub camera: reco_core::detect::detector::CameraId,
    /// Box centre in the camera image, normalized.
    pub x: f32,
    /// See `x`.
    pub y: f32,
}

/// Longest gap (seconds) in sightings that still continues a rejected
/// track: an object is often missed for a while.
const TRACK_GAP_SECS: f64 = 5.0;
/// How far a rejected track may move between sightings: a little
/// jitter, plus a slow drift per second, capped so the track never
/// jumps to the real ball flying past.
const TRACK_SLACK_RAD: f32 = 1.5 * std::f32::consts::PI / 180.0;
const TRACK_SPEED_RAD_S: f32 = 10.0 * std::f32::consts::PI / 180.0;
const TRACK_MAX_RAD: f32 = 4.0 * std::f32::consts::PI / 180.0;
/// How near (radians) a mark must be to a candidate to pick it.
const MARK_PICK_RAD: f32 = 2.0 * std::f32::consts::PI / 180.0;
/// How near in time (seconds) a mark must be to a step.
const MARK_PICK_SECS: f64 = 0.25;

/// Mark the candidates the user said are not the ball, each with its
/// whole track: every candidate that continues it, before and after,
/// staying put or drifting slowly (a spare ball, a ball in a stand, a
/// bright shoe). `marks` are (seconds, panorama (yaw, pitch)) of a
/// detection the user picked; a mark with no candidate near it at a step
/// near its time (or a NaN position) is skipped. Candidates remember the (first) mark that
/// covers them by its index in `marks`. Returns how many were marked.
pub fn reject_tracks(steps: &mut [PathStep], marks: &[(f64, (f32, f32))]) -> usize {
    let mut marked = 0;
    for (m, &(secs, pos)) in marks.iter().enumerate() {
        let i = steps.partition_point(|s| s.t < secs);
        let seed = [i.checked_sub(1), Some(i)]
            .into_iter()
            .flatten()
            .filter(|&j| j < steps.len() && (steps[j].t - secs).abs() <= MARK_PICK_SECS)
            .flat_map(|j| {
                steps[j]
                    .cands
                    .iter()
                    .enumerate()
                    .map(move |(k, c)| (j, k, dist((c.yaw, c.pitch), pos)))
            })
            .filter(|&(_, _, d)| d <= MARK_PICK_RAD)
            .min_by(|a, b| a.2.total_cmp(&b.2));
        let Some((i, k, _)) = seed else {
            continue;
        };
        marked += reject_track(steps, i, k, m);
    }
    marked
}

/// Mark candidate `k` of step `i` and its track (see [`reject_tracks`]).
fn reject_track(steps: &mut [PathStep], i: usize, k: usize, mark: usize) -> usize {
    let mut marked = 0;
    if steps[i].cands[k].rejected.is_none() {
        steps[i].cands[k].rejected = Some(mark);
        marked += 1;
    }
    let start = (steps[i].t, (steps[i].cands[k].yaw, steps[i].cands[k].pitch));
    for forward in [true, false] {
        let (mut t, mut pos) = start;
        let order: Box<dyn Iterator<Item = usize>> = if forward {
            Box::new(i + 1..steps.len())
        } else {
            Box::new((0..i).rev())
        };
        for j in order {
            let dt = (steps[j].t - t).abs();
            if dt > TRACK_GAP_SECS {
                break;
            }
            let reach = (TRACK_SLACK_RAD + TRACK_SPEED_RAD_S * dt as f32).min(TRACK_MAX_RAD);
            let next = steps[j]
                .cands
                .iter()
                .enumerate()
                .map(|(k, c)| (k, dist((c.yaw, c.pitch), pos)))
                .filter(|&(_, d)| d <= reach)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((k, _)) = next {
                let c = &mut steps[j].cands[k];
                if c.rejected.is_none() {
                    c.rejected = Some(mark);
                    marked += 1;
                }
                t = steps[j].t;
                pos = (c.yaw, c.pitch);
            }
        }
    }
    marked
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = 2.0 / 30.0;

    fn deg(d: f32) -> f32 {
        d.to_radians()
    }

    fn cand(yaw_deg: f32, conf: f32) -> PathCand {
        PathCand {
            yaw: deg(yaw_deg),
            pitch: 0.0,
            conf,
            outside: false,
            rejected: None,
            hoop: HoopBall::No,
        }
    }

    /// `n` steps; `f(i)` gives each step's candidates.
    fn steps(n: usize, f: impl Fn(usize) -> Vec<PathCand>) -> Vec<PathStep> {
        (0..n)
            .map(|i| PathStep {
                t: i as f64 * DT,
                cands: f(i),
                players: Vec::new(),
            })
            .collect()
    }

    fn chosen_yaw(s: &[PathStep], path: &[Option<usize>], i: usize) -> Option<f32> {
        path[i].map(|k| s[i].cands[k].yaw.to_degrees())
    }

    #[test]
    fn follows_a_moving_ball_through_weak_false_hits() {
        // A ball moving 10 deg/s, with a weak hit far away now and then.
        let s = steps(150, |i| {
            let mut c = vec![cand(i as f32 * DT as f32 * 10.0, 0.6)];
            if i % 10 == 5 {
                c.push(cand(35.0, 0.16));
            }
            c
        });
        let path = choose_ball_path(&s, &BallPathConfig::default());
        // Never on a false hit; a few steps may be skipped where the ball
        // crosses the spot the false hits keep coming back to.
        let mut covered = 0;
        for i in 0..150 {
            if let Some(y) = chosen_yaw(&s, &path, i) {
                assert!(
                    (y - i as f32 * DT as f32 * 10.0).abs() < 0.1,
                    "step {i}: {y}"
                );
                covered += 1;
            }
        }
        assert!(covered >= 140, "covered {covered} of 150");
    }

    #[test]
    fn follows_the_ball_in_ranges_far_apart() {
        // Saved detections from two exports 40 minutes apart.
        let mut s = steps(100, |i| vec![cand(i as f32 * 0.1, 0.6)]);
        s.extend(
            steps(100, |i| vec![cand(20.0 - i as f32 * 0.1, 0.6)])
                .into_iter()
                .map(|mut st| {
                    st.t += 2400.0;
                    st
                }),
        );
        let path = choose_ball_path(&s, &BallPathConfig::default());
        let covered = path.iter().filter(|p| p.is_some()).count();
        assert!(covered >= 195, "covered {covered} of 200");
    }

    #[test]
    fn bridges_a_gap_where_the_ball_is_not_seen() {
        let s = steps(120, |i| {
            if (40..70).contains(&i) {
                vec![] // two seconds unseen (keeper, crowd)
            } else {
                vec![cand(i as f32 * 0.2, 0.5)]
            }
        });
        let path = choose_ball_path(&s, &BallPathConfig::default());
        assert!(path[..40].iter().all(Option::is_some));
        assert!(path[70..].iter().all(Option::is_some));
    }

    #[test]
    fn switches_to_the_new_ball_when_the_old_one_lies_still() {
        // An old ball lies still at -30 deg the whole time (kicked out of
        // play), detected well; from step 60 a new ball moves in play.
        let s = steps(300, |i| {
            let mut c = vec![PathCand {
                outside: true,
                ..cand(-30.0, 0.7)
            }];
            if i >= 60 {
                c.push(cand(5.0 + (i - 60) as f32 * 0.3, 0.5));
            }
            c
        });
        let path = choose_ball_path(&s, &BallPathConfig::default());
        // Once the new ball has been moving a while, the path is on it.
        for i in 120..300 {
            let y = chosen_yaw(&s, &path, i).expect("path on the moving ball");
            assert!(y > 0.0, "step {i} still on the old ball: {y}");
        }
    }

    #[test]
    fn a_spare_ball_by_the_bench_is_never_the_ball() {
        // A spare ball outside the field sits still at 0 deg, seen only
        // now and then (gaps over a second) with bench players next to
        // it. The real ball is in play at 30 deg but often unseen.
        let s: Vec<PathStep> = (0..600)
            .map(|i| {
                let mut cands = Vec::new();
                if i % 20 < 12 {
                    cands.push(PathCand {
                        outside: true,
                        ..cand(0.0, 0.6)
                    });
                }
                if i % 60 < 10 {
                    cands.push(cand(30.0 + (i % 7) as f32, 0.4));
                }
                PathStep {
                    t: i as f64 * DT,
                    cands,
                    players: vec![(deg(0.5), 0.0), (deg(30.0), 0.0)],
                }
            })
            .collect();
        let path = choose_ball_path(&s, &BallPathConfig::default());
        for i in 0..s.len() {
            if let Some(y) = chosen_yaw(&s, &path, i) {
                assert!(y > 20.0, "step {i} chose the spare ball");
            }
        }
    }

    #[test]
    fn a_brief_outside_ball_away_from_play_is_never_the_ball() {
        // Play is at 30 deg (ball seen now and then); a ball by the bench
        // at -10 deg is seen for 2 s with no ball in play near it.
        let s = steps(300, |i| {
            let mut c = Vec::new();
            if i % 40 < 5 {
                c.push(cand(30.0, 0.4));
            }
            if (100..130).contains(&i) {
                c.push(PathCand {
                    outside: true,
                    ..cand(-10.0, 0.7)
                });
            }
            c
        });
        let path = choose_ball_path(&s, &BallPathConfig::default());
        for i in 100..130 {
            if let Some(y) = chosen_yaw(&s, &path, i) {
                assert!(y > 20.0, "step {i} chose the bench ball");
            }
        }
    }

    #[test]
    fn a_ball_held_outside_briefly_is_still_followed() {
        // An inbound: the ball is held outside for 4 s, then comes in.
        let s = steps(300, |i| {
            if i < 60 {
                vec![PathCand {
                    outside: true,
                    ..cand(-40.0, 0.6)
                }]
            } else {
                vec![cand(-40.0 + (i - 60) as f32 * 0.3, 0.6)]
            }
        });
        let path = choose_ball_path(&s, &BallPathConfig::default());
        assert!(path[..60].iter().all(Option::is_some));
    }

    #[test]
    fn restarts_where_the_ball_comes_back_into_play() {
        // The ball goes out on the left, is unseen for 6 s, and the
        // throw-in comes back from 20 deg further along the line.
        let s = steps(400, |i| {
            if i < 100 {
                vec![cand(i as f32 * 0.4, 0.6)]
            } else if i < 190 {
                vec![]
            } else {
                vec![cand(60.0 - (i - 190) as f32 * 0.3, 0.6)]
            }
        });
        let path = choose_ball_path(&s, &BallPathConfig::default());
        assert!(path[..100].iter().all(Option::is_some));
        assert!(path[190..].iter().all(Option::is_some));
    }

    #[test]
    fn a_marked_spare_ball_and_its_track_leave_the_path() {
        // A strong spare ball sits (jittering) at -20 deg throughout; the
        // real, weaker ball moves from 10 deg. Marked once, all of the
        // spare ball is out.
        let mut s = steps(300, |i| {
            let mut c = vec![cand(-20.0 + (i % 3) as f32 * 0.05, 0.9)];
            if i >= 30 {
                c.push(cand(10.0 + (i - 30) as f32 * 0.05, 0.4));
            }
            c
        });
        let marked = reject_tracks(&mut s, &[(100.0 * DT, (deg(-20.0), 0.0))]);
        assert_eq!(marked, 300, "the whole still track");
        let path = choose_ball_path(&s, &BallPathConfig::default());
        for i in 0..300 {
            let y = chosen_yaw(&s, &path, i);
            assert!(y.is_none_or(|y| y > 0.0), "step {i} chose {y:?}");
        }
        assert!(chosen_yaw(&s, &path, 200).is_some());
    }

    #[test]
    fn a_rejected_track_does_not_jump_to_the_ball() {
        // The real ball flies past the marked one: it stays on the path.
        let mut s = steps(60, |i| {
            vec![
                cand(0.0, 0.6),
                cand(-30.0 + i as f32 * 1.0, 0.6), // passes 0 at i = 30
            ]
        });
        reject_tracks(&mut s, &[(0.0, (0.0, 0.0))]);
        let moving_rejected = s.iter().filter(|st| st.cands[1].rejected.is_some()).count();
        assert!(
            moving_rejected <= 4,
            "{moving_rejected} moving ball steps rejected"
        );
        assert!(s.iter().all(|st| st.cands[0].rejected == Some(0)));
    }

    #[test]
    fn a_mark_with_nothing_near_does_nothing() {
        let mut s = steps(10, |_| vec![cand(0.0, 0.6)]);
        assert_eq!(reject_tracks(&mut s, &[(0.0, (deg(30.0), 0.0))]), 0);
        assert_eq!(reject_tracks(&mut s, &[(5.0, (0.0, 0.0))]), 0);
        assert_eq!(reject_tracks(&mut s, &[(0.0, (f32::NAN, f32::NAN))]), 0);
    }

    /// A ball `yaw_deg` / `pitch_deg` from the hoop's middle, outside.
    fn high(yaw_deg: f32, pitch_deg: f32, hoop: HoopBall) -> PathCand {
        PathCand {
            pitch: deg(pitch_deg),
            outside: true,
            hoop,
            ..cand(yaw_deg, 0.8)
        }
    }

    #[test]
    fn a_long_shot_near_the_hoop_is_followed_only_through_its_chain() {
        // On the court to 2 s, 4 s in the air round the hoop, back down.
        let shot = |hoop: HoopBall| {
            steps(120, move |i| {
                let t = i as f64 * DT;
                if (2.0..6.0).contains(&t) {
                    let a = (t - 2.0) as f32 * 3.0;
                    vec![high(4.0 * a.cos(), 8.0 + 3.0 * a.sin(), hoop)]
                } else {
                    vec![cand(3.0 + (i % 7) as f32, 0.8)]
                }
            })
        };
        let cfg = BallPathConfig::default();
        let in_air = |s: &[PathStep]| {
            let path = choose_ball_path(s, &cfg);
            (31..89).filter(|&i| path[i].is_some()).count()
        };
        let mut s = shot(HoopBall::HoopOnly);
        assert_eq!(in_air(&s), 0, "not linked yet");
        assert_eq!(link_hoop_balls(&mut s, &cfg), 60);
        assert_eq!(in_air(&s), 58, "the whole shot");
        // Away from a hoop nothing is linked.
        assert_eq!(link_hoop_balls(&mut shot(HoopBall::No), &cfg), 0);
    }

    #[test]
    fn balls_near_the_hoop_without_play_never_count() {
        let cfg = BallPathConfig::default();
        // Play is 60 deg away: someone tosses a ball at the other basket.
        let mut s = steps(90, |i| {
            vec![
                cand(60.0 + (i % 5) as f32, 0.5),
                high((i % 9) as f32, 8.0, HoopBall::HoopOnly),
            ]
        });
        assert_eq!(link_hoop_balls(&mut s, &cfg), 0);
        assert_eq!(
            assess(&s, 40, &s[40].cands[1], &cfg),
            Assessment::HoopUnlinked
        );
        assert!(choose_ball_path(&s, &cfg).iter().all(|c| *c == Some(0)));
        // The net is taken for a ball for most of the time, with play
        // right below it: a spot that always has one is not the ball.
        let mut s = steps(150, |i| {
            vec![
                cand((i % 5) as f32, 0.5),
                high(0.0, 8.0, HoopBall::HoopOnly),
            ]
        });
        assert_eq!(link_hoop_balls(&mut s, &cfg), 0);
        // A marked one does not link either.
        let mut s = steps(30, |i| {
            vec![
                cand((i % 5) as f32, 0.5),
                PathCand {
                    rejected: Some(0),
                    ..high((i % 9) as f32, 8.0, HoopBall::NearField)
                },
            ]
        });
        assert_eq!(link_hoop_balls(&mut s, &cfg), 0);
    }
}
