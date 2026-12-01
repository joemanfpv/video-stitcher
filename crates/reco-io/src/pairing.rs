//! Pairing decoded frames of the two cameras by a sync plan (see
//! [`reco_core::sync`]), shared by every decode path.

use reco_core::sync::SyncCursor;
use std::sync::mpsc::Receiver;

/// Pair frames from two decoders: before each pair, drop the frames the
/// plan skips (the base offset at the start, a few at each change), then
/// hand the pair to `send`. Stops when either input ends or `send`
/// returns false. `label` names the decode path in the log.
pub(crate) fn pair_by_plan<L, R>(
    left_rx: &Receiver<L>,
    right_rx: &Receiver<R>,
    mut cursor: SyncCursor,
    label: &str,
    mut send: impl FnMut(L, R) -> bool,
) {
    let mut first = true;
    loop {
        let (l, r) = cursor.skips();
        if l > 0 || r > 0 {
            for _ in 0..l {
                if left_rx.recv().is_err() {
                    return;
                }
            }
            for _ in 0..r {
                if right_rx.recv().is_err() {
                    return;
                }
            }
            cursor.skipped(l, r);
            let (lp, rp) = cursor.positions();
            if first {
                log::debug!("{label}: sync offset: skipped {l} left / {r} right frames");
            } else {
                log::info!(
                    "{label}: sync change: skipped {l} left / {r} right frames (now left \
                     frame {lp}, right frame {rp})"
                );
            }
        }
        first = false;
        let (Ok(left), Ok(right)) = (left_rx.recv(), right_rx.recv()) else {
            return;
        };
        if !send(left, right) {
            return;
        }
        cursor.paired();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::sync::SyncPlan;

    #[test]
    fn pairs_frames_across_a_sync_change() {
        let (ltx, lrx) = std::sync::mpsc::channel();
        let (rtx, rrx) = std::sync::mpsc::channel();
        for i in 0..20u64 {
            ltx.send(i).unwrap();
            rtx.send(i).unwrap();
        }
        drop((ltx, rtx));
        let plan = SyncPlan::new(1, [(5, 4), (10, 2)]).unwrap();
        let mut pairs = Vec::new();
        pair_by_plan(&lrx, &rrx, plan.cursor(), "test", |l, r| {
            pairs.push((l, r));
            true
        });
        assert_eq!(pairs[0], (0, 1));
        assert_eq!(pairs[4], (4, 5));
        assert_eq!(pairs[5], (5, 9));
        // Falls to 2 at left 10: right is at 14, so left skips to 12.
        assert_eq!(pairs[9], (9, 13));
        assert_eq!(pairs[10], (12, 14));
        assert_eq!(*pairs.last().unwrap(), (17, 19));
    }
}
