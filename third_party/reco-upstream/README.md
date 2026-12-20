# Upstream Reco crates (vendored)

Copies of `crates/reco-core`, `crates/reco-interop`, `crates/reco-calibrate`
and `resources/profiles.cbor.gz` (embedded by upstream's lens database), in
upstream's own folder layout, from
[reco-project/video-stitcher](https://github.com/reco-project/video-stitcher),
branch `dev`, commit `1fc58cebf416550f65194852c4e086bec44f2e7a`
(2026-12-17). AGPL-3.0-only, same as this project.

Used only for upstream's direct (pixel-overlap) calibrator, through
`crates/reco-calibrate/src/direct.rs` (feature `direct`).

Source files are unchanged. Each `Cargo.toml` is edited so the copies build
outside upstream's workspace and do not clash with this workspace's crates:

- package names prefixed `upstream-` (dependency keys keep the original
  names, so `use reco_core::...` inside the copies still resolves);
- workspace-inherited fields written out;
- `reco-calibrate` builds without its `io` feature and takes `reco-core`
  without the `gpu` feature;
- `[dev-dependencies]` removed (upstream's tests are not built here);
- `reco-calibrate` allows unknown `cfg` values (its `io` cfgs).

To update, replace the source folders from a newer upstream commit, redo the
manifest edits above, and update the commit in this file and in the manifests.
