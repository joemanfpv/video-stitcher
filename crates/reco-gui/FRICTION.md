# GUI Consumer API Friction

Active friction points building the Slint GUI consumer against
reco-core and reco-io.

## Active

### A5-residual. No intra-step heartbeat during very slow steps

**Impact**: Low. Individual calibration steps can run 20-60s silently
(AKAZE on dense scenes, optimizer on 100+ pairs, audio PCM extraction).
A consumer can't distinguish "making progress" from "hung."

### N7. FfmpegFileSource opens full container just to read total_frames

**Impact**: Low. Two muxer opens per export (probe + real read).
A lightweight `reco_io::probe_duration(path)` would remove one.

### N8. Slint wgpu 28 rendering notifier does not expose AdapterInfo

**Impact**: Low. Blocked on Slint upstream exposing the adapter reference.

### N12. YuvPlanes hand-constructed in every render call site

**Impact**: Low. A `YuvData::planes()` returning `YuvPlanes<'_>` would
remove per-call boilerplate across GUI and CLI.

### N13. StereoFrame::into_yuv420p is missing

**Impact**: Low. `as_yuv420p()` returning `Option<(YuvPlanes, YuvPlanes)>`
would centralize the destructure done in 5+ sites.

### N15. PoseControl requires manual rig_tilt threading

**Impact**: High. Caused a constrained-look regression. Consumers must
pass rig_tilt to both `clamp_via_coverage` and `render_pose` on every
tick. The renderer should own the pose state machine.

### N16. Recording lags preview and drops frames during panning

**Impact**: High. NV12 readback runs on the UI thread, stalling the
Slint compositor. Recording should use a background StitchSession
(the export pipeline), not UI-thread readback.

### N17. No ROI visualization or editing in GUI

**Impact**: Medium. The calibration produces `field_roi` but the GUI
never shows or lets users adjust it. Users can't verify the ROI
without reading raw JSON.

### N18. Slint slider loses pointer tracking inside ScrollView

**Impact**: Low. Likely a Slint bug. Workaround: move critical sliders
outside the ScrollView.

### N19. FOV reaches the renderer via a cached push, not a render param

**Impact**: Medium. `render_yuv` takes yaw/pitch as live per-frame
parameters, but FOV only through a separate cached `pipeline.set_fov`.
A pose change applied outside the smoothing tick (e.g. re-enabling
constrained look, which clamps `current_fov` directly) updates yaw/pitch
live but leaves the cached FOV stale, so the view ignores the clamp while
the slider shows it. The consumer has to remember to push FOV after any
out-of-tick clamp. FOV should be a `render_yuv` parameter like yaw/pitch
(or the renderer should own the full pose state).

### N20. fps-probe fallback is indistinguishable from a real 30fps source

**Impact**: Medium. When `VideoDecoder::frame_rate()` exhausts every
probe (container and codec context) it logs an error and returns
`Rational(30, 1)` - the same value a genuinely 30fps file produces.
The GUI cannot tell the difference, so it can't warn the user that
export timing is a guess (wrong speed, wrong trim). Surfacing it needs
the probe result to carry provenance (e.g. an
`fps_is_estimated` flag on `SourceInfo`).

### N21. No way to tell the session a cut happened (autocam state crosses cuts)

**Impact**: Medium. Timeline cuts export as keep-segments
(`StitchJob::segments`): reco-io skips the frames between kept parts,
but `StitchSession` sees one continuous stream. The director, trajectory
smoother and lookahead buffer keep their state across the gap, so after
half-time the camera eases from where the first half ended instead of
re-acquiring the play, and lookahead mixes frames from both sides of a
cut. A consumer can't fix this: `FrameSource` has no way to flag a
discontinuity and the session has no reset hook. Needs a
discontinuity marker on frames (or a `StitchSession::reset_tracking()`
the segmented source can trigger) that clears director/smoother state
and flushes lookahead.

### N22. Detectors can't tell which point in the video a frame is from

**Impact**: Medium. **Status**: addressed alongside field-mask changes.
A field mask that changes partway through a match (camera moved at
half-time) has to switch at a video time, but detectors only ever saw
pixels, and the session's only clock was time since the export started -
wrong after a trimmed start, across cuts, and ahead of the playhead with
lookahead. Counting `detect()` calls in a wrapper breaks for the same
reasons. Resolved in reco-core with `FrameSource::frame_position()`
(reported by reco-io's `SegmentedSource`, which `StitchJob` now always
uses) and `UnifiedDetector::set_frame_time()`, which the session calls
before detecting on each frame. Sources that don't report a position
(live cameras) leave detectors on their earliest setting.

### N23. StitchJob has no analysis-only mode

**Impact**: Low. The two-pass planned camera's first pass only needs the
AI's detections and the tripod sway (both saved next to the left video),
but a `StitchJob` always stitches and encodes. The GUI writes a
throwaway 640x360 video to the temp folder and deletes it afterwards
(see `export.rs`, `Pass::Analyze`); stitching and encoding at that size
cost little next to the AI, but the pass still decodes, renders and
encodes for nothing. A `StitchJob::analyze_only()` (decode, detect,
measure sway; no render or encode) would remove the throwaway output and
make pass 1 a little faster.
