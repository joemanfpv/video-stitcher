# Flagged training frames: `reco-flag/1`

In the GUI's camera review you can flag frames to use as training
images. "Export N flagged..." writes them to a folder. This page is the
format of that folder, for tools that bring the frames into a training
set.

## Flagging

- **Missed ball** (`missed_ball`): press **T** with the mouse over the
  ball, or click "Flag frame" to flag without a position.
- **False positive** (`false_positive`): click a detection box, then
  "Flag for training". The point is the box centre and the box is that
  detection.

Flags are saved in the match's `_edit.json` (`training_flags`).

## Folder layout

```
<folder>/
  <key>.jpg     the camera frame
  <key>.json    what reco knew about it (below)
  flags.json    index of every <key>.json in the folder (rebuilt each export)
```

- `<key>` is `D<MMDD><L|R>-<recording>_t<secs>`, for example
  `D1206L-REC-0030-A_t0792.13`:
  - `MMDD` comes from the first folder above the video named like a
    date (`2026.12.06`). It is left out when there is none.
  - `L` or `R` is the camera.
  - `<recording>` is the video file's stem.
  - `secs` is the picture's own time (pts) in that file, `%07.2f`.
- A flag with a point gives one image, from the camera the point is in.
  A flag without a point gives both cameras.
- An export skips images already in the folder, so exporting again only
  adds new flags.

## The image

The raw decoded camera frame, at full resolution, as JPEG quality 95.
Nothing is applied to it: no brightness, contrast or saturation, no seam
colour matching, no roll, tilt or lens correction. Colour is converted
from BT.709 YUV, honouring the stream's limited or full range.

## `<key>.json`

```json
{
  "schema": "reco-flag/1",
  "created_at": "2026-12-10T14:03:11.000Z",
  "reco_version": "0.5.4",
  "flag": {
    "type": "missed_ball",
    "point": [1203.5, 611.0],
    "box": null,
    "note": ""
  },
  "source": {
    "video": "D:\\games\\2026.12.06\\L\\REC-0030-A.mp4",
    "camera": "left",
    "frame": 46847,
    "frame_is_approximate": true,
    "secs": 792.134488,
    "fps": 59.0,
    "width": 2688,
    "height": 1520,
    "match_frame": 46846
  },
  "image": "D1206L-REC-0030-A_t0792.13.jpg",
  "detections_frame": 46846,
  "detections": [
    {
      "source": "cache",
      "class": "ball",
      "conf": 0.41,
      "box": [1190.0, 600.2, 1214.1, 623.9],
      "outside_field": false,
      "fate": "chosen"
    }
  ],
  "detector": {
    "ball_conf": 0.3,
    "player_conf": 0.4,
    "interval": 1,
    "roi_enabled": true,
    "static_filter_enabled": true
  },
  "field_roi": { "polygon": [[12.0, 700.5], [2650.1, 690.0], [2600.0, 1400.0]] },
  "tracker": { "state": "tracking", "followed": 0, "predicted": null },
  "models": {
    "ball": { "file": "ball1280.onnx", "size": 12345678, "mtime": 1765000000, "sha256": "..." },
    "crop": { "file": "crop640.onnx", "size": 1234567, "mtime": 1765000000, "sha256": "..." },
    "player": { "file": "player640.onnx", "size": 1234567, "mtime": 1765000000, "sha256": "..." }
  }
}
```

All positions are pixels in the saved image (the source camera frame).
Boxes are `[x1, y1, x2, y2]`.

### `flag`

| field | |
|---|---|
| `type` | `missed_ball`, `false_positive` or `other` |
| `point` | Where the user pointed, or `null`. For a missed ball this is mapped back from the click on the stitched view to the camera, so it is as precise as the click. For a false positive it is the box centre. |
| `box` | The flagged detection's box (`false_positive`), else `null` |
| `note` | Free text, empty for now |

### `source`

| field | |
|---|---|
| `video` | Absolute path of the recording file (one file of a split recording) |
| `camera` | `left` or `right` |
| `frame` | Frame number reco asked for in that file. It is **approximate**: reco finds a frame by seeking to `frame / avg_fps`, and in some recordings the frame times drift from that (2 frames off at 13 minutes in one DJI file). Use `secs`. |
| `frame_is_approximate` | Always `true` |
| `secs` | The saved picture's own time (pts) in `video`, seconds. **Authoritative**: seek by this to find the frame again. |
| `fps` | The file's nominal frame rate |
| `width`, `height` | Image size |
| `match_frame` | The review timeline's frame (the match, after camera sync) the flag was made at |

### `detections`

What the live detector stack saved for this moment, taken from the
match's detection cache (`<left stem>_detections.jsonl`) through the
review. In this version every entry has `"source": "cache"`.

- These detections have already been through the confidence thresholds
  in `detector`, and crop-model hits are merged in with no tag for which
  model found them.
- Balls detected outside the field mask are kept and have
  `outside_field: true`.
- They come from `detections_frame`, the saved step nearest
  `match_frame`, so they are near this picture, not exactly on it.
- `[]`, with `detections_frame` set to `null`, when the ball model didn't
  run near this frame or the review wasn't built.

| field | |
|---|---|
| `class` | `ball` or `person` |
| `conf` | Detector confidence |
| `box` | Pixels in the image |
| `outside_field` | Balls: outside the field mask. `null` for people. |
| `fate` | Balls: what the camera planner made of it: `chosen` (followed), `not_chosen`, `outside_still`, `outside_unlinked`, `marked_not_ball`. `null` for people. |

### `detector`

The settings the cached detections were made with, or `null` without a
cache.

| field | |
|---|---|
| `ball_conf`, `player_conf` | Confidence thresholds |
| `interval` | The ball model ran every `interval` frames |
| `roi_enabled` | A field mask was in effect |
| `static_filter_enabled` | The static-spot filter was on |

### `field_roi`

The field mask in effect at this moment for this camera, as a polygon in
image pixels, or `null` when there is none. A tool re-running the models
can use it to tell which detections the live stack would have dropped.

### `tracker`

| field | |
|---|---|
| `state` | `tracking` when the camera planner followed a ball at `detections_frame`, else `lost`. `null` without detections. |
| `followed` | Index into `detections` of the followed ball when it is in this camera, else `null` |
| `predicted` | Always `null` in v1 |

### `models`

The model files in the current export settings, by role (`ball`, `crop`,
`player`): file name, size in bytes, modification time (Unix seconds) and
SHA-256. A role is missing when that model isn't set. These are the
files as they are at export time; if a model was retrained since the
detections were cached, compare `detector` with the cache.

## `flags.json`

An array with one entry per `<key>.json` in the folder:

```json
[{ "key": "D1206L-REC-0030-A_t0792.13", "image": "D1206L-REC-0030-A_t0792.13.jpg",
   "json": "D1206L-REC-0030-A_t0792.13.json", "type": "missed_ball",
   "camera": "left", "video": "D:\\...\\REC-0030-A.mp4", "secs": 792.134488, "match_frame": 46846 }]
```

## Versioning

New optional fields can appear without a new version. A change that
removes or changes the meaning of a field bumps the schema to
`reco-flag/2`.
