# Quick Start Guide

## 1. Download & Open

Download the latest **GUI** release for your platform from the [Releases page](https://github.com/reco-project/video-stitcher/releases). Also download `yolo26n.onnx` from the same release (needed for AI tracking).

Extract and run `reco-gui`.

- **Windows**: If SmartScreen blocks the app, right-click the exe > Properties > check "Unblock" > OK, then run again.
- **Mac**: Right-click > Open the first time (unsigned app).

For AI tracking, also download `yolo26n.onnx` (1280, higher accuracy) or `yolo26n_640.onnx` (640, faster on integrated GPUs) from the same release.

## 2. Import & Calibrate

- Click **Left Video** and select your left camera file(s)
- Click **Right Video** and select your right camera file(s)
- Click **Auto Calibrate** and wait for it to finish

Your stitched panorama should appear in the preview. Pan with mouse drag, zoom with scroll wheel.

## 3. Fix the Lens (if needed)

If the image looks warped (curved lines that should be straight):

- Open the right panel (button in the top bar)
- Go to **Lens** > **Browse Profiles** and pick your camera model
- Use **Lens Preview** to check that lines look straight
- Click **Save Calibration** (re-calibration runs automatically)

## 4. Set the Field Area

- Open the **Field mask** section and click **Edit mask at ...** - both cameras' frames open in the mask editor
- Click around the field in each camera's image to outline it; drag a point to move it, click on the outline to add one there, right-click a point to remove it
- For basketball, switch to **Place hoops** and click the hoop in each image
- Click **Save mask**

## 5. Export

- Click **Export** in the top bar
- Pick resolution (1080p recommended) and output location
- To enable AI tracking:
  - Toggle **AI Tracking**
  - Select the `yolo26n.onnx` model you downloaded
  - Set mode to **Field** and detection interval to **15**
- Click **Start**

## 6. Debug AI Tracking (optional)

To see what the AI detected, export pipeline events and visualize them:

```bash
reco stitch left.mp4 right.mp4 -c cal.json --model yolo26n.onnx \
    --tracking field --detection-interval 15 --events detections.jsonl -o output.mp4

python3 scripts/visualize_detections.py export detections.jsonl left.mp4 right.mp4 \
    -c cal.json -o annotated.mp4
```

This produces a side-by-side video with detection boxes, ROI boundaries, tracking state, and panner decisions overlaid.

## Tips

- Try a short clip first: in Export, tick **Export a test range only** and pick a minute or two. Turn it off to export the timeline edit (its start/end handles and cuts)
- For football, use **Field** tracking mode with detection interval **10-15** for smooth panning
- Have a ball-only model? Pick it as the **Ball model** and add a COCO model (e.g. `yolo26n.onnx`) as the **Player model**; the player model can run less often (e.g. every 3rd ball frame). CLI: `--model ball.onnx --player-model yolo26n.onnx --player-interval 3`
- Field mask: move to a frame where the camera is in place, then **Edit mask at …**. If the camera moved (e.g. at half-time), go past the move and set another mask; blue flags on the timeline mark each one (right-click removes). Masks are saved with the match's cuts. CLI: `--field-masks <left>_edit.json`
- **Ball confidence** / **Player confidence** set the minimum score for each (defaults: ball 0.10 in Field mode, 0.25 in Ball mode; players 0.40)
- The field mask keeps players whose feet are on the field, and lets the tracker follow a ball that is already being tracked a little way outside it (high balls, throw-ins). A "ball" that stays in one place for 20 s (a cone, a spare ball) is ignored until it moves. CLI: `--static-ball-secs 0` turns that off
- Use the **Sync offset** slider in Stitching to fine-tune camera alignment after calibration
- Share your calibration file with us if something looks wrong
- Can't find a lens profile for your camera? Let us know
- Join the community at [forum.reco-project.org](https://forum.reco-project.org)
