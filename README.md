# Obstruction Detection

Continuously monitors a camera's field of view for near-field obstructions
(person, box, toy, hand, etc.) that would degrade downstream vision
algorithms, while ignoring the dog (at any distance) and distant objects
that naturally appear in the scene.

## Why this approach

The detector is a hybrid of two pieces, chosen specifically to keep the
system cheap enough to run continuously:

1. **Classical CV change-detection** (the core, runs every frame) - compares
   each frame to a slowly-updating background reference, finds the largest
   contiguous region of change, and scores it by how large it is and how
   flat/blurred it looks. This is the same family of technique used in
   commercial camera-tamper detection, and it doesn't need to know *what*
   the obstructing object is - a box, a person, a toy, and a hand all look
   the same to this logic: "something big and low-detail is very close to
   the lens."
2. **A small pretrained dog detector** (runs at ~5 FPS, not every frame) -
   its only job is to find the dog so its region can be excluded from the
   change-detection score above. It's the only ML component, and it's
   intentionally decoupled from the "is something obstructing the view"
   decision.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full L0/L1
pipeline breakdown (with diagrams). A shorter walkthrough is also inline
below.

## Project layout

```
src/
  config.py                 - all tunable thresholds and model paths
  utils.py                  - Box type, texture/edge metrics, blob extraction
  background_model.py       - slow-updating background reference
  dog_detector.py           - DogDetector: swappable interface + POC MobileNet-SSD internals
  obstruction_detector.py   - core pipeline + hysteresis state machine
  main.py                   - live webcam demo
models/
  download_models.py        - fetches the MobileNet-SSD weights
tests/
  test_obstruction_synthetic.py - camera-free tests of the core logic
docs/
  ARCHITECTURE.md           - L0 / L1 architecture writeup
  images/                   - L0 and L1 architecture diagrams
```

## Setup

```powershell
# Create and activate a virtual environment (recommended)
py -3.10 -m venv obsenv
.\obsenv\Scripts\Activate.ps1

pip install -r requirements.txt      # runtime deps: opencv-python, numpy
python models/download_models.py     # downloads MobileNetSSD_deploy.{prototxt,caffemodel} (~23MB)
```

For running the tests:

```powershell
pip install -r requirements-dev.txt
python -m pytest tests/ -v
# or double-click / run: run_tests.bat
```

## Running the live demo

```powershell
python src/main.py
# or double-click / run: run_demo.bat
```

- `q` - quit
- `c` - recalibrate the background reference to the current frame (use this
  after moving the camera, or if lighting has permanently changed)
- `s` - save a debug snapshot (with overlays) to `debug_snapshots/`

The overlay shows:
- Orange boxes around anything currently excluded as "dog"
- A red/orange box around the current largest change blob
- A top banner: `CLEAR` (green) or `OBSTRUCTED` (red), plus the live score,
  area ratio, and FPS

## How it works

For every frame:

1. **Preprocess**: downscale to a small working resolution (default
   320x240) and convert to grayscale. All downstream math operates on this
   small frame - this is the main reason the pipeline is cheap.
2. **Background diff**: compare against a background reference that only
   adapts slowly (`background_alpha`), so it represents "what this scene
   normally looks like," not last frame. Thresholded, this gives a binary
   change mask.
3. **Dog exclusion**: `DogDetector` runs a MobileNet-SSD model (Pascal VOC
   classes, includes "dog") throttled to ~5 FPS to match the cadence of the
   real inference engine this is meant to eventually integrate with. Its
   detections feed a small sticky track that keeps excluding the dog's last
   known (dilated) region for a couple of seconds even if the detector
   momentarily fails to recognize it - which matters most exactly when the
   dog is very close to the camera and hardest to recognize. That region is
   zeroed out of the change mask before anything else happens, so no amount
   of dog proximity can ever raise the obstruction score.
4. **Blob analysis**: morphological open/close to remove noise, then take
   the single largest connected component. Looking at one blob (not total
   changed pixels) reflects the requirement: one thing significantly
   blocking the view, not scattered small changes.
5. **Scoring**: the blob's area, as a fraction of the frame, is the primary
   signal - because of basic perspective, near objects occupy much more of
   the frame than distant ones, so this threshold (`area_ratio_threshold`,
   default 0.35) is what makes the system distance-aware without a depth
   sensor. A confirmation check (edge density / brightness shift inside the
   blob) then either keeps the score or heavily discounts it, to reduce
   false positives from things like large shadows or lighting changes that
   also produce big diffs but don't look like a close-up object.
6. **Hysteresis**: the score has to stay above `trigger_score_threshold` for
   `trigger_frames` consecutive frames to raise `OBSTRUCTED`, and below
   `clear_score_threshold` for `clear_frames` frames to drop back to
   `CLEAR`. This debounces momentary motion blur or a quick pass-by. While
   `OBSTRUCTED`, background adaptation is paused, so a persistent
   obstruction never gets silently absorbed as "the new normal."

## Integrating with the real system

The overall system already runs a continuous dog-detection inference engine
at ~5 FPS. `DogDetector` is deliberately a thin interface
(`get_active_dog_boxes(frame_width, frame_height, now)`); everything else in
the pipeline depends only on that method, never on how the boxes were
produced. To integrate the real engine, replace `DogDetector`'s internals
(currently local MobileNet-SSD inference) with whatever reads from the real
engine's output (poll, queue, callback, etc.) - the sticky-track and
downstream scoring logic don't need to change, since they're already built
around a sparse ~5 FPS detection signal.

## Tuning

All thresholds live in `src/config.py` (`Config` dataclass). No test dataset
was available at development time, so these are reasoned starting points,
not final numbers - expect to tune them against your actual camera/room
before trusting this in production. In particular:

| Parameter | What it controls | Tune it if... |
|---|---|---|
| `area_ratio_threshold` | Minimum fraction of frame a blob must cover to be a candidate obstruction | False positives on people/objects at moderate distance -> raise it. Missed obstructions that don't fill much of the frame -> lower it. |
| `edge_density_max` / `brightness_delta_min` | Texture/brightness confirmation | Too many false positives from lighting changes/shadows -> tighten (`edge_density_max` down, `brightness_delta_min` up). Real obstructions with visible texture getting discounted -> loosen. |
| `trigger_frames` / `clear_frames` | Debounce window | Flickering state -> increase both. System feels slow to react -> decrease `trigger_frames` (keep `clear_frames` >= `trigger_frames` to stay biased against missing a real obstruction). |
| `background_alpha` | How fast the "normal scene" reference adapts | Legitimate slow scene changes (furniture, daylight) keep getting flagged -> increase. Reference drifts too fast and starts absorbing real obstructions -> decrease. |
| `dog_conf_threshold`, `dog_track_grace_seconds`, `dog_dilation_px` | Dog detection/tracking sensitivity | Dog occasionally triggers a false obstruction (detector missed it) -> lower `dog_conf_threshold`, increase `dog_track_grace_seconds` or `dog_dilation_px`. |

## Known limitations (see also the design discussion during planning)

- The area-ratio threshold is a proxy for distance based on your specific
  camera's field of view and room size, not an actual depth measurement -
  it should be checked against your real setup.
- Sudden lighting changes (lights on/off, auto-exposure/white-balance
  adjustments) are the classic false-positive source for this family of
  algorithm; the texture/brightness confirmation reduces but doesn't
  eliminate this risk.
- The POC dog detector (MobileNet-SSD, Pascal VOC) is a relatively old,
  lightweight model; it can miss unusual poses or lighting. The sticky
  track mitigates the highest-risk case (dog very close to the camera) but
  depends on having caught at least one confident detection first.
# Obstruction-Destruction
