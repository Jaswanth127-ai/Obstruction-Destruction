# Architecture

Obstruction detection for a stationary camera watching a room where a pet
dog may roam. The system flags severe near-field obstructions (person, box,
toy, hand, etc.) that would degrade downstream vision algorithms, while
ignoring the dog at any distance and distant objects that naturally appear
in the scene.

## Design constraints

- Must be computationally lightweight for continuous real-time execution.
- Detect only near-field obstructions that significantly block the view.
- Must not trigger for distant objects.
- Must not trigger due to the dog, regardless of proximity.
- Must provide a reliable (debounced) indication when obstruction is severe
  enough to impact downstream vision algorithms.

## L0 — Top-level pipeline

![L0 Architecture](images/L0_architecture.png)

```mermaid
flowchart TD
    Config["config.py\n(thresholds, model paths, FPS,\ndog-exclusion params)"] --> Capture["Frame Capture Module\n(reads frames @ FPS)"]
    Capture --> Preprocess["Preprocessing\n(downscale + grayscale)"]
    Preprocess --> BG["Background Reference Model\n(slow-updating scene baseline)"]
    Preprocess --> DogStage["Stage 1: Dog Detection\n(POC: local MobileNet-SSD @ ~5 FPS;\nproduction: external Inference Engine @ 5 FPS\nswappable behind DogDetector interface)\n+ sticky decaying track"]
    BG --> Score["Obstruction Scoring Engine\n(diff vs background, dog exclusion,\nmorphology, area ratio + texture check)"]
    DogStage --> Score
    Score --> Decision["Decision Manager\n(hysteresis state machine,\nfreeze-background feedback)"]
    Decision --> Output["Result Publisher\n(ObstructionResult: is_obstructed,\nscore, area_ratio, dog_boxes, timestamp)"]

    Decision -. "pause background update\nwhile obstructed" .-> BG
```

### Line legend

| Line style | Meaning |
|---|---|
| Solid arrow | Data flow — frame / mask / score moving forward through the pipeline |
| Dashed arrow | Control feedback — Decision Manager tells Background Model to freeze adaptation while `OBSTRUCTED` |

### File mapping

| Stage | File |
|---|---|
| Config | [`src/config.py`](../src/config.py) |
| Frame capture + result overlay | [`src/main.py`](../src/main.py) |
| Preprocess / scoring / decision | [`src/obstruction_detector.py`](../src/obstruction_detector.py) |
| Background reference | [`src/background_model.py`](../src/background_model.py) |
| Dog detection (swappable) | [`src/dog_detector.py`](../src/dog_detector.py) |
| Blob / texture helpers | [`src/utils.py`](../src/utils.py) |

## L1 — Component detail

![L1 Architecture](images/L1_architecture.png)

```mermaid
flowchart TD
    Cam[Camera Frame] --> Resize["Preprocess\nDownscale + Grayscale"]

    Resize --> C1[Background Reference Model]
    Resize --> C2["DogDetector\n~5 FPS, sticky track"]

    C1 --> D1["Change Mask\nabs-diff vs background"]
    C2 --> D2["Dog Exclusion Mask\ndilated dog box"]

    D1 --> E[Obstruction Candidate Mask]
    D2 --> E

    E --> F["Blob Analysis\nmorphology + largest\nconnected component"]

    F --> G1["Area Ratio\nblob size / frame size"]
    F --> G2["Texture and Brightness Check\nLaplacian variance, edge\ndensity, brightness delta"]

    G1 --> H[Combine into Obstruction Score]
    G2 --> H

    H --> I["Hysteresis Decision\nN frames to trigger,\nM frames to clear"]

    I --> J["ObstructionResult\nis_obstructed, score,\narea_ratio, dog_boxes, timestamp"]

    I -. "pause background update\nwhile obstructed" .-> C1
```

## Why each requirement is met

| Requirement | How |
|---|---|
| Lightweight | Core is `absdiff` / threshold / morphology / connected components on a 320×240 grayscale frame. The only ML model (MobileNet-SSD) is throttled to ~5 FPS. |
| Near-field only | Area-ratio threshold (~0.35 of frame). Distant objects are small on-screen due to perspective and never cross it. |
| Ignore distant objects | Same area-ratio filter, plus slow background adaptation absorbs static scene content. |
| Ignore the dog | Dilated dog box is zeroed out of the change mask before scoring. Sticky decaying track bridges gaps between sparse ~5 FPS detections. |
| Reliable indication | Hysteresis state machine (`trigger_frames` / `clear_frames` with separate thresholds) debounces flicker. |

## Dog detection integration

The overall system already runs a continuous dog-detection inference engine
at ~5 FPS. For this POC, [`DogDetector`](../src/dog_detector.py) wraps a
local MobileNet-SSD model throttled to the same cadence behind a stable
interface:

```python
get_active_dog_boxes(frame_width, frame_height, now) -> list[Box]
```

When the real engine is wired in, only this class's internals change
(queue / shared memory / API). The sticky track and everything downstream
already expect a sparse ~5 FPS signal, so no other module needs to change.

## Output contract

```python
@dataclass
class ObstructionResult:
    is_obstructed: bool
    score: float
    area_ratio: float
    dog_boxes: list[Box]
    timestamp: float
    state: str              # "CLEAR" | "OBSTRUCTED"
    blob_bbox: Box | None
    texture_confirmed: bool
    warming_up: bool
```

Downstream consumers should gate on `is_obstructed` (or `state`).
