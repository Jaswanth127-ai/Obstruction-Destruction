# Benchmark annotation & evaluation

You only need to mark **one obstructed time range per video** (not every frame).

## 1. Annotate ranges

```powershell
cd "C:\Users\Andhavarapu Jahnavi\Desktop\Obstruction detection"
.\obsenv\Scripts\Activate.ps1
python benchmark/annotate_ranges.py
```

Or start from a specific video:

```powershell
python benchmark/annotate_ranges.py A5.mp4
```

| Key | Action |
|-----|--------|
| `space` | pause / resume |
| `[` | mark obstructed **START** |
| `]` | mark obstructed **END** |
| `s` | save to `benchmark/labels.csv` |
| `n` | next video (saves) |
| `p` | previous video (saves) |
| `q` | quit (saves) |

Fill `notes` in `labels.csv` later if you want (e.g. `cardboard`, `mop`).

Leave `obstructed_start_s` / `obstructed_end_s` empty for videos with **no** obstruction.

## 2. Evaluate

After at least some videos are labeled:

```powershell
python benchmark/evaluate.py
```

Reports per-video and overall:
- Event Recall
- Frame F1 / Precision / Recall / FPR
- Median detection latency
