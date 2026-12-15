# Strawberry sweep pipeline

This pipeline counts fruit, flowers, buds and leaves, and detects leaf symptoms,
in videos where each tub is filmed in one U-shaped sweep: down the tub, sideways,
up the tub, then over to the next tub. Results are written as dashboard JSONs and
pictures, and can be uploaded to S3 and the database.

IMP - upload to db and upload to s3 script is not there for security measures, please add it in the same folder before running pipeline

## Setup

```bash
pip install -r requirements.txt
```

Put these next to the scripts:

| File | Notes |
|---|---|
| `fragaria-frame-strawberry-with-bud-dec.pt` | Plant model (bud, flower, fruit, leaf). Use `--model` for another path. |
| `fragaria-sym-strawbery-v3-july.pt` | Symptom model. Use `--symptom-model` for another path. |
| `upload_data_to_s3.py`, `upload_to_db.py` | Your upload modules. Step 2 imports them, even with `--no-upload`. |

Lay out the videos like this:

```
<grid-dir>/<greenhouse>/<cycle>/<grid>/*.mp4
```

The pipeline uses a GPU automatically when there is one: CUDA first, then Apple
MPS, then CPU. Use `--device` to choose.

## Run

```bash
python run_pipeline_sweep.py --cycle cycle40 --date 2026-12-15 --greenhouse room5 --grid-dir /data/videos
```

Output goes to `strawberry-output/<client>/<site>/<greenhouse>/<cycle>/`. That
folder holds `tracking-metadata/`, `output-image/`, `dashboard-data/`,
`tracking-cache/` and `tracking-videos/`.

## Modes

| Option | Where tubs come from | Counts per | Step 2 |
|---|---|---|---|
| (none, the default) | Camera movement. One down + up sweep is one tub, numbered in recording order. | Section of 6 tubs, e.g. `Section-1 ( tub1-6)` | sections Step 2 |
| `--per-tub` | Tub tags read with OCR | Tub, e.g. `row1_tub5` | per-tub Step 2 |
| `--totals-only` | None | One total per row | not run |

The default mode is faster than `--per-tub` because it does no OCR. On CPU, OCR
adds about 18 s for every second of video. OCR results are cached, so a re-run
of the same video costs nothing extra.

## Options

| Option | What it does |
|---|---|
| `--grid-dir DIR` | Root folder of the videos (layout above) |
| `--video FILE --grid row1` | Run on one file instead of a folder. Can be repeated. |
| `--start-tub N` | Number of the first tub (default 1). Videos of one grid continue the numbering in file-name order. |
| `--tub-step -1` | Rows where the tub numbers go down |
| `--sweep-start bottom` | Use if the filming starts at the bottom of the tub |
| `--section-size N` | Tubs per section in the default mode (default 6) |
| `--no-leaves` | Skip leaf counting and symptoms (faster) |
| `--no-upload` | Write the dashboard files but don't upload them |
| `--no-debug-video` | Don't write the annotated tracking video |
| `--force-tracking` | Run detection again even if it is cached |
| `--model`, `--symptom-model` | Model files in another location |
| `--config FILE` | Another confidence file (default `sweep_config.json`) |
| `--device cpu\|cuda\|mps` | Choose the device |
| `--client`, `--site` | Default `fragaria`, `narasapura` |

## Confidence settings: `sweep_config.json`

```json
{"fruit": 0.60, "flower": 0.50, "bud": 0.50}
```

To change a confidence threshold, edit only this file. Raising a value makes
that class count fewer objects. Detection is re-run automatically when the
settings that affect it change.

## How it works (critical parts)

- **Camera motion:** the shift of the whole picture from frame to frame
  (phase correlation) gives every frame a camera offset. This lets the script
  track objects in fixed wall coordinates while the camera moves.
- **Tub split:** each frame is labelled as moving down, up or sideways. A tub
  ends at the first sideways move after it has had both a down pass and an up
  pass. If the camera movement is irregular, the tubs will be split wrong. The
  tub pictures show where the splits fell.
- **Counting each object once:** detections are tracked per class. The
  following joins stop one object being counted more than once:
  - track pieces that break are joined again (checked by matching image patches)
  - the down and up passes over the same object are joined
  - partial boxes on one flower are merged
  - a bud and a flower label on the same object count once
  - weak or short tracks, and leaves mistaken for fruit, are rejected
  Each object is counted in the tub where it was closest to the picture centre.
- **Leaves and symptoms:** leaves are tracked in the same way, so each leaf is
  counted once. The symptom model runs on each leaf with the old Step 3
  thresholds, which are in the script as `SYMPTOM_CONF`. Leaf area is reported
  in pixels only, because the videos have no tub scale.
- **OCR tub numbers (`--per-tub`):** tags are read on every 10th frame. Each
  tub takes the number its readings vote for. A tub with no readings is
  numbered from its neighbours. Faint handwritten tags give few readings, so
  check the tub pictures.

## Main files

| File | Role |
|---|---|
| `run_pipeline_sweep.py` | Entry point. Runs the sweep step, then Step 2. |
| `step1-sweep-fruit-flower-count.py` | Detection, motion, tub split, tracking, leaves, symptoms, pictures |
| `room6-fragria-prod-script-step2-sections.py` | Section dashboard JSONs and upload (default mode) |
| `room6-fragria-prod-script-step2.py` | Per-tub dashboard JSONs and upload (`--per-tub`) |
| `tub_sections.py`, `gpu_device.py` | Section names; device selection and the OCR helper |
| `sweep_config.json` | Class confidence thresholds |
