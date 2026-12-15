# Sweep pipeline: sections by camera movement, OCR per-tub, leaves + symptoms (15 Dec)

Builds on `sweep-bud-totals/` (14 Dec). `sweep_config.json` is unchanged: still
only the three class confidences (fruit, flower, bud).

## Files (put them all in one folder, next to the models)

* `run_pipeline_sweep.py`: start here
* `step1-sweep-fruit-flower-count.py`: the sweep step (changed)
* `room6-fragria-prod-script-step2-sections.py`: Step 2 for sections (new here, with bud)
* `room6-fragria-prod-script-step2.py`: Step 2 per tub (as 14 Dec)
* `tub_sections.py`: section names, same file as the earlier sections pipeline
* `gpu_device.py`, `sweep_config.json`
* Models next to the scripts: `fragaria-frame-strawberry-with-bud-dec.pt` and
  `fragaria-sym-strawbery-v3-july.pt` (symptoms). Other paths: `--model`, `--symptom-model`.

## Three modes

| command | tubs come from | counts reported per | Step 2 |
|---|---|---|---|
| (no argument) **default** | camera movement: one down + up sweep = one tub, numbered in recording order from `--start-tub` | **section** of 6 tubs, named `Section-1 ( tub1-6)` like before | sections Step 2 |
| `--per-tub` | tub tags read with OCR (EasyOCR, like Step 1) | tub (`row1_tub5`) | per-tub Step 2 |
| `--totals-only` | none | one total per row (the old 14 Dec default) | skipped |

`--section-size 6` changes tubs per section. Videos of one row continue the tub
numbering from one video to the next, so a section can span two videos.

    python run_pipeline_sweep.py --cycle cycle40 --date 2026-12-15 --greenhouse room5 --grid-dir /path/to/videos
    python run_pipeline_sweep.py ... --per-tub
    python run_pipeline_sweep.py ... --totals-only

## Leaves and symptoms (new)

* Leaves: the plant model's `leaf` class is tracked over the sweep like fruit,
  with the same duplicate joins, so each leaf is counted once (needs 8+ frames
  and 3 frames at conf 0.5 or more).
* Symptoms: for every counted leaf, its outline is taken from the frame where
  it was seen best, and the symptom model runs on that leaf, with the same
  thresholds and rules as Step 3 (discoloration marginal/interveinal,
  necrosis tip, leaf curl, leaf damage).
* Leaf count, leaf area (pixels) and symptoms go into every JSON, the Step 2
  dashboard files and the picture headers. Leaf area in mm² is empty: there is
  no tub scale in the sweep videos.
* Pictures (added later on 15 Dec): leaves and symptoms are drawn the way the
  old Step 3 pictures drew them. Each counted leaf gets a white outline with a
  dark edge. Each symptom gets a coloured box with its name, like "Necrosis (tip)"
  or "Leaf curl". Colours: necrosis purple, discoloration cyan, leaf curl orange,
  leaf damage pink. Every tub and section header also has a line such as
  "Symptoms: Leaf curl 2, Necrosis 1", or "No leaf symptoms detected". Each
  leaf is drawn once, on the key frame nearest the frame where it was measured.
* `--no-leaves` skips this (it adds about 45 s per 20 s of video on CPU).

## Test on the Room 5 clip (3 tubs, CPU)

| mode | result |
|---|---|
| default | Section-1 ( tub1-3): fruit 25, flower 5, bud 0, leaf 182, symptoms 0 |
| --per-tub | tubs 2 / 3 / 4: fruit 7 / 13 / 5, flower 0 / 5 / 0, leaf 50 / 63 / 69 |
| --totals-only | fruit 25, flower 5, bud 0 (same as 14 Dec) |

Notes:
* Fruit, flower and bud counts are the same as 14 Dec in every mode.
* OCR: the tags in this clip are faint handwritten numbers, and only 3 readings
  came through, which numbered the tubs 2, 3, 4. Please check the tub
  pictures against the tags. If a video has no readable tags, the tubs fall
  back to recording order from `--start-tub`.
* 0 symptoms here: on each leaf the symptom model found nothing above Step 3's
  thresholds (leaf curl needs 0.95). These leaves look healthy, so it may be
  right, but it is worth checking on a video with known symptoms.

`test-output/` holds everything the default run wrote (JSONs, dashboard files,
section picture).
`samples/DEMO_low_symptom_thresholds_section1.jpg` was made with every symptom
threshold set to 0.10, only to show how symptoms are drawn. It is not a real result.

Samples: `samples/room5A_section1.jpg`, `samples/room5A_tub3_per_tub.jpg`,
`samples/room5A_grid_level_analysis.json`.
