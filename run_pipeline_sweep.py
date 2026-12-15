#!/usr/bin/env python3
"""
run_pipeline_sweep.py
=====================
SWEEP VERSION of run_pipeline_farm1.py (an alternative, not a replacement)
for videos where each tub is filmed in one continuous U-shaped sweep
(top -> down -> sideways at the bottom -> up -> over to the next tub).

Runs, each only if the previous one succeeded:
  Sweep step  step1-sweep-fruit-flower-count.py  (camera motion -> tubs,
              fruit/flower/bud tracking, leaf count + symptoms, pictures)
  Step 2      dashboard JSONs + S3 / DB upload:
                default    room6-fragria-prod-script-step2-sections.py
                           (one entry per 6-tub section, "Section-1 ( tub1-6)")
                --per-tub  room6-fragria-prod-script-step2.py (one entry per tub)

Three ways to run it:
  (default)      tubs found from the camera movement (one down+up sweep = one
                 tub), numbered in recording order from --start-tub, counts
                 reported per SECTION of --section-size tubs (6).
  --per-tub      tub numbers read from the tub tags (OCR, like Step 1), counts
                 reported per TUB.
  --totals-only  old behaviour: one total per row, no tubs, no Step 2.

    python run_pipeline_sweep.py --cycle cycle40 --date 2026-12-10 --greenhouse room5 \\
        --grid-dir /path/to/videos            # <grid-dir>/<greenhouse>/<cycle>/<grid>/*.mp4
    python run_pipeline_sweep.py --cycle cycle40 --date 2026-12-10 --greenhouse room5 \\
        --video "Room 5 A.mp4" --grid row1 --start-tub 1
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SWEEP_SCRIPT = SCRIPT_DIR / "step1-sweep-fruit-flower-count.py"
STEP2_SCRIPT = SCRIPT_DIR / "room6-fragria-prod-script-step2.py"
STEP2_SECTIONS_SCRIPT = SCRIPT_DIR / "room6-fragria-prod-script-step2-sections.py"


def run_step(script: Path, args: list, label: str) -> None:
    if not script.exists():
        print(f"ERROR: {label} script not found at {script}"); sys.exit(1)
    cmd = [sys.executable, str(script), *args]
    print(f"\n{'#' * 70}\n  Starting {label}\n  {' '.join(cmd)}\n{'#' * 70}\n")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"\n  {label} FAILED (exit code {r.returncode}). Stopping.\n"); sys.exit(r.returncode)
    print(f"\n  {label} completed successfully.\n")


def main() -> None:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--cycle", required=True); p.add_argument("--date", required=True)
    p.add_argument("--greenhouse", required=True)
    p.add_argument("--client", default="fragaria"); p.add_argument("--site", default="narasapura")
    p.add_argument("--grid-dir", default=None, help="<grid-dir>/<greenhouse>/<cycle>/<grid>/*.mp4")
    p.add_argument("--video", action="append", default=[], help="video file(s) instead of --grid-dir")
    p.add_argument("--grid", default="row1", help="grid name used with --video")
    p.add_argument("--start-tub", type=int, default=1)
    p.add_argument("--tub-step", type=int, default=1, choices=[1, -1])
    p.add_argument("--sweep-start", choices=["top", "bottom"], default="top")
    p.add_argument("--imgsz", type=int, nargs="+", default=None, help="detection sizes (default 640 416)")
    p.add_argument("--no-debug-video", action="store_true")
    p.add_argument("--force-tracking", action="store_true", help="recompute detection + motion")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--per-tub", action="store_true",
                   help="count per TUB, tub numbers read from the tags (OCR). "
                        "Default: tubs from camera movement, counted per section")
    p.add_argument("--section-size", type=int, default=6, help="tubs per section (default mode)")
    p.add_argument("--totals-only", action="store_true",
                   help="one total per row only (no tubs, no sections, no Step 2)")
    p.add_argument("--no-leaves", action="store_true", help="skip leaf counting + symptoms (faster)")
    p.add_argument("--symptom-model", default=None, help="symptom model file (default: next to the scripts)")
    p.add_argument("--model", default=None, help="plant model file (default: fragaria-frame-strawberry-with-bud-dec.pt next to the scripts)")
    p.add_argument("--config", default=None, help="settings file for the sweep step (default: sweep_config.json next to the scripts)")
    p.add_argument("--device", default=os.environ.get("PIPELINE_DEVICE", "auto"),
                   help="auto (CUDA, then Apple MPS, then CPU), cuda, cuda:0, mps or cpu")
    a = p.parse_args()
    os.environ["PIPELINE_DEVICE"] = a.device

    common = ["--client", a.client, "--site", a.site, "--greenhouse", a.greenhouse,
              "--cycle", a.cycle, "--date", a.date]
    sweep = list(common) + ["--grid", a.grid, "--start-tub", str(a.start_tub),
                            "--tub-step", str(a.tub_step), "--sweep-start", a.sweep_start]
    if a.grid_dir: sweep += ["--grid-dir", a.grid_dir]
    for v in a.video: sweep += ["--video", v]
    if a.imgsz: sweep += ["--imgsz", *map(str, a.imgsz)]
    if not a.no_debug_video: sweep.append("--debug-video")
    if a.force_tracking: sweep.append("--force")
    if a.per_tub: sweep.append("--per-tub")
    if a.totals_only: sweep.append("--totals-only")
    if a.no_leaves: sweep.append("--no-leaves")
    if a.symptom_model: sweep += ["--symptom-model", a.symptom_model]
    sweep += ["--section-size", str(a.section_size)]
    if a.model: sweep += ["--model", a.model]
    if a.config: sweep += ["--config", a.config]
    run_step(SWEEP_SCRIPT, sweep, "Sweep step (fruit/flower/bud/leaf counts)")
    if a.totals_only:
        print("Totals only: Step 2 skipped. Totals are in tracking-metadata/fruit_flower_totals.json.")
        return

    step2 = list(common) + (["--no-upload"] if a.no_upload else [])
    if a.per_tub:
        run_step(STEP2_SCRIPT, step2, "Step 2 (per-tub dashboard JSONs + upload)")
        return
    # sections: tell Step 2 how many tubs the sweep step found
    import json
    meta = os.path.join("strawberry-output", a.client, a.site, a.greenhouse, a.cycle,
                        "tracking-metadata", "sweep_tracking_all.json")
    num_tubs = 0
    with open(meta) as f:
        for vids in json.load(f).values():
            for v in vids:
                num_tubs = max([num_tubs] + [t.get("tub", 0) for t in v.get("tubs", [])])
    step2 += ["--num-tubs", str(max(num_tubs, 1)), "--section-size", str(a.section_size)]
    run_step(STEP2_SECTIONS_SCRIPT, step2, "Step 2 (per-section dashboard JSONs + upload)")


if __name__ == "__main__":
    main()
