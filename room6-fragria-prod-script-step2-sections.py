"""
room6-fragria-prod-script-step2-sections.py
===========================================
SECTIONS VERSION of Step 2 (alternative, not a replacement).  Same files and
JSON shapes, but every entry is a SECTION named like the client sees it, with
no grid prefix:  "Section-3 ( tub13-18)".
  dashboard-data/Section-3 ( tub13-18).json       {"Section-3 ( tub13-18)": [views]}
  dashboard-data/grid_level_analysis.json         {"Section-1 ( tub1-6)": {...}, ...}
The number of sections comes from --num-tubs / --section-size (or what the
sections Step 1b recorded), never a fixed 10.

Original description
--------------------
Step 2 (last step) of the pipeline: dashboard data + upload.

Everything comes from the NEW detection — no model runs here any more:
  * fruit / flower : Step 1b tracking on the full video, front + back combined
                     (tracking-metadata/fruit_flower_per_tub.json)
  * leaves, leaf area, symptoms : Step 3, measured on each tub's own zone in the
                     tracking frame, one view per side
                     (tracking-metadata/tub_analysis.json)
  * images         : Step 3 writes them to output-image/<grid>_tub<N>/

Writes (same schema as before)
  dashboard-data/grid_<grid>_tub<N>.json   {"<grid>_tub<N>": [one record per side]}
  dashboard-data/grid_level_analysis.json  {"<grid>_tub<N>": {symptom counts...,
                                            "total_leaf_count", "fruits": {"total_count"},
                                            "total_flower_count", "total_leaf_area_px",
                                            "total_leaf_area_mm2"}}
then syncs the cycle folder to S3 and posts grid_level_analysis to the DB,
exactly as before.

Removed (old single-crop mechanism): tub / plant / symptom model inference on
extracted-tubs crops, the crop-based counts, and the merge with per-tub JSONs
from earlier runs (that kept stale and mis-numbered tubs on the dashboard).
"""

import argparse
import json
import os
import traceback
from datetime import datetime
from typing import Dict, List, Optional

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tub_sections as ts
from upload_data_to_s3 import upload_to_s3
from upload_to_db import upload_grid_analysis

# ─── Configuration ─────────────────────────────────────────────────────────────
# Path hierarchy:  strawberry-output/<CLIENT>/<SITE>/<GREENHOUSE>/<CYCLE>/
CLIENT          = "fragaria"
GREENHOUSE      = "farm1_row1"
SITE            = "narasapura"
CYCLE           = "cycle18"
DATE            = datetime.now().date().strftime("%Y-%m-%d")

parser = argparse.ArgumentParser(
    prog="FragariaStep2",
    description="Build dashboard JSONs from the new detection and upload",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--client",     default=None, help="Client name (overrides CLIENT global)")
parser.add_argument("--greenhouse", default=None, help="Greenhouse name (overrides GREENHOUSE global)")
parser.add_argument("--site",       default=None, help="Site name (overrides SITE global)")
parser.add_argument("-c", "--cycle",default=None, help="Cycle name (overrides CYCLE global)")
parser.add_argument("-d", "--date", default=DATE, help="Date string (YYYY-MM-DD)")
parser.add_argument("--num-tubs", type=int, default=None,
                    help="tubs in the row (default: what the sections Step 1b recorded, else 60)")
parser.add_argument("--section-size", type=int, default=None,
                    help="tubs per section (default: what the sections Step 1b recorded, else 6)")
parser.add_argument("--no-upload", action="store_true",
                    help="only write the JSON files (no S3 / DB upload)")
args, _unknown = parser.parse_known_args()

DATE = args.date
if args.client     is not None: CLIENT     = args.client
if args.greenhouse is not None: GREENHOUSE = args.greenhouse
if args.site       is not None: SITE       = args.site
if args.cycle      is not None: CYCLE      = args.cycle

print(f"Client: {CLIENT}  Greenhouse: {GREENHOUSE}  Site: {SITE}  Cycle: {CYCLE}  Date: {DATE}")

output_root_dir       = os.path.join("strawberry-output", CLIENT, SITE, GREENHOUSE, CYCLE)
metadata_dir          = os.path.join(output_root_dir, "tracking-metadata")
final_tub_counts_path = os.path.join(metadata_dir, "fruit_flower_per_tub.json")   # Step 1b
tub_analysis_path     = os.path.join(metadata_dir, "tub_analysis.json")           # Step 3
grid_json_dir         = os.path.join(output_root_dir, "dashboard-data")
output_dir            = os.path.join(output_root_dir, "output-image")
os.makedirs(grid_json_dir, exist_ok=True)


def _section_setup() -> tuple[int, int]:
    """(num_tubs, section_size): command line, else what Step 1b recorded, else 60 / 6."""
    num_tubs, size = args.num_tubs, args.section_size
    path = os.path.join(metadata_dir, "fruit_flower_tracking_all.json")
    if (num_tubs is None or size is None) and os.path.exists(path):
        with open(path) as f:
            for vids in json.load(f).values():
                for v in vids if isinstance(vids, list) else []:
                    num_tubs = num_tubs or v.get("num_tubs")
                    size = size or v.get("section_size")
    return int(num_tubs or 60), int(size or 6)


NUM_TUBS, SECTION_SIZE = _section_setup()


def tub_grid_key(parent_grid: str, section: int) -> str:
    """Client-facing section name, no grid prefix/suffix: 'Section-3 ( tub13-18)'.
    (One row per cycle, so the grid name is never needed.)"""
    return ts.section_name(int(section), SECTION_SIZE, NUM_TUBS)


def _section_sort(key: str):
    n = ts.section_from_name(key)
    return (n if n is not None else 10 ** 6, key)


def _load_json(path: str, what: str) -> Optional[dict]:
    if not os.path.exists(path):
        print(f"ERROR: {what} not found: {path}")
        return None
    with open(path) as f:
        return json.load(f)


def load_final_tub_counts(raw: dict) -> Dict[str, dict]:
    """{grid: {tub: {fruit, flower}}} -> {"row1_tub3": {"fruit": n, "flower": n}}"""
    out: Dict[str, dict] = {}
    for grid, tubs in raw.items():
        if not isinstance(tubs, dict):
            continue
        for tub_id, c in tubs.items():
            out[tub_grid_key(grid, int(tub_id))] = {
                "fruit": int(c.get("fruit", 0)), "flower": int(c.get("flower", 0)),
                "bud": int(c.get("bud", 0))}
    return out


def build_frame_record(view: dict, date: str = DATE) -> dict:
    """One record per tub per side, in the prod per-frame schema."""
    leaves = view.get("leaves", [])
    prod_symptoms: List[dict] = []
    plants: List[dict] = []
    for ld in leaves:
        prod_symptoms.extend(ld.get("prod_symptoms", []))
        plants.append({
            "plant_id":        ld.get("leaf_id"),
            "bbox":            ld.get("bbox"),
            "confidence":      ld.get("confidence"),
            "leaf_area_px":    ld.get("leaf_area_px"),
            "leaf_area_mm2":   ld.get("leaf_area_mm2"),
            "symptom_count":   ld.get("symptom_count", 0),
            "symptom_classes": ld.get("symptom_classes", {}),
            "symptoms":        ld.get("symptoms", []),
        })
    total_px = round(sum((p["leaf_area_px"] or 0.0) for p in plants), 2)
    mm2 = [p["leaf_area_mm2"] for p in plants if p["leaf_area_mm2"] is not None]
    return {
        "row":           1,
        "column":        1,
        "date":          date,
        "seq":           1,
        "file_name":     view["file_name"],
        "status":        "success",
        "file_type":     "image",
        "symptoms":      prod_symptoms,
        "plant_number":  len(leaves),
        "fruits":        {"total_count": int(view.get("fruit", 0))},   # this side only
        "flower_number": int(view.get("flower", 0)),                  # this side only
        "bud_number":    int(view.get("bud", 0)),                     # this side only
        "total_leaf_area_px":  total_px,
        "total_leaf_area_mm2": round(sum(mm2), 2) if mm2 else None,
        "plants":        plants,
        "side":          view.get("side"),
        "count_source":  "video_tracking",
    }


def build_grid_level_analysis(grid_frames: Dict[str, List[dict]],
                              final_counts: Dict[str, dict]) -> dict:
    """Per tub: symptoms and leaves summed over its views (front + back are
    different sides of the tub), fruit/flower = Step 1b's combined count,
    used once."""
    analytics_grid: Dict[str, dict] = {}
    for tub_key in sorted(set(grid_frames) | set(final_counts),
                          key=_section_sort):
        frames = grid_frames.get(tub_key, [])
        entry: Dict[str, object] = {}
        leaf_count = 0
        area_px = 0.0
        area_mm2 = 0.0
        has_mm2 = False
        for rec in frames:
            leaf_count += rec.get("plant_number", 0)
            area_px += rec.get("total_leaf_area_px", 0) or 0
            if rec.get("total_leaf_area_mm2") is not None:
                area_mm2 += rec["total_leaf_area_mm2"]
                has_mm2 = True
            for sym in rec.get("symptoms", []):
                if not isinstance(sym, dict):
                    continue
                sc = sym.get("super_class", "NA")
                if sc in ("NA", "shine"):
                    continue
                if sc == "n":
                    sc = "spot"
                entry[sc] = entry.get(sc, 0) + 1

        if tub_key in final_counts:
            fruit = final_counts[tub_key]["fruit"]
            flower = final_counts[tub_key]["flower"]
            bud = final_counts[tub_key].get("bud", 0)
        else:   # no combined count (shouldn't happen): best single side
            fruit = max((r["fruits"]["total_count"] for r in frames), default=0)
            flower = max((r["flower_number"] for r in frames), default=0)
            bud = max((r.get("bud_number", 0) for r in frames), default=0)

        entry.update({
            "total_leaf_count":    leaf_count,
            "fruits":              {"total_count": fruit},
            "total_flower_count":  flower,
            "total_bud_count":     bud,
            "total_leaf_area_px":  round(area_px, 2),
            "total_leaf_area_mm2": round(area_mm2, 2) if has_mm2 else None,
        })
        analytics_grid[tub_key] = entry
    return analytics_grid


def remove_stale_tub_jsons(grids: List[str]) -> None:
    """Per-tub JSONs of these grids from earlier runs (old crop records, or tubs
    that were mis-numbered) are regenerated from scratch, so delete them."""
    for fn in os.listdir(grid_json_dir):
        if fn == "grid_level_analysis.json" or not fn.endswith(".json"):
            continue
        name = fn[:-len(".json")]
        if name.startswith("grid_"):
            name = name[len("grid_"):]
        if (any(fn.startswith(f"grid_{g}_tub") for g in grids)      # old per-tub files
                or ts.section_from_name(name) is not None):            # section files (old grid_ ones too)
            os.remove(os.path.join(grid_json_dir, fn))


# ─── Main ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t_start = datetime.now()
    try:
        counts_raw = _load_json(final_tub_counts_path, "Step 1b per-tub counts")
        analysis   = _load_json(tub_analysis_path, "Step 3 tub analysis")
        if counts_raw is None or analysis is None:
            print("Run Step 1b and Step 3 first (run_pipeline_farm1.py does both).")
            raise SystemExit(1)
        final_counts = load_final_tub_counts(counts_raw)
        print(f"[Counts] {len(final_counts)} tub(s) with tracked fruit/flower counts.")

        grids = sorted(set(analysis) | set(counts_raw))
        print(f"[Sections] {NUM_TUBS} tubs, {SECTION_SIZE} per section -> "
              f"{ts.num_sections(NUM_TUBS, SECTION_SIZE)} sections")
        remove_stale_tub_jsons(grids)

        grid_frames: Dict[str, List[dict]] = {}
        for grid, tubs in analysis.items():
            for tub_id, views in tubs.items():
                key = tub_grid_key(grid, int(tub_id))
                if key not in final_counts and final_counts:
                    print(f"  [skip] {key}: not in Step 1b's tub layout")
                    continue
                grid_frames[key] = [build_frame_record(v) for v in views]
        # tubs counted in the video but without a picture still get a file
        for key in final_counts:
            grid_frames.setdefault(key, [])

        for key, frames in sorted(grid_frames.items()):
            path = os.path.join(grid_json_dir, f"{key}.json")      # no grid_ prefix
            with open(path, "w") as f:
                json.dump({key: frames}, f, indent=4)
            print(f"  {key}: {len(frames)} view(s)  leaves={sum(r['plant_number'] for r in frames)}  "
                  f"symptoms={sum(len(r['symptoms']) for r in frames)}  -> {path}")

        analytics_grid = build_grid_level_analysis(grid_frames, final_counts)
        analysis_path = os.path.join(grid_json_dir, "grid_level_analysis.json")
        with open(analysis_path, "w") as f:
            json.dump(analytics_grid, f, indent=4)
        print(f"\nSaved: {analysis_path}")
        for k, v in analytics_grid.items():
            print(f"  {k:<14} fruit={v['fruits']['total_count']:>3}  flower={v['total_flower_count']:>3}  "
                  f"bud={v.get('total_bud_count', 0):>3}  "
                  f"leaves={v['total_leaf_count']:>3}")

        print(f"\n  Step 2 complete in {(datetime.now() - t_start).total_seconds():.1f}s")
        print(f"  Images    : {output_dir}")
        print(f"  JSON data : {grid_json_dir}\n")

        if args.no_upload:
            print("--no-upload: skipping S3 and DB upload.")
            raise SystemExit(0)

        s3_bucket_name = f"s3://grai-image/{CLIENT}/{SITE}/{GREENHOUSE}/{CYCLE}/"
        try:
            upload_to_s3(output_root_dir, s3_bucket_name)
            print("upload completed")
        except Exception as e:
            print("Upload failed", e)

        try:
            base_url = "https://insights.grai.life"
            upload_grid_analysis(base_url, CLIENT, SITE, GREENHOUSE, CYCLE, analytics_grid)
        except Exception as e:
            print(f"Error uploading to database: {e}")
            traceback.print_exc()

    except SystemExit:
        raise
    except Exception as e:
        print(f"Error in main execution: {e}")
        traceback.print_exc()
        raise SystemExit(1)
