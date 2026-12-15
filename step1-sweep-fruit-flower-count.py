# -*- coding: utf-8 -*-
from __future__ import annotations
"""
step1-sweep-fruit-flower-count.py
=================================
ALTERNATIVE Step 1 + 1b for the "U-shaped sweep" recording style. It does not
replace anything in the standard pipeline.

Recording style
---------------
Each tub is filmed close up in one continuous movement:

    start at the TOP of the tub -> move slowly DOWN -> at the bottom shift
    LEFT or RIGHT (depends on the row) -> move UP -> shift over to the next
    tub at the top -> DOWN again ...

so one tub = one "down" pass + one "up" pass, and the shift at the TOP (after
the up pass) is where one tub ends and the next one starts.

What this step does
-------------------
1. Crops away black bars (phone video exported in a landscape canvas).
2. Camera motion: the frame-to-frame shift (dx, dy) of the whole picture is
   measured with phase correlation (sparse optical flow when phase
   correlation is unsure). Summed up, it gives every frame an offset, so any
   image point turns into a fixed "wall" coordinate (u, v) = (x, y) - offset.
3. Tub segmentation from the motion direction: each frame is labelled DOWN,
   UP or SIDE, short wobbles are smoothed away, and a tub is closed by the
   first sideways move that comes after it has had both a down and an up
   pass. Works whether the sweep starts at the top or at the bottom, and for
   both row directions.
4. Detection with the same plant model as Step 1b
   (fragaria-frame-model-oct-2026.pt, fruit / flower classes) on every frame.
5. Tracking in wall coordinates (Hungarian matching per class, like Step 1b),
   so ids survive the continuous up / down / sideways movement.
6. Re-identification: if a fruit is hidden for a moment (leaf, motion blur,
   missed detections) its track breaks into pieces. Pieces of the same class
   that are never seen at the same time and land near each other in wall
   coordinates are checked in the real video frames: a patch around the
   fruit (with its surroundings) is cut from the last good frame of the
   first piece and searched for in the first frame of the second piece
   (normalised cross-correlation). Only if it is found where the second
   piece starts are they joined into one object. The whole sweep is one
   continuous shot, so a fruit seen on the down pass, during the sideways
   shift and again on the up pass keeps one id and is counted once.
4b. Detection runs at 640 (as Step 1b) and again at 416 on every frame:
   close-up fruit that fill a large part of the picture are only found at
   the smaller size. Boxes are merged per class.
7. Each counted fruit / flower goes to ONE tub: the tub segment of the frame
   where it was closest to the image centre.

14 Dec changes (see CHANGES.md)
---------------
* Default model fragaria-frame-strawberry-with-bud-dec.pt; bud is its own counted class
  (fruit / flower / bud). Thresholds are read from sweep_config.json.
* Default is ONE TOTAL per grid (no tub split, no tub pictures, Step 2 files not
  written). --per-tub brings back the tub split and the per-tub / Step 2 files.
* Part boxes of one flower are merged; tracking and duplicate joins are more
  aggressive. --legacy-count counts like 11 Dec for comparison.

15 Dec changes (see CHANGES.md)
---------------
* Three modes:
    (default)      tubs from the camera movement (one down+up sweep = one tub),
                   numbered in recording order from --start-tub, counts per
                   SECTION of --section-size tubs (6): "Section-1 ( tub1-6)".
    --per-tub      tub numbers read from the tub tags with OCR (EasyOCR, as in
                   Step 1), counts per TUB.
    --totals-only  the 14 Dec default: one total per grid, no Step 2 files.
* Leaves are counted (leaf class of the plant model, tracked like fruit, each
  leaf once) and checked for symptoms with fragaria-sym-strawbery-v3-july.pt,
  same rules and thresholds as Step 3. --no-leaves skips it.

Outputs (same tree as the standard pipeline)
-------
strawberry-output/<client>/<site>/<greenhouse>/<cycle>/
  tracking-metadata/fruit_flower_totals.json       {grid: {fruit, flower, bud, leaf, symptoms, symptom_classes, videos}}
  tracking-metadata/fruit_flower_per_tub.json      {grid: {"<section or tub>": {...same counts}}}   (Step 2 reads this)
  tracking-metadata/tub_analysis.json              {grid: {"<section or tub>": [view with leaves + symptoms]}}
  tracking-metadata/sweep_tracking_all.json        per video: tubs, sections, OCR numbering, motion phases, counts
  tracking-metadata/fruit-flower-objects/<grid>_<video>_objects.json   every counted object
  tracking-metadata/fruit-flower-objects/<grid>_<video>_leaves.json    every counted leaf + its symptoms
  tracking-cache/<grid>_<video>_sweep.npz          detections + motion (re-runs are fast)
  tracking-cache/<grid>_<video>_tags.json          OCR readings (--per-tub)
  tracking-videos/<grid>_<video>_sweep.mp4         annotated video (--debug-video)
  output-image/<grid>_section<N>/section<N>_sweep.jpg   all tubs of a section side by side (default)
  output-image/<grid>_tub<N>/tub<N>_sweep.jpg      key frames of the down and up pass (--per-tub)

Usage
-----
  # one video, straight from a file
  python step1-sweep-fruit-flower-count.py --video "PXL_...Room 5 A.mp4" \
      --cycle cycle40 --greenhouse room5 --grid row1 --start-tub 1 --debug-video

  # same folder layout as v7-ocr-step1.py: <grid-dir>/<greenhouse>/<cycle>/<grid>/*.mp4
  python step1-sweep-fruit-flower-count.py --cycle cycle40 --greenhouse room5 --grid-dir /path/to/videos

  Videos of one grid are processed in name order and tubs are numbered on
  from one video to the next (--start-tub, --tub-step -1 for rows numbered
  the other way).
"""

import argparse
import glob
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_device import DEVICE, report as _report_device, predict as _gpu_predict  # before torch/ultralytics

import tub_sections as ts   # section names, same as the sections Step 2
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

SCRIPT_DIR = Path(__file__).resolve().parent

CLIENT     = "fragaria"
SITE       = "narasapura"
GREENHOUSE = "farm1_row1"
CYCLE      = "cycle18"
GRID_DIR   = "/Users/grai/Desktop/fragaria/gouransh/strawberry-scouting/fragaria/narasapura"

# ─── Settings ──────────────────────────────────────────────────────────────────
PLANT_MODEL_PATH = str(SCRIPT_DIR / "fragaria-frame-strawberry-with-bud-dec.pt")   # classes bud, flower, fruit, bg, leaf

# Counted classes. Bud is its own class (counted separately from flower).
COUNT_CLASSES    = ("fruit", "flower", "bud")
LEAF_CLASS       = "leaf"
# Classes the model can mix up on the same object (a half-open flower boxed as
# "bud" in one frame and "flower" in the next). Their tracks are compared and an
# object seen as both is counted ONCE, as the class it was labelled most often.
CROSS_CLASS_DEDUP = (("bud", "flower"),)
CROSS_CLASS_DIST  = 0.50    # same spot = closer than this x size in most shared frames
CLASS_ALIASES    = {}       # e.g. {"bud": "flower"} would count buds as flowers again

# Detection (changing these re-detects the video on the next run)
DET_IMGSZ        = 640
DET_EXTRA_SIZES  = (416,)   # extra size for big close-up fruit
EXTRA_SIZE_MIN_FRAC = 0.15  # from the extra size keep only boxes >= this x picture width
FRAME_STRIDE     = 1
MIN_BOX_PX       = 12

# Tracking / joining internals (the main thresholds are in sweep_config.json)
MATCH_MIN_PX     = 25
MIN_PIECE_HITS   = 3
SHADOW_SHARE       = 0.60
SHADOW_MIN_SHARED  = 3
HANDOVER_SHARE     = 0.40
HANDOVER_DIST      = 0.50
PASS_JOIN_SIZE     = 2.5
PASS_JOIN_MIN_PX   = 40
LEAF_COVER         = 0.50
REID_SEARCH_FRAC = 0.30
REID_GATE_FRAC   = 0.80
REID_GATE_MIN_PX = 30
REID_MAX_TIME_S  = 30.0
REG_SCALE        = 0.5
REID_PATCH_FRAC  = 1.5
REID_MIN_SCORE   = 0.55

# Sections (default output): tubs found from the camera movement, numbered in
# recording order from --start-tub, and grouped in sections of this many tubs
SECTION_SIZE     = 6

# Leaves (plant model "leaf" class, tracked through the sweep like the fruit)
LEAF_COUNT_CONF     = 0.50  # best confidence a leaf needs to be counted
LEAF_CONF_FRAMES    = 3     # frames at/above LEAF_COUNT_CONF
LEAF_TRACK_MIN_CONF = 0.25  # leaf boxes below this are not tracked at all
LEAF_MIN_HITS       = 8     # frames a leaf must be seen in

# Symptoms (same model and rules as Step 3), checked on each counted leaf in
# the frame where that leaf is biggest near the picture centre
SYMPTOM_MODEL_PATH = str(SCRIPT_DIR / "fragaria-sym-strawbery-v3-july.pt")
PLANT_CONF, PLANT_IOU = 0.10, 0.30          # plant model pass for the leaf outlines
SYMPTOM_PREDICT_CONF, SYMPTOM_IOU = 0.10, 0.50
SYMPTOM_CONF = {"discoloration": 0.35, "necrosis": 0.2, "leaf curl": 0.95, "leaf damage": 1.2}
SYMPTOM_POLYGON_BUFFER = {"leaf damage": 7, "necrosis": 10, "discoloration": 7, "leaf curl": 10}
SYMPTOM_MIN_AREA_RATIO = {"discoloration": 0.025, "necrosis": 0.008, "leaf damage": 0.015, "leaf curl": 0.0}
SYMPTOM_AREA_RATIO_MAX = 0.95
MIN_SYMPTOM_BOX_AREA   = 80
MIN_LEAF_OVERLAP_RATIO = 0.25
SYM_NMS_IOU            = 0.45
MARGIN_BUFFER_PX       = 25
TIP_ZONE_FRACTION      = 0.3
LEAF_MASK_MATCH_IOU    = 0.30   # a tracked leaf box must overlap the leaf mask this much

# Tag OCR (--per-tub): handwritten tub numbers on the pipe, read with EasyOCR
OCR_EVERY        = 10      # read every Nth frame
OCR_SCALE        = 0.6     # frames are shrunk to this before OCR (speed)
OCR_MIN_CONF     = 0.20    # EasyOCR confidence a reading needs
OCR_MAX_TAG      = 500     # higher numbers are not tags
OCR_MIN_H_FRAC   = 0.012   # digit height must be at least this x picture height
OCR_ANCHOR_SCORE = 0.8     # a tub segment needs this much reading weight to fix its own number

# Camera motion / tub segmentation
MOTION_SCALE     = 0.25
MOTION_MIN_RESP  = 0.15
SMOOTH_S         = 0.40
MIN_SPEED_FRAC   = 0.0015
DIR_RATIO        = 1.3
MIN_RUN_S        = 0.30
MIN_VERT_TRAVEL  = 0.12
MIN_SIDE_TRAVEL  = 0.08
SWEEP_START      = "top"
BLACK_LEVEL      = 18

# ─── Thresholds ────────────────────────────────────────────────────────────────
# Only the class confidences are in sweep_config.json (the values that get
# changed); everything else is set here.
CLASS_CONF       = {"fruit": 0.60, "flower": 0.50, "bud": 0.50}  # default only; set in sweep_config.json
CONF_FRAMES      = {"fruit": 3, "flower": 3, "bud": 3}           # frames at/above CLASS_CONF
MIN_MEDIAN_CONF  = {"fruit": 0.30, "flower": 0.30, "bud": 0.30}  # median confidence over its frames
MIN_HITS         = 8        # frames an object must be seen in
DET_PREDICT_CONF = 0.05     # model confidence floor
DET_IOU          = 0.30     # model NMS IoU
MERGE_IOU        = 0.50     # merge boxes from the two detection sizes above this IoU
LEAF_VETO_SHARE  = 0.35     # dropped as leaf if covered by a leaf box in this share of frames (null = off)
NEST_SUPPRESS    = 0.70     # drop a box this much inside a stronger one of the same class
PART_MERGE_FRAC  = {"fruit": 0.70, "flower": 0.25, "bud": 0.25}  # merge part boxes overlapping this much
MATCH_DIST_FRAC  = 0.75     # track matching gate, x box size
MAX_GAP          = 20       # frames a track may be unseen
SHADOW_DIST      = {"fruit": 0.50, "flower": 0.80, "bud": 0.80}  # twin tracks closer than this x size = one object
HANDOVER_END_DIST = {"fruit": 0.0, "flower": 0.80, "bud": 0.80}  # petal box growing into the flower (0 = off)
PASS_JOIN_DIST   = 1.00     # down/up pass pieces closer than this x size = one object

_cfg_p = argparse.ArgumentParser(add_help=False)
_cfg_p.add_argument("--config", default=str(SCRIPT_DIR / "sweep_config.json"))
CONFIG_PATH = os.path.abspath(_cfg_p.parse_known_args()[0].config)


def load_config(path: str) -> dict:
    """sweep_config.json = {"fruit": 0.60, "flower": 0.50, "bud": 0.50}: the
    confidence each class needs to be counted (CLASS_CONF)."""
    if not os.path.exists(path):
        print(f"WARNING: {path} not found, using the class confidences written in the script")
        return {}
    with open(path, encoding="utf-8") as f:
        try:
            cfg = json.load(f)
        except json.JSONDecodeError as e:
            raise SystemExit(f"ERROR: {path} is not valid JSON: {e}")
    bad = sorted(set(cfg) - set(COUNT_CLASSES))
    if bad:
        raise SystemExit(f"ERROR: {path}: unknown class(es) {bad}; use {list(COUNT_CLASSES)}")
    for k, v in cfg.items():
        if not isinstance(v, (int, float)) or not 0 <= v <= 1:
            raise SystemExit(f"ERROR: {path}: {k} must be a number between 0 and 1")
    return {"CLASS_CONF": {**CLASS_CONF, **{k: float(v) for k, v in cfg.items()}}}


CONFIG = load_config(CONFIG_PATH)
globals().update(CONFIG)

# ─── CLI ───────────────────────────────────────────────────────────────────────
_p = argparse.ArgumentParser(description="Sweep recording: count fruit/flowers per tub")
_p.add_argument("--client"); _p.add_argument("--site"); _p.add_argument("--greenhouse")
_p.add_argument("--cycle"); _p.add_argument("-d", "--date")
_p.add_argument("--grid-dir", default=None, help="root folder: <grid-dir>/<greenhouse>/<cycle>/<grid>/*.mp4")
_p.add_argument("--video", action="append", default=[], help="video file(s); skips the folder scan")
_p.add_argument("--grid", default="row1", help="grid name for --video (default row1)")
_p.add_argument("--start-tub", type=int, default=1, help="number of the first tub in the first video")
_p.add_argument("--tub-step", type=int, default=1, choices=[1, -1], help="-1 if tub numbers go down")
_p.add_argument("--sweep-start", choices=["top", "bottom"], default=None,
                help="where each tub's sweep starts (default top)")
_p.add_argument("--imgsz", type=int, nargs="+", default=None,
                help="detection size(s), default 640 416 (model trained at 640)")
_p.add_argument("--model", default=PLANT_MODEL_PATH, help="plant model (default: PLANT_MODEL_PATH in the settings file)")
_p.add_argument("--config", default=CONFIG_PATH, help="settings file (default: sweep_config.json next to the script)")
_p.add_argument("--force", action="store_true", help="recompute detection/motion even if cached")
_p.add_argument("--debug-video", action="store_true", help="write an annotated video per input")
_p.add_argument("--max-frames", type=int, default=0, help="testing: only the first N frames")
_p.add_argument("--per-tub", action="store_true",
                help="count per TUB, with tub numbers read from the tags (OCR). "
                     "Default: tubs found from the camera movement, counted per section")
_p.add_argument("--section-size", type=int, default=None, help="tubs per section (default 6)")
_p.add_argument("--totals-only", action="store_true",
                help="no tub split at all: one total per grid (no pictures, no Step 2 files)")
_p.add_argument("--no-leaves", action="store_true", help="skip leaf counting and symptom detection")
_p.add_argument("--symptom-model", default=None, help="symptom model file")
_p.add_argument("--legacy-count", action="store_true",
                help="count like the 11 Dec version (no over-count fixes), for comparison")
_args, _ = _p.parse_known_args()
CLIENT     = _args.client or CLIENT
SITE       = _args.site or SITE
GREENHOUSE = _args.greenhouse or GREENHOUSE
CYCLE      = _args.cycle or CYCLE
GRID_DIR   = _args.grid_dir or GRID_DIR
if _args.imgsz:
    DET_IMGSZ, DET_EXTRA_SIZES = _args.imgsz[0], tuple(_args.imgsz[1:])
SWEEP_START = _args.sweep_start or SWEEP_START
if _args.section_size:
    SECTION_SIZE = _args.section_size
if _args.symptom_model:
    SYMPTOM_MODEL_PATH = _args.symptom_model
if _args.legacy_count:              # 11 Dec tracking settings
    MATCH_DIST_FRAC, MAX_GAP = 0.55, 12

output_root_dir = os.path.join("strawberry-output", CLIENT, SITE, GREENHOUSE, CYCLE)
metadata_dir    = os.path.join(output_root_dir, "tracking-metadata")
cache_dir       = os.path.join(output_root_dir, "tracking-cache")
debug_dir       = os.path.join(output_root_dir, "tracking-videos")
image_dir       = os.path.join(output_root_dir, "output-image")
objects_dir     = os.path.join(metadata_dir, "fruit-flower-objects")
OUT_PATH        = os.path.join(metadata_dir, "sweep_tracking_all.json")
PER_TUB_PATH    = os.path.join(metadata_dir, "fruit_flower_per_tub.json")
ANALYSIS_PATH   = os.path.join(metadata_dir, "tub_analysis.json")
TOTALS_PATH     = os.path.join(metadata_dir, "fruit_flower_totals.json")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Content box (black bars), camera motion, detection — one pass, cached
# ═══════════════════════════════════════════════════════════════════════════════

def content_box(video_path: str, n: int = 12) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the picture inside black bars, from n frames."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    acc = None
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * total / n))
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        acc = g if acc is None else np.maximum(acc, g)
    cap.release()
    if acc is None:
        raise RuntimeError("cannot read video")
    cols = np.where(np.percentile(acc, 90, axis=0) > BLACK_LEVEL)[0]
    rows = np.where(np.percentile(acc, 90, axis=1) > BLACK_LEVEL)[0]
    h, w = acc.shape
    if len(cols) == 0 or len(rows) == 0:
        return 0, 0, w, h
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
    # tiny bars are noise; keep the full frame then
    if x1 - x0 > 0.97 * w: x0, x1 = 0, w
    if y1 - y0 > 0.97 * h: y0, y1 = 0, h
    return x0, y0, x1, y1


def _flow_shift(prev_g: np.ndarray, g: np.ndarray) -> tuple[float, float] | None:
    p0 = cv2.goodFeaturesToTrack(prev_g.astype(np.uint8), 300, 0.01, 8)
    if p0 is None or len(p0) < 10:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_g.astype(np.uint8), g.astype(np.uint8), p0, None,
                                         winSize=(21, 21), maxLevel=4)
    ok = st.ravel() == 1
    if ok.sum() < 10:
        return None
    d = (p1[ok] - p0[ok]).reshape(-1, 2)
    return float(np.median(d[:, 0])), float(np.median(d[:, 1]))


def merge_boxes(arr: np.ndarray) -> np.ndarray:
    """Per-class NMS over boxes from several input sizes (keeps the best)."""
    keep = []
    for c in np.unique(arr[:, 5]):
        a = arr[arr[:, 5] == c]
        a = a[np.argsort(-a[:, 4])]
        while len(a):
            keep.append(a[0])
            xx0 = np.maximum(a[0, 0], a[1:, 0]); yy0 = np.maximum(a[0, 1], a[1:, 1])
            xx1 = np.minimum(a[0, 2], a[1:, 2]); yy1 = np.minimum(a[0, 3], a[1:, 3])
            inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
            area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
            iou = inter / (area(a[0]) + area(a[1:]) - inter + 1e-9)
            a = a[1:][iou < MERGE_IOU]
    return np.array(keep) if keep else np.zeros((0, 6))


def detect_video(video_path: str, model, names: dict) -> dict:
    x0, y0, x1, y1 = content_box(video_path)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = x1 - x0, y1 - y0
    print(f"    picture area x={x0}-{x1} y={y0}-{y1} ({W}x{H}) of "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, {fps:.1f} fps")
    min_box = MIN_BOX_PX * max(W, H) / DET_IMGSZ / 3.0   # ~12 px at the old 1920 px videos
    dets, dxs, dys, resp = [], [], [], []
    prev_g, win = None, None
    t0 = time.time(); i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (_args.max_frames and i >= _args.max_frames):
            break
        frame = frame[y0:y1, x0:x1]
        g = cv2.cvtColor(cv2.resize(frame, None, fx=MOTION_SCALE, fy=MOTION_SCALE,
                                    interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        dx = dy = 0.0; r = 1.0
        if prev_g is None:
            win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
        else:
            (dx, dy), r = cv2.phaseCorrelate(prev_g, g, win)
            if r < MOTION_MIN_RESP:
                fl = _flow_shift(prev_g, g)
                if fl is not None:
                    dx, dy = fl
        prev_g = g
        dxs.append(dx / MOTION_SCALE); dys.append(dy / MOTION_SCALE); resp.append(r)

        if i % FRAME_STRIDE == 0:
            parts = []
            for sz in (DET_IMGSZ,) + tuple(DET_EXTRA_SIZES):
                b = _gpu_predict(model, frame, conf=DET_PREDICT_CONF, iou=DET_IOU, imgsz=sz,
                                 device=DEVICE, verbose=False)[0].boxes
                if len(b):
                    a = np.column_stack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                                         b.cls.cpu().numpy()])
                    if sz != DET_IMGSZ and EXTRA_SIZE_MIN_FRAC > 0 and not _args.legacy_count:
                        side = np.minimum(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1])
                        a = a[side >= EXTRA_SIZE_MIN_FRAC * W]
                    parts.append(a)
            arr = merge_boxes(np.vstack(parts)) if parts else np.zeros((0, 6))
            if len(arr):
                bw = arr[:, 2] - arr[:, 0]; bh = arr[:, 3] - arr[:, 1]
                arr = arr[(bw >= min_box) & (bh >= min_box)]
        else:
            arr = np.zeros((0, 6))
        dets.append(arr.astype(np.float32))
        i += 1
        if i % 50 == 0:
            print(f"    {i} frames  ({i / max(time.time() - t0, 1e-6):.1f} fps)", flush=True)
    cap.release()
    return {"dets": dets, "dx": np.array(dxs), "dy": np.array(dys), "resp": np.array(resp),
            "box": (x0, y0, x1, y1), "w": W, "h": H, "fps": fps, "names": names}


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Segmentation of the sweep into tubs from the camera motion
# ═══════════════════════════════════════════════════════════════════════════════

def _runs(labels: list[str]) -> list[list]:
    out: list[list] = []
    for i, l in enumerate(labels):
        if out and out[-1][0] == l:
            out[-1][2] = i + 1
        else:
            out.append([l, i, i + 1])
    return out


def segment_sweep(data: dict) -> dict:
    """Split the video into tubs.

    Camera velocity (+x right, +y down) = minus the picture's shift.
    Returns {"phases": [...], "tubs": [{"start", "end", "complete", ...}], "labels": [...]}.
    """
    fps, W, H = data["fps"], data["w"], data["h"]
    vx = -data["dx"]; vy = -data["dy"]
    n = len(vx)
    k = max(3, int(round(SMOOTH_S * fps)) | 1)
    pad = k // 2
    def smooth(a):
        a = np.pad(a, pad, mode="edge")
        med = np.array([np.median(a[i:i + k]) for i in range(n)])
        return np.convolve(np.pad(med, pad, mode="edge"), np.ones(k) / k, mode="valid")
    svx, svy = smooth(vx), smooth(vy)
    min_speed = MIN_SPEED_FRAC * H
    labels = []
    for a, b in zip(svx, svy):
        if max(abs(a), abs(b)) < min_speed:
            labels.append("S")
        elif abs(b) >= DIR_RATIO * abs(a):
            labels.append("D" if b > 0 else "U")
        elif abs(a) >= DIR_RATIO * abs(b):
            labels.append("H")
        else:   # diagonal: keep the stronger component
            labels.append(("D" if b > 0 else "U") if abs(b) > abs(a) else "H")

    # absorb short runs and stills into neighbours (repeat until stable)
    min_run = max(1, int(MIN_RUN_S * fps))
    for _ in range(10):
        runs = _runs(labels); changed = False
        for idx, (l, s, e) in enumerate(runs):
            if l == "S" or e - s < min_run:
                prev_l = runs[idx - 1][0] if idx > 0 else None
                next_l = runs[idx + 1][0] if idx + 1 < len(runs) else None
                new = prev_l if prev_l not in (None, "S") else next_l
                if new and new != "S" and new != l:
                    labels[s:e] = [new] * (e - s); changed = True
        if not changed:
            break

    # phases with travel; passes too short to be real are absorbed as well
    def phases_of(lbls):
        ph = []
        for l, s, e in _runs(lbls):
            ph.append({"dir": l, "start": s, "end": e,
                       "travel_x": float(vx[s:e].sum()), "travel_y": float(vy[s:e].sum())})
        return ph
    for _ in range(10):
        ph = phases_of(labels); changed = False
        for idx, p in enumerate(ph):
            weak = ((p["dir"] in "DU" and abs(p["travel_y"]) < MIN_VERT_TRAVEL * H) or
                    (p["dir"] == "H" and abs(p["travel_x"]) < MIN_SIDE_TRAVEL * W) or p["dir"] == "S")
            if weak and len(ph) > 1:
                nb = ph[idx - 1] if idx > 0 else ph[idx + 1]
                if idx > 0 and idx + 1 < len(ph):   # prefer the longer neighbour
                    a, b = ph[idx - 1], ph[idx + 1]
                    nb = a if (a["end"] - a["start"]) >= (b["end"] - b["start"]) else b
                labels[p["start"]:p["end"]] = [nb["dir"]] * (p["end"] - p["start"])
                changed = True
                break
        if not changed:
            break
    phases = phases_of(labels)

    # tubs. The sideways move between two vertical passes is either INSIDE a
    # tub (at the bottom when the sweep starts at the top: DOWN -> side -> UP)
    # or BETWEEN two tubs (UP -> side -> DOWN). Cut in the middle of every
    # between-tubs move (or where UP turns into DOWN if there was no clear
    # sideways move).
    first, second = ("D", "U") if SWEEP_START == "top" else ("U", "D")
    vert = [i for i, p in enumerate(phases) if p["dir"] in "DU"]
    cuts = []
    for a, b in zip(vert, vert[1:]):
        if phases[a]["dir"] == second and phases[b]["dir"] == first:
            side = [phases[i] for i in range(a + 1, b) if phases[i]["dir"] == "H"]
            if side:
                cuts.append((side[0]["start"] + side[-1]["end"]) // 2)
            else:
                cuts.append(phases[a]["end"])
    bounds = [0] + cuts + [n]
    tubs = [{"start": s0, "end": e0} for s0, e0 in zip(bounds, bounds[1:]) if e0 > s0]
    for t in tubs:
        dirs = [p["dir"] for p in phases if p["start"] < t["end"] and p["end"] > t["start"]]
        t["passes"] = "".join(d for d in dirs)
        t["complete"] = "D" in dirs and "U" in dirs
        t["seconds"] = round((t["end"] - t["start"]) / fps, 2)
    side = float(sum(p["travel_x"] for p in phases if p["dir"] == "H"))
    return {"phases": phases, "tubs": tubs, "labels": labels,
            "row_direction": "right" if side > 0 else "left"}


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Tracking in wall coordinates
# ═══════════════════════════════════════════════════════════════════════════════

class Track:
    __slots__ = ("cls", "obs", "last_f", "u", "v", "size")

    def __init__(self, cls, f, u, v, size, x, y, conf):
        self.cls = cls
        self.obs = [(f, u, v, size, x, y, conf)]   # frame, wall u, wall v, size, image x, image y, conf
        self.last_f = f
        self.u, self.v, self.size = u, v, size

    def add(self, f, u, v, size, x, y, conf):
        self.obs.append((f, u, v, size, x, y, conf))
        self.last_f = f
        self.u = 0.5 * self.u + 0.5 * u
        self.v = 0.5 * self.v + 0.5 * v
        self.size = 0.7 * self.size + 0.3 * size

    @property
    def hits(self): return len(self.obs)
    @property
    def max_conf(self): return max(o[6] for o in self.obs)
    @property
    def first_f(self): return self.obs[0][0]
    @property
    def med_size(self): return float(np.median([o[3] for o in self.obs]))


def track_objects(data: dict, offx: np.ndarray, offy: np.ndarray, classes=None) -> list[Track]:
    names = data["names"]
    tracks: list[Track] = []
    active: dict[int, list[Track]] = defaultdict(list)
    count_cls = [k for k, v in names.items() if v in (classes or COUNT_CLASSES)]
    for f, arr in enumerate(data["dets"]):
        for c in count_cls:
            act = [t for t in active[c] if f - t.last_f <= MAX_GAP]
            sel = arr[arr[:, 5] == c] if len(arr) else arr
            if len(sel) == 0:
                active[c] = act; continue
            xs = (sel[:, 0] + sel[:, 2]) / 2; ys = (sel[:, 1] + sel[:, 3]) / 2
            us = xs - offx[f]; vs = ys - offy[f]
            sizes = np.sqrt((sel[:, 2] - sel[:, 0]) * (sel[:, 3] - sel[:, 1]))
            matched = set()
            if act:
                cost = np.full((len(act), len(sel)), 1e6)
                for i, t in enumerate(act):
                    d = np.hypot(us - t.u, vs - t.v)
                    gate = np.maximum(MATCH_MIN_PX, MATCH_DIST_FRAC * np.maximum(sizes, t.size))
                    gate = gate * (1 + 0.15 * (f - t.last_f - 1))
                    ok = d <= gate
                    cost[i, ok] = d[ok] / gate[ok]
                ri, ci = linear_sum_assignment(cost)
                for i, j in zip(ri, ci):
                    if cost[i, j] < 1e5:
                        act[i].add(f, us[j], vs[j], sizes[j], xs[j], ys[j], sel[j, 4]); matched.add(j)
            for j in range(len(sel)):
                if j not in matched:
                    t = Track(int(c), f, us[j], vs[j], sizes[j], xs[j], ys[j], sel[j, 4])
                    tracks.append(t); act.append(t)
            active[c] = act
    return tracks


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Re-identification across passes (verified in the video frames)
# ═══════════════════════════════════════════════════════════════════════════════

def read_frames(video_path: str, box, wanted: set[int], scale: float) -> dict[int, np.ndarray]:
    x0, y0, x1, y1 = box
    out = {}
    if not wanted:
        return out
    last = max(wanted)
    cap = cv2.VideoCapture(video_path); f = 0
    while f <= last:
        ok = cap.grab()
        if not ok:
            break
        if f in wanted:
            _, fr = cap.retrieve()
            g = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            out[f] = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        f += 1
    cap.release()
    return out


def reidentify(pieces: list[Track], video_path: str, data: dict) -> tuple[list[list[Track]], dict]:
    """Join track pieces of one object. Returns groups of pieces + stats."""
    fps, H = data["fps"], data["h"]
    n = len(pieces)
    spans = [(t.first_f, t.last_f) for t in pieces]
    cands = []
    for i in range(n):
        for j in range(n):
            a, b = pieces[i], pieces[j]
            if i == j or a.cls != b.cls or spans[i][1] >= spans[j][0]:
                continue          # j must start after i ended
            if (spans[j][0] - spans[i][1]) / fps > REID_MAX_TIME_S:
                continue
            ea = a.obs[-1]; sb = b.obs[0]
            if np.hypot(ea[1] - sb[1], ea[2] - sb[2]) < REID_SEARCH_FRAC * H:
                cands.append((i, j))
    stats = {"candidates": len(cands), "verified": 0, "no_template": 0}
    if not cands:
        return [[t] for t in pieces], stats

    offx = np.cumsum(data["dx"]); offy = np.cumsum(data["dy"])
    W = data["w"]

    def ref_obs(t: Track):
        """Observation of the piece used as the template: among its last 10,
        the one nearest the picture centre (a fruit leaving the picture is cut)."""
        tail = t.obs[-10:]
        return min(tail, key=lambda o: ((o[4] - W / 2) / W) ** 2 + ((o[5] - H / 2) / H) ** 2)

    wanted = set()
    for i, j in cands:
        wanted.add(ref_obs(pieces[i])[0]); wanted.add(pieces[j].obs[0][0])
    frames = read_frames(video_path, data["box"], wanted, REG_SCALE)
    sc = REG_SCALE
    scored = []
    for i, j in cands:
        ea, sb = ref_obs(pieces[i]), pieces[j].obs[0]
        fa, fb = int(ea[0]), int(sb[0])
        if fa not in frames or fb not in frames:
            continue
        A, B = frames[fa], frames[fb]
        size = max(pieces[i].med_size, pieces[j].med_size)
        half = int(np.clip(REID_PATCH_FRAC * size, 40, 260) * sc)
        cx, cy = int(ea[4] * sc), int(ea[5] * sc)
        tx0, ty0 = max(0, cx - half), max(0, cy - half)
        tx1, ty1 = min(A.shape[1], cx + half), min(A.shape[0], cy + half)
        if (tx1 - tx0) * (ty1 - ty0) < 0.4 * (2 * half) ** 2:
            stats["no_template"] += 1; continue
        tpl = A[ty0:ty1, tx0:tx1]
        # where the camera motion says the template should be in frame fb
        px = (tx0 + offx[fb] * sc - offx[fa] * sc); py = (ty0 + offy[fb] * sc - offy[fa] * sc)
        R = int(REID_SEARCH_FRAC * H * sc)
        sx0, sy0 = int(max(0, px - R)), int(max(0, py - R))
        sx1 = int(min(B.shape[1], px + R + tpl.shape[1])); sy1 = int(min(B.shape[0], py + R + tpl.shape[0]))
        if sx1 - sx0 < tpl.shape[1] + 2 or sy1 - sy0 < tpl.shape[0] + 2:
            stats["no_template"] += 1; continue
        res = cv2.matchTemplate(B[sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < REID_MIN_SCORE:
            continue
        mx = (sx0 + loc[0] + (cx - tx0)) / sc; my = (sy0 + loc[1] + (cy - ty0)) / sc
        d = float(np.hypot(mx - sb[4], my - sb[5]))
        gate = max(REID_GATE_MIN_PX, REID_GATE_FRAC * size)
        if d < gate:
            scored.append((d / gate - score, i, j))
    scored.sort()

    # greedy union, groups never seen at the same time
    parent = list(range(n))
    members = {i: [i] for i in range(n)}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def overlap(ga, gb):
        for x in members[ga]:
            for y in members[gb]:
                if min(spans[x][1], spans[y][1]) - max(spans[x][0], spans[y][0]) > 2:
                    return True
        return False
    for _, i, j in scored:
        ri, rj = find(i), find(j)
        if ri == rj or overlap(ri, rj):
            continue
        parent[rj] = ri; members[ri] += members.pop(rj); stats["verified"] += 1
    groups = [[pieces[k] for k in sorted(ms, key=lambda k: spans[k][0])] for ms in members.values()]
    return groups, stats


# ═══════════════════════════════════════════════════════════════════════════════
# 4b. Over-count fixes
# ═══════════════════════════════════════════════════════════════════════════════

def suppress_nested(data: dict) -> dict:
    """Drop same-class boxes lying mostly inside a stronger box of the same frame."""
    out = []
    for arr in data["dets"]:
        if len(arr) < 2:
            out.append(arr); continue
        keep = np.ones(len(arr), bool)
        order = np.argsort(-arr[:, 4])
        area = (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])
        for a_i, i in enumerate(order):
            if not keep[i]:
                continue
            for j in order[a_i + 1:]:
                if not keep[j] or arr[j, 5] != arr[i, 5]:
                    continue
                iw = min(arr[i, 2], arr[j, 2]) - max(arr[i, 0], arr[j, 0])
                ih = min(arr[i, 3], arr[j, 3]) - max(arr[i, 1], arr[j, 1])
                if iw > 0 and ih > 0 and iw * ih >= NEST_SUPPRESS * min(area[i], area[j]):
                    keep[j] = False
        out.append(arr[keep])
    d = dict(data); d["dets"] = out
    return d


def alias_classes(data: dict, names: dict) -> dict:
    """Relabel alias classes (bud -> flower) for tracking and counting. The
    original class is kept in column 6 of every detection."""
    inv = {v: k for k, v in names.items()}
    remap = {inv[a]: inv[b] for a, b in CLASS_ALIASES.items() if a in inv and b in inv}
    out = []
    for arr in data["dets"]:
        arr = np.asarray(arr, dtype=np.float32)
        a = np.zeros((len(arr), 7), np.float32)
        if len(arr):
            a[:, :6] = arr[:, :6]; a[:, 6] = arr[:, 5]
            for src, dst in remap.items():
                a[arr[:, 5] == src, 5] = dst
        out.append(a)
    d = dict(data); d["dets"] = out
    return d


def merge_parts(data: dict, names: dict) -> dict:
    """Merge boxes of one class that cover parts of the same object (see
    PART_MERGE_FRAC) into one box spanning them, with the best confidence."""
    out = []
    for arr in data["dets"]:
        if len(arr) < 2:
            out.append(arr); continue
        keep_rows = []
        for c in np.unique(arr[:, 5]):
            a = arr[arr[:, 5] == c]
            frac = PART_MERGE_FRAC.get(names.get(int(c), ""), None)
            if frac is None or len(a) < 2:
                keep_rows.append(a); continue
            area = np.maximum((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), 1e-6)
            n = len(a); parent = list(range(n))
            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]; x = parent[x]
                return x
            for i in range(n):
                for j in range(i + 1, n):
                    iw = min(a[i, 2], a[j, 2]) - max(a[i, 0], a[j, 0])
                    ih = min(a[i, 3], a[j, 3]) - max(a[i, 1], a[j, 1])
                    if iw > 0 and ih > 0 and iw * ih >= frac * min(area[i], area[j]):
                        parent[find(j)] = find(i)
            groups = defaultdict(list)
            for i in range(n):
                groups[find(i)].append(i)
            for idx in groups.values():
                g = a[idx]
                if len(idx) == 1:
                    keep_rows.append(g); continue
                best = g[np.argmax(g[:, 4])].copy()
                best[0], best[1] = g[:, 0].min(), g[:, 1].min()
                best[2], best[3] = g[:, 2].max(), g[:, 3].max()
                keep_rows.append(best[None])
        out.append(np.vstack(keep_rows).astype(np.float32))
    d = dict(data); d["dets"] = out
    return d


def _group_obs(g):
    return sorted([o for t in g for o in t.obs], key=lambda o: o[0])


def _spans_overlap(ga, gb, slack=2):
    for x in ga:
        for y in gb:
            if min(x.last_f, y.last_f) - max(x.first_f, y.first_f) > slack:
                return True
    return False


def join_twins(groups: list[list[Track]], names: dict | None = None) -> tuple[list[list[Track]], int]:
    """Join groups of one class seen at the same time on top of each other."""
    n = len(groups)
    pos = []
    for g in groups:
        d = {}
        for o in _group_obs(g):
            d.setdefault(o[0], o)
        pos.append(d)
    med = []
    for d in pos:
        ob = list(d.values())
        med.append((float(np.median([o[1] for o in ob])), float(np.median([o[2] for o in ob])),
                    float(np.median([o[3] for o in ob]))))
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    joins = 0
    for i in range(n):
        for j in range(i + 1, n):
            if groups[i][0].cls != groups[j][0].cls:
                continue
            shared = pos[i].keys() & pos[j].keys()
            if len(shared) < SHADOW_MIN_SHARED:
                continue
            close = 0
            sd = SHADOW_DIST.get((names or {}).get(groups[i][0].cls, ""), 0.5)
            for f in shared:
                a, b = pos[i][f], pos[j][f]
                if np.hypot(a[4] - b[4], a[5] - b[5]) < sd * max(a[3], b[3]):
                    close += 1
            same = close >= SHADOW_SHARE * len(shared)
            hd = HANDOVER_END_DIST.get((names or {}).get(groups[i][0].cls, ""), 0)
            if not same and hd:
                ei, ej = max(pos[i]), max(pos[j])
                first, other = (i, j) if ei <= ej else (j, i)
                end = min(ei, ej)
                if min(pos[other]) < end:
                    near = [f for f in pos[other] if abs(f - end) <= 3]
                    if near:
                        a = pos[first][end]
                        b = pos[other][min(near, key=lambda f: abs(f - end))]
                        same = np.hypot(a[4] - b[4], a[5] - b[5]) < hd * max(a[3], b[3])
            if not same and len(shared) <= HANDOVER_SHARE * min(len(pos[i]), len(pos[j])):
                # hand-over: one track takes over from the other with a short
                # overlap, both at the same wall position
                wi, wj = med[i], med[j]
                same = np.hypot(wi[0] - wj[0], wi[1] - wj[1]) < HANDOVER_DIST * max(wi[2], wj[2])
            if same:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri; joins += 1
    out = defaultdict(list)
    for i in range(n):
        out[find(i)] += groups[i]
    return list(out.values()), joins


def join_cross_class(groups: list[list[Track]], names: dict) -> tuple[list[list[Track]], int]:
    """An object labelled as two classes (bud in some frames, flower in others)
    is tracked once per class. Tracks of the classes in CROSS_CLASS_DEDUP that sit
    on the same spot in most of their shared frames are joined; the object takes
    the class it was labelled most often (put first in the group)."""
    pairs = {frozenset(p) for p in CROSS_CLASS_DEDUP}
    n = len(groups)
    pos = []
    for g in groups:
        d = {}
        for o in _group_obs(g):
            d.setdefault(o[0], o)
        pos.append(d)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    joins = 0
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = names[groups[i][0].cls], names[groups[j][0].cls]
            if ci == cj or frozenset((ci, cj)) not in pairs:
                continue
            shared = pos[i].keys() & pos[j].keys()
            if len(shared) < SHADOW_MIN_SHARED:
                # labels that alternate leave no shared frames: compare the
                # median spot of two pieces that hand over to each other
                si, sj = (min(pos[i]), max(pos[i])), (min(pos[j]), max(pos[j]))
                if max(si[0], sj[0]) - min(si[1], sj[1]) > MAX_GAP:
                    continue
                mi = np.median([[o[1], o[2], o[3]] for o in pos[i].values()], axis=0)
                mj = np.median([[o[1], o[2], o[3]] for o in pos[j].values()], axis=0)
                same = np.hypot(mi[0] - mj[0], mi[1] - mj[1]) < CROSS_CLASS_DIST * max(mi[2], mj[2])
            else:
                close = sum(1 for f in shared
                            if np.hypot(pos[i][f][4] - pos[j][f][4], pos[i][f][5] - pos[j][f][5])
                            < CROSS_CLASS_DIST * max(pos[i][f][3], pos[j][f][3]))
                same = close >= SHADOW_SHARE * len(shared)
            if same:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri; joins += 1
    out = defaultdict(list)
    for i in range(n):
        out[find(i)] += groups[i]
    return [_majority_first(g) for g in out.values()], joins


def _majority_first(g: list[Track]) -> list[Track]:
    hits = defaultdict(int)
    for t in g:
        hits[t.cls] += t.hits
    major = max(hits, key=hits.get)
    return sorted(g, key=lambda t: (t.cls != major, t.first_f))


def join_passes(groups: list[list[Track]], tubs: list[dict],
                names: dict | None = None) -> tuple[list[list[Track]], int]:
    """One-to-one join of time-disjoint groups of one class in the same tub that
    land on the same wall position (same fruit seen on the down and up pass)."""
    cross = {frozenset(p) for p in CROSS_CLASS_DEDUP}
    def summary(g):
        obs = _group_obs(g)
        u = float(np.median([o[1] for o in obs])); v = float(np.median([o[2] for o in obs]))
        size = float(np.median([o[3] for o in obs]))
        mid = obs[len(obs) // 2][0]
        return u, v, size, tub_of_frame(tubs, mid)
    joins = 0
    for _ in range(6):                      # down piece + side piece + up piece chains
        S = [summary(g) for g in groups]
        pairs = []
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                ci, cj = groups[i][0].cls, groups[j][0].cls
                if S[i][3] != S[j][3] or (ci != cj and frozenset(
                        ((names or {}).get(ci), (names or {}).get(cj))) not in cross):
                    continue
                si, sj = S[i][2], S[j][2]
                if max(si, sj) > PASS_JOIN_SIZE * min(si, sj):
                    continue
                d = np.hypot(S[i][0] - S[j][0], S[i][1] - S[j][1])
                gate = max(PASS_JOIN_MIN_PX, PASS_JOIN_DIST * max(si, sj))
                if d < gate and not _spans_overlap(groups[i], groups[j]):
                    pairs.append((d / gate, i, j))
        pairs.sort()
        used, merged = set(), []
        for _, i, j in pairs:
            if i in used or j in used:
                continue
            used |= {i, j}; merged.append((i, j))
        if not merged:
            break
        new = [_majority_first(groups[i] + groups[j]) for i, j in merged]
        new += [g for k, g in enumerate(groups) if k not in used]
        groups = new; joins += len(merged)
    return groups, joins


def leaf_share(obs, dets, leaf_id) -> float:
    """Share of an object's frames where a leaf box (>= its confidence) covers it."""
    if leaf_id is None:
        return 0.0
    hit = 0
    for o in obs:
        arr = dets[int(o[0])]
        if not len(arr):
            continue
        lf = arr[(arr[:, 5] == leaf_id) & (arr[:, 4] >= o[6])]
        if not len(lf):
            continue
        r = o[3] / 2.0
        bx0, by0, bx1, by1 = o[4] - r, o[5] - r, o[4] + r, o[5] + r
        iw = np.clip(np.minimum(lf[:, 2], bx1) - np.maximum(lf[:, 0], bx0), 0, None)
        ih = np.clip(np.minimum(lf[:, 3], by1) - np.maximum(lf[:, 1], by0), 0, None)
        if (iw * ih / max(4 * r * r, 1)).max() >= LEAF_COVER:
            hit += 1
    return hit / max(1, len(obs))


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Per video
# ═══════════════════════════════════════════════════════════════════════════════

def tub_of_frame(tubs: list[dict], f: int) -> int:
    for k, t in enumerate(tubs):
        if t["start"] <= f < t["end"]:
            return k
    return len(tubs) - 1


def build_objects(groups, data, tubs, names, rejected: dict | None = None) -> list[dict]:
    W, H = data["w"], data["h"]
    objs = []
    rejected = {} if rejected is None else rejected
    leaf_id = next((k for k, v in names.items() if v == LEAF_CLASS), None)
    for g in groups:
        obs = sorted([o for t in g for o in t.obs], key=lambda o: o[0])
        cls = names[g[0].cls]          # majority class (join_cross_class puts it first)
        n_cls = defaultdict(int)
        for t in g:
            n_cls[names[t.cls]] += t.hits
        cls_share = {c: round(n / max(1, sum(n_cls.values())), 2) for c, n in n_cls.items()}
        thr = CLASS_CONF.get(cls, 0.5)
        if len(obs) < MIN_HITS or max(o[6] for o in obs) < thr:
            continue
        reject = ""
        if not _args.legacy_count:
            confs = np.array([o[6] for o in obs])
            if (confs >= thr).sum() < CONF_FRAMES.get(cls, 1):
                reject = "few_confident_frames"
            elif np.median(confs) < MIN_MEDIAN_CONF.get(cls, 0.0):
                reject = "low_median_conf"
            elif LEAF_VETO_SHARE is not None and leaf_share(obs, data["dets"], leaf_id) >= LEAF_VETO_SHARE:
                reject = "leaf"
        if reject:
            rejected[reject] = rejected.get(reject, 0) + 1
            continue
        # tub = segment of the frame where the object is nearest the picture centre
        best = min(obs, key=lambda o: ((o[4] - W / 2) / W) ** 2 + ((o[5] - H / 2) / H) ** 2)
        objs.append({"cls": cls, "tub_index": tub_of_frame(tubs, int(best[0])),
                     "class_share": cls_share,
                     "best_frame": int(best[0]), "best_xy": [round(float(best[4]), 1), round(float(best[5]), 1)],
                     "size": round(float(np.median([o[3] for o in obs])), 1),
                     "first_frame": int(obs[0][0]), "last_frame": int(obs[-1][0]),
                     "hits": len(obs), "pieces": len(g),
                     "max_conf": round(float(max(o[6] for o in obs)), 3),
                     "_obs": [(int(o[0]), float(o[4]), float(o[5]), float(o[3])) for o in obs]})
    objs.sort(key=lambda o: (o["tub_index"], o["first_frame"]))
    for k, o in enumerate(objs):
        o["id"] = k + 1
    return objs


CLASS_COLOR = {"fruit": (60, 60, 255), "flower": (255, 255, 255), "bud": (0, 220, 255)}   # BGR: red, white, yellow
CLASS_TAG = {"fruit": "F", "flower": "Fl", "bud": "B"}


def _counts_text(c: dict) -> str:
    keys = list(COUNT_CLASSES) + [k for k in ("leaf", "symptoms") if k in c]
    return "   ".join(f"{k} {c.get(k, 0)}" for k in keys)


# Leaf / symptom look, same as the old Step 3 client pictures (BGR here)
LEAF_OUTLINE_BGR = (255, 255, 255)
SYMPTOM_COLOUR_BGR = {"necrosis": (255, 90, 170), "discoloration": (255, 210, 0),
                      "leaf curl": (0, 128, 255), "leaf damage": (190, 90, 255)}


def pretty_symptom(label: str) -> str:
    m = {"discoloration-marginal": "Discoloration (marginal)",
         "discoloration-interveinal": "Discoloration (interveinal)",
         "necrosis-tip": "Necrosis (tip)"}
    return m.get(label, label.capitalize())


def symptom_line(counts: dict) -> str:
    sc = counts.get("symptom_classes") or {}
    if "leaf" not in counts:
        return ""
    if not sc:
        return "No leaf symptoms detected"
    return "Symptoms: " + ",  ".join(f"{pretty_symptom(k)} {v}" for k, v in sorted(sc.items()))


def draw_leaves(fr, leaves, dx, dy):
    """Leaf outlines (white, dark halo) and symptom boxes with their names, as in
    the old Step 3 pictures. dx, dy: shift from the leaf's own frame to this one."""
    for lf in leaves:
        if not lf.get("poly"):
            continue
        pts = (np.asarray(lf["poly"], np.float32) + [dx, dy]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(fr, [pts], True, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.polylines(fr, [pts], True, LEAF_OUTLINE_BGR, 4, cv2.LINE_AA)
    for lf in leaves:
        for sy in lf.get("symptoms", []):
            b = sy["bbox_in_image"]
            x0_, y0_, x1_, y1_ = int(b[0] + dx), int(b[1] + dy), int(b[2] + dx), int(b[3] + dy)
            col = SYMPTOM_COLOUR_BGR.get(sy["class"], (255, 0, 255))
            cv2.rectangle(fr, (x0_ - 2, y0_ - 2), (x1_ + 2, y1_ + 2), (0, 0, 0), 9)
            cv2.rectangle(fr, (x0_, y0_), (x1_, y1_), col, 5)
            txt = pretty_symptom(sy["label"])
            (tw_, th_), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
            ty = max(th_ + 12, y0_)
            cv2.rectangle(fr, (x0_, ty - th_ - 12), (x0_ + tw_ + 12, ty), col, -1)
            cv2.putText(fr, txt, (x0_ + 6, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)


def write_tub_image(video_path, data, seg, objs, k, tub_id, grid, counts, leaves=None) -> str:
    """Key frames of one tub (top / middle / bottom of each vertical pass), with
    each counted object's id, so the same fruit shows the same number."""
    t = seg["tubs"][k]
    picks = []
    for p in seg["phases"]:
        s, e = max(p["start"], t["start"]), min(p["end"], t["end"])
        if p["dir"] in "DU" and e - s > 3:
            picks.append([s + 1, (s + e) // 2, e - 2])
    if not picks:
        picks = [[t["start"], (t["start"] + t["end"]) // 2, t["end"] - 1]]
    picks = picks[:3]
    wanted = {f for col in picks for f in col}
    x0, y0, x1, y1 = data["box"]
    cap = cv2.VideoCapture(video_path); frames = {}; f = 0
    while f <= max(wanted):
        if not cap.grab():
            break
        if f in wanted:
            _, fr = cap.retrieve(); frames[f] = fr[y0:y1, x0:x1].copy()
        f += 1
    cap.release()
    # each counted leaf is drawn once, on the key frame nearest its own frame
    # (moved there with the camera shift, so leaves are not counted twice)
    offx = np.cumsum(data["dx"]); offy = np.cumsum(data["dy"])
    on_frame = defaultdict(list)
    for lf in leaves or []:
        vf = lf["view_frame"]
        f = min(wanted, key=lambda q: abs(q - vf))
        on_frame[f].append((lf, offx[f] - offx[vf], offy[f] - offy[vf]))
    sc = 0.3
    tw, th = int(data["w"] * sc), int(data["h"] * sc / 3 * 3)
    cols = []
    for col in picks:
        tiles = []
        for f in col:
            fr = frames.get(f)
            if fr is None:
                fr = np.zeros((data["h"], data["w"], 3), np.uint8)
            fr = fr.copy()
            for lf, ddx, ddy in on_frame.get(f, []):
                draw_leaves(fr, [lf], ddx, ddy)
            for o in objs:
                for (of, x, y, s) in o["_obs"]:
                    if of == f:
                        mine = o["tub_index"] == k
                        col_ = CLASS_COLOR.get(o["cls"], (255, 255, 255)) if mine else (140, 140, 140)
                        r = int(s / 2) + 6
                        cv2.rectangle(fr, (int(x) - r, int(y) - r), (int(x) + r, int(y) + r), col_, 5)
                        cv2.putText(fr, f"{CLASS_TAG.get(o['cls'], '?')}{o['id']}", (int(x) - r, int(y) - r - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, col_, 5)
            fr = cv2.resize(fr, (tw, int(data["h"] * sc)))
            cv2.putText(fr, f"frame {f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            tiles.append(fr)
        cols.append(np.vstack(tiles))
    lab = [p["dir"] for p in seg["phases"] if p["start"] < t["end"] and p["end"] > t["start"] and p["dir"] in "DU"][:3]
    for c, l in zip(cols, lab):
        cv2.putText(c, {"D": "DOWN pass", "U": "UP pass"}[l], (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
    body = np.hstack([np.pad(c, ((0, 0), (4, 4), (0, 0))) for c in cols])
    head = np.full((125 if leaves is not None else 90, body.shape[1], 3), 30, np.uint8)
    title = f"{grid}  tub {tub_id}   {_counts_text(counts)}"
    tw = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)[0][0]
    fs = 1.1 * min(1.0, (body.shape[1] - 30) / max(tw, 1))     # shrink to fit
    cv2.putText(head, title, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    cv2.putText(head, "same number = same object (counted once); grey = counted in the next/previous tub"
                + ("; white outline = counted leaf" if leaves is not None else ""),
                (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    if leaves is not None:
        cv2.putText(head, symptom_line(counts), (15, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (120, 230, 255), 2)
    img = np.vstack([head, body])
    d = os.path.join(image_dir, f"{grid}_tub{tub_id}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"tub{tub_id}_sweep.jpg")
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


def write_debug_video(video_path, out_path, data, seg, objs, tub_ids):
    x0, y0, x1, y1 = data["box"]
    sc = 540.0 / max(data["w"], data["h"]) * 2   # ~1080 px on the long side
    W2, H2 = int(data["w"] * sc) // 2 * 2, int(data["h"] * sc) // 2 * 2
    wr = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), data["fps"], (W2, H2 + 120))
    by_f = defaultdict(list)
    for o in objs:
        for (of, x, y, s) in o["_obs"]:
            by_f[of].append((o, x, y, s))
    arrows = {"D": "DOWN", "U": "UP", "H": "SIDE", "S": "-"}
    cap = cv2.VideoCapture(video_path); f = 0
    seen = defaultdict(set)
    n = len(data["dets"])
    while f < n:
        ok, fr = cap.read()
        if not ok:
            break
        fr = fr[y0:y1, x0:x1]
        k = tub_of_frame(seg["tubs"], f)
        for (o, x, y, s) in by_f.get(f, []):
            r = int(s / 2) + 6
            col = CLASS_COLOR.get(o["cls"], (255, 255, 255))
            if o["tub_index"] != k:
                col = (150, 150, 150)
            else:
                seen[(k, o["cls"])].add(o["id"])
            cv2.rectangle(fr, (int(x) - r, int(y) - r), (int(x) + r, int(y) + r), col, 5)
            cv2.putText(fr, f"{CLASS_TAG.get(o['cls'], '?')}{o['id']}", (int(x) - r, int(y) - r - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.8, col, 5)
        fr = cv2.resize(fr, (W2, H2))
        bar = np.full((120, W2, 3), 25, np.uint8)
        cv2.putText(bar, f"{('tub ' + str(tub_ids[k])) if _args.per_tub else 'total'}   camera: {arrows[seg['labels'][f]]}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(bar, "  ".join(f"{c} {len(seen[(k, c)])}" for c in COUNT_CLASSES) + "  (so far)",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(bar, f"f{f}", (W2 - 110, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
        wr.write(np.vstack([fr, bar]))
        f += 1
    cap.release(); wr.release()


# ═══════════════════════════════════════════════════════════════════════════════
# 5b. Leaves and symptoms
# ═══════════════════════════════════════════════════════════════════════════════

def count_leaves(data: dict, offx, offy, tubs: list[dict], names: dict) -> list[dict]:
    """Every leaf once: the plant model's leaf boxes are tracked through the
    sweep like the fruit (twin tracks and down/up pass pieces joined)."""
    leaf_id = next((k for k, v in names.items() if v == LEAF_CLASS), None)
    if leaf_id is None:
        return []
    d = dict(data)
    d["dets"] = [a[(a[:, 5] == leaf_id) & (a[:, 4] >= LEAF_TRACK_MIN_CONF)] if len(a) else a
                 for a in data["dets"]]
    raw = track_objects(d, offx, offy, classes=(LEAF_CLASS,))
    groups = [[t] for t in raw if t.hits >= MIN_PIECE_HITS]
    groups, _ = join_twins(groups, names)
    groups, _ = join_passes(groups, tubs, names)
    W, H = data["w"], data["h"]
    out = []
    for g in groups:
        obs = sorted([o for t in g for o in t.obs], key=lambda o: o[0])
        confs = np.array([o[6] for o in obs])
        if len(obs) < LEAF_MIN_HITS or (confs >= LEAF_COUNT_CONF).sum() < LEAF_CONF_FRAMES:
            continue
        # tub: where it was nearest the centre; picture for symptoms: biggest view
        # among the frames where it is reasonably central
        near = min(obs, key=lambda o: ((o[4] - W / 2) / W) ** 2 + ((o[5] - H / 2) / H) ** 2)
        central = [o for o in obs if abs(o[4] - W / 2) < 0.35 * W and abs(o[5] - H / 2) < 0.35 * H] or [near]
        view = max(central, key=lambda o: o[3] * o[6])
        out.append({"cls": "leaf", "tub_index": tub_of_frame(tubs, int(near[0])),
                    "view_frame": int(view[0]), "view_xy": [float(view[4]), float(view[5])],
                    "size": round(float(np.median([o[3] for o in obs])), 1),
                    "hits": len(obs), "max_conf": round(float(confs.max()), 3)})
    return out


def _poly(pts):
    from shapely.geometry import MultiPolygon, Polygon
    try:
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda g: g.area)
        return None if poly.is_empty else poly
    except Exception:
        return None


def _symptom_label(key: str, leaf_poly, centre) -> str:
    from shapely.geometry import Point
    if key == "discoloration":
        try:
            band = leaf_poly.difference(leaf_poly.buffer(-MARGIN_BUFFER_PX))
            return "discoloration-marginal" if band.intersects(centre) else "discoloration-interveinal"
        except Exception:
            return "discoloration"
    if key == "necrosis":
        try:
            coords = np.asarray(leaf_poly.exterior.coords, float)
            c = np.array([leaf_poly.centroid.x, leaf_poly.centroid.y])
            dist = np.linalg.norm(coords - c, axis=1); k = int(np.argmax(dist))
            zone = Point(*coords[k]).buffer(max(TIP_ZONE_FRACTION * dist[k], 1.0)).intersection(leaf_poly)
            return "necrosis-tip" if (not zone.is_empty and zone.intersects(centre)) else "necrosis"
        except Exception:
            return "necrosis"
    return key


def _box_iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def leaf_symptoms(video_path: str, data: dict, leaves: list[dict], plant_model) -> None:
    """Outline each counted leaf in its view frame (plant model mask) and run the
    symptom model on it, with Step 3's thresholds. Adds "area_px", "box",
    "symptoms" to every leaf (in place)."""
    from matplotlib.path import Path as MplPath
    from shapely.geometry import Point, Polygon
    if not leaves:
        return
    sym_model = None
    if os.path.exists(SYMPTOM_MODEL_PATH):
        from ultralytics import YOLO
        sym_model = YOLO(SYMPTOM_MODEL_PATH, task="segment")
    else:
        print(f"    WARNING: symptom model not found ({SYMPTOM_MODEL_PATH}); leaves counted, no symptoms")
    by_frame = defaultdict(list)
    for lf in leaves:
        by_frame[lf["view_frame"]].append(lf)
    x0, y0, x1, y1 = data["box"]
    cap = cv2.VideoCapture(video_path); f = 0; last = max(by_frame)
    pnames = plant_model.names
    while f <= last:
        if not cap.grab():
            break
        if f not in by_frame:
            f += 1; continue
        _, fr = cap.retrieve(); fr = fr[y0:y1, x0:x1]
        r = _gpu_predict(plant_model, fr, conf=PLANT_CONF, iou=PLANT_IOU, imgsz=DET_IMGSZ,
                         device=DEVICE, verbose=False, retina_masks=True)[0]
        masks = []
        if r.boxes is not None and r.masks is not None:
            for i in range(len(r.boxes)):
                if pnames[int(r.boxes.cls[i])] != LEAF_CLASS:
                    continue
                pts = np.asarray(r.masks.xy[i], float)
                if pts.ndim == 2 and len(pts) >= 3:
                    masks.append((tuple(float(v) for v in r.boxes.xyxy[i].tolist()), pts))
        for lf in by_frame[f]:
            lf["box"] = None; lf["area_px"] = 0.0; lf["symptoms"] = []
            x, y = lf["view_xy"]; hs = lf["size"] / 2
            guess = (x - hs, y - hs, x + hs, y + hs)
            best = None
            for bx, pts in masks:
                if not (bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3]):
                    continue
                iou = _box_iou(bx, guess)
                if iou >= LEAF_MASK_MATCH_IOU and (best is None or iou > best[0]):
                    best = (iou, bx, pts)
            if best is None:
                continue
            _, bx, pts = best
            poly = _poly(pts)
            if poly is None:
                continue
            lf["box"] = [int(v) for v in bx]; lf["area_px"] = round(float(poly.area), 1)
            # outline (simplified, picture coords of the view frame) for the pictures
            lf["poly"] = cv2.approxPolyDP(np.asarray(pts, np.float32).reshape(-1, 1, 2), 1.5,
                                          True).reshape(-1, 2).round().astype(int).tolist()
            if sym_model is None:
                continue
            bx0, by0 = max(0, int(bx[0])), max(0, int(bx[1]))
            bx1, by1 = min(fr.shape[1], int(bx[2])), min(fr.shape[0], int(bx[3]))
            if bx1 - bx0 < 16 or by1 - by0 < 16:
                continue
            crop = fr[by0:by1, bx0:bx1]
            mpath = MplPath(pts - [bx0, by0])
            sr = _gpu_predict(sym_model, crop, conf=SYMPTOM_PREDICT_CONF, iou=SYMPTOM_IOU,
                              device=DEVICE, verbose=False)[0]
            raw = []
            snames = sym_model.names
            if sr.boxes is not None:
                for j in range(len(sr.boxes)):
                    key = snames[int(sr.boxes.cls[j])].lower().strip().replace("_", " ")
                    if key not in SYMPTOM_CONF:
                        continue
                    sc = float(sr.boxes.conf[j])
                    if sc <= SYMPTOM_CONF[key]:
                        continue
                    b = [int(v) for v in sr.boxes.xyxy[j].tolist()]
                    if key == "discoloration" and (b[2] - b[0]) * (b[3] - b[1]) < MIN_SYMPTOM_BOX_AREA:
                        continue
                    if not mpath.contains_point(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)):
                        continue
                    raw.append((sc, key, (b[0] + bx0, b[1] + by0, b[2] + bx0, b[3] + by0)))
            raw.sort(key=lambda t: -t[0]); kept = []
            for t in raw:
                if all(t[1] != k[1] or _box_iou(t[2], k[2]) < SYM_NMS_IOU for k in kept):
                    kept.append(t)
            seen = set()
            for sc, key, b in kept:
                if key in seen:            # one per symptom type per leaf (highest conf), as Step 3
                    continue
                vpoly = poly if key == "necrosis" else (poly.buffer(-SYMPTOM_POLYGON_BUFFER.get(key, 7)) or poly)
                if vpoly.is_empty:
                    vpoly = poly
                centre = Point((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                spoly = Polygon([(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])])
                overlap = vpoly.intersection(spoly).area / max(spoly.area, 1)
                if not (vpoly.contains(centre) or overlap >= MIN_LEAF_OVERLAP_RATIO):
                    continue
                ratio = spoly.area / poly.area if poly.area > 0 else 0
                if key != "leaf curl" and not (SYMPTOM_MIN_AREA_RATIO.get(key, 0.015) <= ratio
                                               <= SYMPTOM_AREA_RATIO_MAX):
                    continue
                seen.add(key)
                lf["symptoms"].append({"class": key, "label": _symptom_label(key, poly, centre),
                                       "confidence": round(sc, 4), "bbox_in_image": list(b),
                                       "area_ratio": round(ratio, 4)})
        f += 1
    cap.release()


def leaf_records(leaves: list[dict], img_name: str) -> list[dict]:
    """Leaves of one tub / section in the Step 2 (old Step 3) leaf format."""
    out = []
    for i, lf in enumerate(leaves):
        pid = f"0_{i}"
        syms, prod, cls_counts = [], [], {}
        for sy in lf.get("symptoms", []):
            rec = {"class": sy["class"], "prod_super_class": sy["label"], "confidence": sy["confidence"],
                   "bbox_in_image": sy["bbox_in_image"], "area_ratio": sy["area_ratio"],
                   "frame": lf["view_frame"]}
            if sy["class"] == "discoloration" and "-" in sy["label"]:
                rec["location"] = sy["label"].split("-", 1)[1]
            elif sy["class"] == "necrosis":
                rec["location"] = "tip" if sy["label"] == "necrosis-tip" else "inside"
            syms.append(rec)
            cls_counts[sy["class"]] = cls_counts.get(sy["class"], 0) + 1
            prod.append({"leaf_id": pid, "leaf_image_name": f"{img_name}_{pid}.png",
                         "sub_class": "NA", "super_class": sy["label"]})
        out.append({"leaf_id": i, "prod_leaf_id": pid, "bbox": lf.get("box"), "frame": lf["view_frame"],
                    "confidence": lf["max_conf"], "class_name": LEAF_CLASS,
                    "leaf_area_px": lf.get("area_px", 0.0), "leaf_area_mm2": None,
                    "symptom_count": len(syms), "symptom_classes": cls_counts,
                    "symptoms": syms, "prod_symptoms": prod})
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# 5c. Tub numbers from the tags (OCR, --per-tub)
# ═══════════════════════════════════════════════════════════════════════════════

def read_tags(video_path: str, data: dict, cache_path: str) -> list[dict]:
    """EasyOCR on every OCR_EVERY-th frame: digit readings with position."""
    if os.path.exists(cache_path) and not _args.force:
        with open(cache_path) as fh:
            return json.load(fh)
    from gpu_device import easyocr_reader, ocr_readtext
    reader = easyocr_reader(["en"], "Sweep")
    x0, y0, x1, y1 = data["box"]
    hits = []
    cap = cv2.VideoCapture(video_path); f = 0; n = len(data["dets"]); t0 = time.time()
    while f < n:
        if not cap.grab():
            break
        if f % OCR_EVERY == 0:
            _, fr = cap.retrieve()
            sm = cv2.resize(fr[y0:y1, x0:x1], None, fx=OCR_SCALE, fy=OCR_SCALE, interpolation=cv2.INTER_AREA)
            for bb, txt, conf in ocr_readtext(reader, sm, allowlist="0123456789", mag_ratio=1.5):
                if conf < OCR_MIN_CONF or not txt.isdigit() or not (0 < int(txt) <= OCR_MAX_TAG):
                    continue
                ys = [p[1] for p in bb]; xs = [p[0] for p in bb]
                if (max(ys) - min(ys)) / OCR_SCALE < OCR_MIN_H_FRAC * data["h"]:
                    continue
                hits.append({"frame": f, "tag": int(txt), "conf": round(float(conf), 3),
                             "x": round(float(np.mean(xs)) / OCR_SCALE, 1),
                             "y": round(float(np.mean(ys)) / OCR_SCALE, 1)})
            if f % (OCR_EVERY * 20) == 0:
                print(f"    OCR frame {f}/{n}  ({len(hits)} readings, {time.time() - t0:.0f}s)", flush=True)
        f += 1
    cap.release()
    with open(cache_path, "w") as fh:
        json.dump(hits, fh)
    return hits


def number_tubs_by_tags(tubs: list[dict], hits: list[dict], data: dict, first_tub: int) -> tuple[list[int], dict]:
    """Tub number of each camera-movement segment from the tag readings.

    A reading counts for the segment of its frame, weighted by its OCR
    confidence and by how central it is (a tub's own tag is near the middle of
    the picture; the neighbours' tags are at the edges). One shift for the
    whole video (tub = shift + step * segment index) is voted from all
    readings, so a single good reading numbers every tub. A segment with strong
    readings of its own (OCR_ANCHOR_SCORE) that disagree re-anchors the
    numbering from there on (a tub missed or added by the movement split)."""
    W = data["w"]; step = _args.tub_step; n = len(tubs)
    votes = [defaultdict(float) for _ in range(n)]
    for h in hits:
        k = tub_of_frame(tubs, h["frame"])
        w = h["conf"] * max(0.0, 1.0 - abs(h["x"] - W / 2) / (W / 2))
        votes[k][h["tag"]] += w
    shift = defaultdict(float)
    for k, v in enumerate(votes):
        for tag, w in v.items():
            shift[tag - step * k] += w
    if not shift:
        print("    WARNING: no tub tags read; tubs numbered from --start-tub instead")
        return [first_tub + step * k for k in range(n)], {"source": "start_tub", "readings": 0}
    base = max(shift, key=shift.get)
    ids = [base + step * k for k in range(n)]
    anchors = []
    for k, v in enumerate(votes):
        if v:
            tag, w = max(v.items(), key=lambda kv: kv[1])
            if w >= OCR_ANCHOR_SCORE and tag != ids[k]:
                anchors.append((k, tag))
    for k, tag in anchors:          # re-anchor from this segment on, if still increasing
        prev = ids[k - 1] if k > 0 else None
        if prev is None or (tag - prev) * step > 0:
            for j in range(k, n):
                ids[j] = tag + step * (j - k)
    info = {"source": "ocr", "readings": len(hits), "shift_votes": round(shift[base], 2),
            "re_anchored": [k for k, _ in anchors],
            "segment_votes": [{str(t): round(w, 2) for t, w in sorted(v.items(), key=lambda kv: -kv[1])[:3]}
                              for v in votes]}
    return ids, info


def write_section_image(tub_images: list[str], grid: str, sec: int, counts: dict) -> str:
    """One picture per section: the section's tub pictures side by side."""
    imgs = [cv2.imread(p) for p in tub_images if p and os.path.exists(p)]
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        return ""
    h = min(i.shape[0] for i in imgs)
    imgs = [cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in imgs]
    body = np.hstack([np.pad(i, ((0, 0), (6, 6), (0, 0))) for i in imgs])
    sline = symptom_line(counts)
    head = np.full((110 if sline else 70, body.shape[1], 3), 30, np.uint8)
    cv2.putText(head, f"{grid}  section {sec}   {_counts_text(counts)}", (15, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2)
    if sline:
        cv2.putText(head, sline, (15, 92), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 230, 255), 2)
    img = np.vstack([head, body])
    if img.shape[1] > 6000:
        img = cv2.resize(img, (6000, int(img.shape[0] * 6000 / img.shape[1])))
    d = os.path.join(image_dir, f"{grid}_section{sec}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"section{sec}_sweep.jpg")
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path


def section_of(tub: int) -> int:
    return (int(tub) - 1) // SECTION_SIZE + 1


def process_video(video_path: str, grid: str, model, names, first_tub: int) -> dict:
    stem = os.path.splitext(os.path.basename(video_path))[0].replace(" ", "_")
    os.makedirs(cache_dir, exist_ok=True)
    sizes = "-".join(str(z) for z in (DET_IMGSZ,) + tuple(DET_EXTRA_SIZES))
    if DET_EXTRA_SIZES and EXTRA_SIZE_MIN_FRAC > 0 and not _args.legacy_count:
        sizes += f"-big{int(round(EXTRA_SIZE_MIN_FRAC * 100))}"   # different boxes -> own cache
    # detection settings + model in the cache name: changing any of them in the
    # settings file re-detects automatically (no --force needed)
    import hashlib
    det_key = json.dumps([DET_IMGSZ, list(DET_EXTRA_SIZES), EXTRA_SIZE_MIN_FRAC, MERGE_IOU, DET_PREDICT_CONF,
                          DET_IOU, FRAME_STRIDE, MIN_BOX_PX, os.path.basename(_args.model),
                          bool(_args.legacy_count)])
    sizes += "_" + hashlib.md5(det_key.encode()).hexdigest()[:8]
    cache = os.path.join(cache_dir, f"{grid}_{stem}_sweep_{sizes}.npz")
    if os.path.exists(cache) and not _args.force:
        data = np.load(cache, allow_pickle=True)["data"].item()
        print(f"    using cached detections + motion {cache}")
    else:
        t0 = time.time()
        data = detect_video(video_path, model, names)
        np.savez_compressed(cache, data=np.array(data, dtype=object))
        print(f"    detection + motion: {time.time() - t0:.0f}s")
    fps = data["fps"]
    offx = np.cumsum(data["dx"]); offy = np.cumsum(data["dy"])

    seg = segment_sweep(data)
    print(f"    camera passes: " + " ".join(f"{p['dir']}[{p['start']/fps:.1f}-{p['end']/fps:.1f}s]"
                                         for p in seg["phases"]))
    if _args.totals_only:
        # Totals only: the whole video is one segment, no tub boundaries. The
        # segmentation above is kept for the camera labels in the debug video.
        n = len(data["dets"])
        seg["tubs"] = [{"start": 0, "end": n, "passes": "".join(p["dir"] for p in seg["phases"]),
                        "complete": True, "seconds": round(n / fps, 2)}]
    numbering = {"source": "start_tub"}
    if _args.per_tub and not _args.totals_only:
        tags = read_tags(video_path, data, os.path.join(cache_dir, f"{grid}_{stem}_tags.json"))
        tub_ids, numbering = number_tubs_by_tags(seg["tubs"], tags, data, first_tub)
        print(f"    tub numbers from tags: {numbering.get('readings', 0)} readings -> tubs {tub_ids}")
    else:
        tub_ids = [first_tub + _args.tub_step * k for k in range(len(seg["tubs"]))]
    for t, tid in zip(seg["tubs"], tub_ids):
        t["tub"] = tid
        if _args.totals_only:
            print(f"    totals only: whole video counted as one ({t['seconds']}s), no tub split")
            continue
        t["section"] = section_of(tid)
        print(f"    tub {tid:>3} (section {t['section']}): {t['start']/fps:5.1f}-{t['end']/fps:5.1f}s  "
              f"passes={t['passes']}{'' if t['complete'] else '  (INCOMPLETE: no down+up pair)'}")

    data = alias_classes(data, names)
    if not _args.legacy_count:
        data = suppress_nested(data)
        data = merge_parts(data, names)
    raw = track_objects(data, offx, offy)
    pieces = [t for t in raw if t.hits >= MIN_PIECE_HITS]
    groups, st = reidentify(pieces, video_path, data)
    rejected: dict = {}
    if not _args.legacy_count:
        groups, st["twin_joins"] = join_twins(groups, names)
        groups, st["cross_class_joins"] = join_cross_class(groups, names)
        groups, st["pass_joins"] = join_passes(groups, seg["tubs"], names)
    objs = build_objects(groups, data, seg["tubs"], names, rejected)
    st["rejected"] = rejected
    if not _args.legacy_count:
        print(f"    over-count fixes: {st['twin_joins']} twin tracks joined, {st['cross_class_joins']} bud/flower "
              f"double labels joined, {st['pass_joins']} down/up "
              f"pass pairs joined, rejected {rejected}")
    joined = sum(1 for o in objs if o["pieces"] > 1)
    print(f"    tracks: {len(raw)} raw, {len(pieces)} pieces >= {MIN_PIECE_HITS} frames, "
          f"{st['candidates']} re-id candidates, {st['verified']} joins verified "
          f"({st['no_template']} pairs had no usable template) -> "
          f"{len(objs)} counted objects ({joined} seen in more than one piece)")

    # leaves + symptoms
    leaves = []
    if not _args.no_leaves:
        t0 = time.time()
        leaves = count_leaves(data, offx, offy, seg["tubs"], names)
        leaf_symptoms(video_path, data, leaves, model)
        n_sym = sum(len(l.get("symptoms", [])) for l in leaves)
        print(f"    leaves: {len(leaves)} counted, {n_sym} symptoms ({time.time() - t0:.0f}s)")

    # per tub
    def empty():
        return {**{c: 0 for c in COUNT_CLASSES}, "leaf": 0, "symptoms": 0, "symptom_classes": {}}
    counts = {tid: empty() for tid in tub_ids}
    for o in objs:
        o["tub"] = tub_ids[o["tub_index"]]
        counts[o["tub"]][o["cls"]] += 1
    tub_leaves = defaultdict(list)
    for lf in leaves:
        lf["tub"] = tub_ids[lf["tub_index"]]
        tub_leaves[lf["tub"]].append(lf)
        c = counts[lf["tub"]]; c["leaf"] += 1
        for sy in lf.get("symptoms", []):
            c["symptoms"] += 1
            c["symptom_classes"][sy["label"]] = c["symptom_classes"].get(sy["label"], 0) + 1

    # per key: tub (--per-tub / --totals-only) or section (default)
    by_section = not (_args.per_tub or _args.totals_only)
    keys = sorted({section_of(t) for t in tub_ids}) if by_section else list(tub_ids)
    key_of = (lambda t: section_of(t)) if by_section else (lambda t: t)
    key_counts = {k: empty() for k in keys}
    for tid, c in counts.items():
        kc = key_counts[key_of(tid)]
        for k2, v in c.items():
            if k2 == "symptom_classes":
                for lab, nn in v.items():
                    kc[k2][lab] = kc[k2].get(lab, 0) + nn
            else:
                kc[k2] += v
    views = {}
    if not _args.totals_only:
        tub_imgs = {}
        for k, tid in enumerate(tub_ids):
            try:
                tub_imgs[tid] = write_tub_image(video_path, data, seg, objs, k, tid, grid, counts[tid],
                                                None if _args.no_leaves else tub_leaves[tid])
            except Exception as e:
                print(f"    WARNING: tub {tid} picture failed: {e}"); tub_imgs[tid] = ""
        for key in keys:
            tids = [t for t in tub_ids if key_of(t) == key]
            if by_section:
                img = write_section_image([tub_imgs[t] for t in tids], grid, key, key_counts[key])
                for t in tids:        # the section picture replaces the tub pictures
                    if tub_imgs.get(t) and os.path.exists(tub_imgs[t]):
                        os.remove(tub_imgs[t])
                        try:
                            os.rmdir(os.path.dirname(tub_imgs[t]))
                        except OSError:
                            pass
            else:
                img = tub_imgs[tids[0]]
            ks = [k for k, t in enumerate(tub_ids) if t in tids]
            kc = key_counts[key]
            views[key] = {"file_name": os.path.basename(img), "image_path": img, "side": "sweep",
                          "video_stem": stem, **{c: kc[c] for c in COUNT_CLASSES},
                          "leaf": kc["leaf"], "symptoms": kc["symptoms"],
                          "symptom_classes": kc["symptom_classes"], "tubs": tids,
                          "frame_range": [seg["tubs"][ks[0]]["start"], seg["tubs"][ks[-1]]["end"]],
                          "leaves": leaf_records([lf for t in tids for lf in tub_leaves[t]],
                                                 os.path.splitext(os.path.basename(img))[0])}
    if _args.debug_video:
        os.makedirs(debug_dir, exist_ok=True)
        out = os.path.join(debug_dir, f"{grid}_{stem}_sweep.mp4")
        write_debug_video(video_path, out, data, seg, objs, tub_ids)
        print(f"    debug video -> {out}")

    os.makedirs(objects_dir, exist_ok=True)
    with open(os.path.join(objects_dir, f"{grid}_{stem}_objects.json"), "w") as f:
        json.dump([{k: v for k, v in o.items() if k != "_obs"} for o in objs], f, indent=1)
    with open(os.path.join(objects_dir, f"{grid}_{stem}_leaves.json"), "w") as f:
        json.dump(leaves, f, indent=1)
    return {
        "video_stem": stem, "video_path": video_path, "grid": grid, "status": "ok",
        "mode": "totals_only" if _args.totals_only else ("per_tub" if _args.per_tub else "per_section"),
        "section_size": SECTION_SIZE, "tub_numbering": numbering,
        "totals": {k: sum(c[k] for c in counts.values()) for k in list(COUNT_CLASSES) + ["leaf", "symptoms"]},
        "key_counts": {str(k): v for k, v in key_counts.items()},
        "fps": fps, "frames": len(data["dets"]), "picture_box": list(map(int, data["box"])),
        "row_direction": seg["row_direction"],
        "phases": [{"dir": p["dir"], "start": p["start"], "end": p["end"],
                    "travel_x_px": round(p["travel_x"]), "travel_y_px": round(p["travel_y"])} for p in seg["phases"]],
        "tubs": [{k: v for k, v in t.items()} for t in seg["tubs"]],
        "tub_counts": {str(t): c for t, c in counts.items()},
        "reid": st, "views": {str(k): v for k, v in views.items()},
    }


def find_videos() -> dict[str, list[str]]:
    if _args.video:
        return {_args.grid: list(_args.video)}
    cycle_dir = os.path.join(GRID_DIR, GREENHOUSE, CYCLE)
    print(f"Looking for videos in {os.path.abspath(cycle_dir)}")
    if not os.path.isdir(cycle_dir):
        print(f"ERROR: folder not found: {os.path.abspath(cycle_dir)}\n"
              f"  Pass --grid-dir <folder that holds {GREENHOUSE}\\{CYCLE}>, or --video <file>.")
        return {}
    out = {}
    for g in sorted(os.listdir(cycle_dir)):
        d = os.path.join(cycle_dir, g)
        if not os.path.isdir(d):
            continue
        # like Step 1: any sub-folder depth (e.g. row1/scouting_videos/*.mp4)
        vids = []
        for root, _, files in os.walk(d):
            vids += [os.path.join(root, f) for f in files if f.lower().endswith((".mp4", ".mov"))]
        if vids:
            out[g] = sorted(vids)
            print(f"  grid {g}: {len(vids)} video(s)")
    return out


def main():
    videos = find_videos()
    if not videos:
        print("ERROR: no videos found (.mp4 / .mov)"); raise SystemExit(1)
    _report_device("Sweep")
    print(f"Settings: {CONFIG_PATH}")
    from ultralytics import YOLO
    model = YOLO(_args.model, task="segment")
    names = {int(k): v for k, v in model.names.items()}
    print(f"Plant model classes: {names}")

    mode = "totals_only" if _args.totals_only else ("per_tub" if _args.per_tub else "per_section")
    unit = {"per_tub": "tub", "per_section": "section"}.get(mode)
    print(f"Mode: {mode}" + ("" if mode != "per_section" else f" ({SECTION_SIZE} tubs per section, "
                                                              f"tubs from camera movement)"))
    extra = ["leaf", "symptoms"]
    result, per_key, analysis, totals = {}, {}, {}, {}
    num_tubs = 0
    for grid, vids in videos.items():
        result[grid] = []; per_key[grid] = {}; analysis[grid] = {}
        totals[grid] = {**{c: 0 for c in COUNT_CLASSES}, **{c: 0 for c in extra},
                        "symptom_classes": {}, "videos": 0}
        next_tub = _args.start_tub
        for vp in vids:
            print(f"\n[Sweep] grid={grid} video={os.path.basename(vp)}  first tub={next_tub}")
            try:
                r = process_video(vp, grid, model, names, next_tub)
            except Exception as e:
                import traceback; traceback.print_exc()
                result[grid].append({"video_path": vp, "status": f"error: {e}"}); continue
            result[grid].append(r)
            T = totals[grid]
            for k in list(COUNT_CLASSES) + extra:
                T[k] += r["totals"][k]
            for c in r["tub_counts"].values():
                for lab, nn in c.get("symptom_classes", {}).items():
                    T["symptom_classes"][lab] = T["symptom_classes"].get(lab, 0) + nn
            T["videos"] += 1
            tub_ids = [t["tub"] for t in r["tubs"]]
            next_tub = max(tub_ids) + _args.tub_step if tub_ids else next_tub
            if unit is None:
                continue
            num_tubs = max([num_tubs] + tub_ids)
            for key, c in r["key_counts"].items():
                prev = per_key[grid].get(key)
                if prev is None:
                    per_key[grid][key] = json.loads(json.dumps(c))
                else:
                    for k2, v in c.items():
                        if k2 == "symptom_classes":
                            for lab, nn in v.items():
                                prev[k2][lab] = prev[k2].get(lab, 0) + nn
                        else:
                            prev[k2] += v
                analysis[grid].setdefault(key, []).append(r["views"][key])
        t_ = totals[grid]
        print(f"\n  TOTAL {grid}: " + "  ".join(f"{k}={t_[k]}" for k in list(COUNT_CLASSES) + extra)
              + f"  from {t_['videos']} video(s)")
        if unit is None:
            continue
        per_key[grid] = dict(sorted(per_key[grid].items(), key=lambda kv: int(kv[0])))
        print(f"\n  Per-{unit} counts for {grid}:")
        for key, c in per_key[grid].items():
            label = (ts.section_name(int(key), SECTION_SIZE, max(num_tubs, 1)) if unit == "section"
                     else f"tub {key:>3}")
            print(f"    {label}: " + "  ".join(f"{k}={c[k]:>3}" for k in list(COUNT_CLASSES) + extra))

    for grid in result:        # recorded for the sections Step 2
        for r in result[grid]:
            if isinstance(r, dict):
                r["num_tubs"] = num_tubs; r["section_size"] = SECTION_SIZE
    os.makedirs(metadata_dir, exist_ok=True)
    outputs = [(OUT_PATH, result), (TOTALS_PATH, totals)]
    if unit is not None:       # Step 2 / dashboard files (keys = tub numbers, or section numbers)
        outputs += [(PER_TUB_PATH, per_key), (ANALYSIS_PATH, analysis)]
    for path, obj in outputs:
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)
        print(f"Saved {path}")

if __name__ == "__main__":
    main()
