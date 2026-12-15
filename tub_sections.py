# -*- coding: utf-8 -*-
"""
tub_sections.py
===============
Shared helpers for the SECTIONS version of the pipeline
(step1b-fruit-flower-tracking-sections.py and step3-client-tub-images-sections.py).
No models, only numpy, so it can be tested on its own.

1. renumber_tags()  - gives every tag Step 1 found its real tub number.

   The standard Step 1/1b numbers the found tags by dividing the gap between
   two found tags by ONE tub spacing for the whole video.  The real spacing in
   pixels changes (about 450-780 px) as the camera gets closer or further, so
   on long leaf-covered stretches the count is one tub off and every tub after
   it inherits the shift (row 1, cycle 39: up to 3 tubs off).

   Here all tags are numbered together (dynamic programming, like a Viterbi
   path), with these rules:
     * numbers only go up along the row, 1..NUM_TUBS;
     * the first tub sits under the image centre when the video starts and the
       last tub when it ends (each video films the whole row);
     * a gap may stretch or shrink with the camera distance (soft penalty);
     * OCR readings pull a tag to the number that was read (a full read like
       "24" a lot, a single digit that fits like "5" for 53 a little).

2. tub_layout_fixed()  - row coordinate of every tub 1..NUM_TUBS.
3. section_of() / section_layout() / sum_by_section() - 6-tub sections.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

# ─── Numbering parameters (tuned on farm1 row1 cycle39, both sides) ────────────
EMIS_EXACT   = 1.5    # score per OCR reading equal to the candidate tub number
EMIS_PARTIAL = 0.3    # score per single-digit reading that is the first/last digit
GAP_PENALTY  = 8.0    # weight of (log(gap / expected gap))^2 between found tags
END_SIGMA    = 1.0    # how far (tubs) the first/last found tag may sit from the
                      # position the row ends predict, before it costs score


def _clusters(tag_obs: list[dict], offx: np.ndarray):
    """Step 1 already groups readings of one physical tag under one 'serial'.
    Returns [(row_u, Counter(raw OCR reading -> count))]."""
    per = defaultdict(list)
    for o in tag_obs:
        per[int(o["serial"])].append(o)
    out = []
    for os_ in per.values():
        us = [float(o["x"]) - offx[min(max(int(o["frame"]) - 1, 0), len(offx) - 1)] for o in os_]
        votes = Counter(int(o.get("raw_serial", o["serial"])) for o in os_)
        out.append((float(np.median(us)), votes))
    return out


def renumber_tags(tag_obs: list[dict], offx, frame_w: int, num_tubs: int,
                  full_row: bool = True, log=print) -> tuple[dict[int, float], dict]:
    """Return ({tub number: row coordinate of its tag}, info)."""
    offx = np.asarray(offx, float)
    cl = _clusters(tag_obs, offx)
    centre_u = frame_w / 2.0 - offx
    direction = 1 if offx[-1] < offx[0] else -1     # +1: u grows with tub number
    s0 = abs(centre_u[-1] - centre_u[0]) / max(num_tubs - 1, 1)   # mean px per tub
    info = {"spacing_px": round(s0, 1), "direction": direction, "n_tags": len(cl)}
    if not cl:
        return {}, info
    cl.sort(key=lambda c: direction * c[0])
    ns = np.arange(1, num_tubs + 1)
    d_start = [direction * (c[0] - centre_u[0]) for c in cl]
    d_end = [direction * (centre_u[-1] - c[0]) for c in cl]

    def emis(votes):
        sc = np.zeros(num_tubs)
        for r, c in votes.items():
            for k, n in enumerate(ns):
                if r == n:
                    sc[k] += EMIS_EXACT * c
                elif 0 <= r < 10 and (str(n).startswith(str(r)) or str(n).endswith(str(r))):
                    sc[k] += EMIS_PARTIAL * c
        return sc

    E = [emis(v) for _, v in cl]
    score = E[0].copy()
    if full_row:
        score += -((ns - (1 + d_start[0] / s0)) ** 2) / (2 * END_SIGMA ** 2)
    backs = []
    dn = ns[None, :] - ns[:, None]                      # [a, b] = n_b - n_a
    for i in range(1, len(cl)):
        gap = max(direction * (cl[i][0] - cl[i - 1][0]), 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            pen = np.where(dn > 0, -GAP_PENALTY * np.log(gap / (np.maximum(dn, 1) * s0)) ** 2, -1e9)
        tot = score[:, None] + pen                      # from a to b
        bk = np.argmax(tot, axis=0)
        score = tot[bk, np.arange(num_tubs)] + E[i]
        backs.append(bk)
    if full_row:
        score += -((ns - (num_tubs - d_end[-1] / s0)) ** 2) / (2 * END_SIGMA ** 2)
    j = int(np.argmax(score)); path = [j]
    for bk in reversed(backs):
        j = int(bk[j]); path.append(j)
    path.reverse()
    known = {int(ns[p]): cl[i][0] for i, p in enumerate(path)}
    for i, p in enumerate(path):
        read = ", ".join(f"{r}x{c}" for r, c in cl[i][1].most_common(3))
        log(f"    [numbering] tag at row-x {cl[i][0]:8.0f} -> tub {int(ns[p]):3d}   (OCR read {read})")
    return known, info


def tub_layout_fixed(tag_obs: list[dict], offx, frame_w: int, num_tubs: int,
                     full_row: bool = True, log=print) -> dict[int, float]:
    """{tub 1..num_tubs: row coordinate of the tub centre}.  Tubs whose tag was
    never read are placed piecewise-linearly between the nearest numbered tags
    (beyond the ends: spacing of the nearest pair)."""
    offx = np.asarray(offx, float)
    known, info = renumber_tags(tag_obs, offx, frame_w, num_tubs, full_row, log)
    centre_u = frame_w / 2.0 - offx
    if len(known) < 2:
        # nothing to anchor on: spread the tubs evenly over the camera path
        log("    [layout] fewer than 2 tags found - tubs spread evenly over the video")
        return {s: float(centre_u[0] + (centre_u[-1] - centre_u[0]) * (s - 1) / max(num_tubs - 1, 1))
                for s in range(1, num_tubs + 1)}
    ks = np.array(sorted(known)); kp = np.array([known[k] for k in ks])
    layout = {}
    for s in range(1, num_tubs + 1):
        if s in known:
            p = known[s]
        elif ks[0] < s < ks[-1]:
            p = float(np.interp(s, ks, kp))
        elif s < ks[0]:
            p = kp[0] + (s - ks[0]) * (kp[1] - kp[0]) / (ks[1] - ks[0])
        else:
            p = kp[-1] + (s - ks[-1]) * (kp[-1] - kp[-2]) / (ks[-1] - ks[-2])
        layout[s] = float(p)
    log(f"    [layout] tubs 1-{num_tubs}, {len(known)} placed from tags, "
        f"{num_tubs - len(known)} from spacing (mean {info['spacing_px']:.0f} px/tub)")
    return layout


# ─── Sections ──────────────────────────────────────────────────────────────────

def section_of(tub: int, size: int) -> int:
    """Tub 1-6 -> section 1, 7-12 -> 2, ..."""
    return (int(tub) - 1) // size + 1


def section_tubs(section: int, size: int, num_tubs: int) -> tuple[int, int]:
    a = (section - 1) * size + 1
    return a, min(section * size, num_tubs)


def section_layout(layout: dict[int, float], size: int) -> dict[int, float]:
    """Row coordinate of each section's centre (mean of its tubs' centres)."""
    per = defaultdict(list)
    for t, u in layout.items():
        per[section_of(t, size)].append(u)
    return {s: float(np.mean(v)) for s, v in sorted(per.items())}


def sum_by_section(tub_counts: dict, size: int, num_tubs: int) -> dict[int, dict]:
    """{tub: {fruit, flower}} -> {section: {fruit, flower}} (every section listed)."""
    n_sec = section_of(num_tubs, size)
    out = {s: {"fruit": 0, "flower": 0} for s in range(1, n_sec + 1)}
    for t, c in tub_counts.items():
        t = int(t)
        if 1 <= t <= num_tubs:
            s = section_of(t, size)
            out[s]["fruit"] += int(c.get("fruit", 0))
            out[s]["flower"] += int(c.get("flower", 0))
    return out


def num_sections(num_tubs: int, size: int) -> int:
    """60 tubs / 6 = 10 sections (a last, shorter section if it doesn't divide)."""
    return section_of(num_tubs, size)


def section_name(section: int, size: int, num_tubs: int) -> str:
    """Client-facing name, used as the dashboard key, image folder and file name:
    'Section-3 ( tub13-18)'.  No grid prefix/suffix (no 'row1_', no 'grid_')."""
    a, b = section_tubs(section, size, num_tubs)
    return f"Section-{section} ( tub{a}-{b})"


def section_from_name(name: str) -> int | None:
    """'Section-3 ( tub13-18)' -> 3 (None if it isn't a section name)."""
    import re
    m = re.match(r"^Section-(\d+) \( tub\d+-\d+\)$", name)
    return int(m.group(1)) if m else None
