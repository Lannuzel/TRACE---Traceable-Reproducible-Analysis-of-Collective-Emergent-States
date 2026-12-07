"""
Attention partagée par objet (colonne ObjectHit) : fixations par participant et épisodes où plusieurs
participants fixent le même objet au même instant.

Utilisé par le sociogramme (visualisation_sociale/mirage_sociogram.py). Le pipeline INV directionnel
(analyze_gaze.py) n'utilise pas l'objet touché.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.temporal import episodes_from_bool

def detect_fixations_per_participant(gaze_df: pd.DataFrame, min_fix: float = 0.2) -> pd.DataFrame:
    """Détecte les fixations par participant à partir d'un DataFrame objet (ObjectHit)."""
    gaze_df = gaze_df.sort_values(["participant", "time"])
    out = []
    for pid, g in gaze_df.groupby("participant"):
        arr = g[["time", "object_id"]].to_numpy()
        if arr.size == 0:
            continue
        i = 0
        while i < len(arr):
            start = i
            oid = arr[i, 1]
            while i + 1 < len(arr) and arr[i + 1, 1] == oid:
                i += 1
            t_start = float(arr[start, 0])
            t_end = float(arr[i, 0])
            if (t_end - t_start) >= min_fix:
                out.append((pid, oid, t_start, t_end))
            i += 1
    if not out:
        return pd.DataFrame(columns=["participant", "object_id", "onset", "offset"])
    return pd.DataFrame(out, columns=["participant", "object_id", "onset", "offset"])


def shared_object_metrics(
    fix_df: pd.DataFrame,
    t0: float,
    t1: float,
    fs_grid: float,
    min_participants: int = 2,
    overlap_min_s: float = 0.10,
) -> Dict[str, float]:
    """Épisodes d'attention partagée (≥min_participants fixent le même objet simultanément)."""
    _empty = {
        "shared_ratio": np.nan, "n_episodes": 0, "dur_total_s": 0.0, "dur_mean_s": np.nan,
        "dur_median_s": np.nan, "dur_q25_s": np.nan, "dur_q75_s": np.nan, "dur_iqr_s": np.nan,
    }
    if fix_df.empty:
        return _empty

    grid = np.arange(t0, t1, 1.0 / fs_grid)
    if grid.size == 0:
        return _empty

    per_obj_counts: Dict[str, np.ndarray] = {}
    for _, r in fix_df.iterrows():
        oid = r["object_id"]
        if oid not in per_obj_counts:
            per_obj_counts[oid] = np.zeros_like(grid, dtype=np.int32)
        m = (grid >= max(float(r["onset"]), t0)) & (grid < min(float(r["offset"]), t1))
        per_obj_counts[oid][m] += 1

    sameobj = np.zeros_like(grid, dtype=bool)
    for arr in per_obj_counts.values():
        sameobj |= (arr >= min_participants)

    n, tot, mean = episodes_from_bool(sameobj, fs_grid)

    if n > 0 and overlap_min_s > 0:
        edges = np.diff(np.concatenate(([False], sameobj, [False])).astype(np.int8))
        on_ix = np.where(edges == 1)[0]
        off_ix = np.where(edges == -1)[0]
        durs = (off_ix - on_ix) / fs_grid
        keep = durs >= overlap_min_s
        if not np.all(keep):
            sameobj2 = np.zeros_like(sameobj)
            for a, b, k in zip(on_ix, off_ix, keep):
                if k:
                    sameobj2[a:b] = True
            sameobj = sameobj2
            n, tot, mean = episodes_from_bool(sameobj, fs_grid)

    shared_ratio = float(np.mean(sameobj)) if grid.size else np.nan

    edges2 = np.diff(np.concatenate(([False], sameobj, [False])).astype(np.int8))
    on_ix2 = np.where(edges2 == 1)[0]
    off_ix2 = np.where(edges2 == -1)[0]
    episodes_dur = list((off_ix2 - on_ix2) / fs_grid) if len(on_ix2) > 0 else []

    if episodes_dur:
        shared_dur_median = float(np.median(episodes_dur))
        shared_dur_q25    = float(np.percentile(episodes_dur, 25))
        shared_dur_q75    = float(np.percentile(episodes_dur, 75))
        shared_dur_iqr    = shared_dur_q75 - shared_dur_q25
    else:
        shared_dur_median = shared_dur_q25 = shared_dur_q75 = shared_dur_iqr = np.nan

    return {
        "shared_ratio":    shared_ratio,
        "n_episodes":      n,
        "dur_total_s":     tot,
        "dur_mean_s":      mean,
        "dur_median_s":    shared_dur_median,
        "dur_q25_s":       shared_dur_q25,
        "dur_q75_s":       shared_dur_q75,
        "dur_iqr_s":       shared_dur_iqr,
    }
