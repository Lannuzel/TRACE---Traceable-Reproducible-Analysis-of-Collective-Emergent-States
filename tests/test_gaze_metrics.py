"""Métriques de regard directionnel (analyse_inv/gaze/analyze_gaze.py) sur des directions synthétiques."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analyse_inv.gaze import analyze_gaze as ag
from conftest import write_eye_csv

FS = 20.0
NAN3 = [np.nan, np.nan, np.nan]


def _dirs(n: int, vec) -> np.ndarray:
    return np.tile(np.asarray(vec, dtype=float), (n, 1))


def test_valid_dir_fraction_is_a_proportion():
    grid = _dirs(100, [0.0, 0.0, 1.0])
    grid[:25] = NAN3
    grid[30, 1] = np.nan  # une seule composante manquante invalide l'échantillon
    assert ag.valid_dir_fraction(grid) == pytest.approx(0.74)
    assert ag.valid_dir_fraction(_dirs(10, NAN3)) == 0.0
    assert ag.valid_dir_fraction(np.empty((0, 3))) == 0.0


def test_convergence_ratio_denominator_is_comparable_frames():
    n = 200
    first = _dirs(n, [0.0, 0.0, 1.0])
    first[: int(0.8 * n)] = NAN3            # premier rôle presque toujours invalide
    dirs = {"lecteur": first, "calculateur": _dirs(n, [0.0, 0.0, 1.0]), "modelisateur": _dirs(n, [0.0, 0.0, 1.0])}
    m = ag.convergence_metrics(dirs, FS, threshold_deg=20.0)
    assert m["gaze_convergence_ratio"] == pytest.approx(1.0)   # valait 5,0 avec le dénominateur du premier rôle

    # Une seule paire comparable sur la moitié des échantillons, convergente : ratio 1 sur cette moitié.
    b = _dirs(n, [0.0, 0.0, 1.0])
    b[n // 2:] = NAN3
    m = ag.convergence_metrics({"a": _dirs(n, [0.0, 0.0, 1.0]), "b": b}, FS, threshold_deg=20.0)
    assert m["gaze_convergence_ratio"] == pytest.approx(1.0)
    assert m["gaze_convergence_dur_total_s"] == pytest.approx(n / 2 / FS)

    # Directions opposées : aucune convergence ; aucune paire comparable : ratio indéfini.
    m = ag.convergence_metrics({"a": _dirs(n, [0.0, 0.0, 1.0]), "b": _dirs(n, [0.0, 0.0, -1.0])}, FS, 20.0)
    assert m["gaze_convergence_ratio"] == 0.0
    m = ag.convergence_metrics({"a": _dirs(n, NAN3), "b": _dirs(n, [0.0, 0.0, 1.0])}, FS, 20.0)
    assert np.isnan(m["gaze_convergence_ratio"])


def test_mutual_gaze_ratio_needs_both_angles():
    n = 200
    pos = {"a": _dirs(n, [0.0, 1.6, 0.0]), "b": _dirs(n, [0.0, 1.6, 2.0])}
    a = _dirs(n, [0.0, 0.0, 1.0])     # a regarde b
    a[n // 2:] = NAN3                 # direction de a perdue sur la seconde moitié
    dirs = {"a": a, "b": _dirs(n, [0.0, 0.0, -1.0])}   # b regarde a
    m = ag.mutual_gaze_directional(dirs, pos, FS, threshold_deg=30.0)
    assert m["mutual_gaze_ratio"] == pytest.approx(1.0)   # valait 0,5 : la moitié non évaluable comptait
    assert m["mutual_gaze_dur_total_s"] == pytest.approx(n / 2 / FS)

    # b regarde ailleurs : pas de regard mutuel ; rien d'évaluable : ratio indéfini.
    m = ag.mutual_gaze_directional({"a": _dirs(n, [0.0, 0.0, 1.0]), "b": _dirs(n, [1.0, 0.0, 0.0])}, pos, FS, 30.0)
    assert m["mutual_gaze_ratio"] == 0.0
    m = ag.mutual_gaze_directional({"a": _dirs(n, NAN3), "b": _dirs(n, [0.0, 0.0, -1.0])}, pos, FS, 30.0)
    assert np.isnan(m["mutual_gaze_ratio"])


# --- Axe de temps commun : chaque casque a sa propre horloge locale ---------------------------------

def _write_corrected(path, marker_local: float, tau: np.ndarray, pos) -> None:
    """CSV corrigé d'un rôle : direction tournant à 2 °/s en fonction du temps de tâche tau."""
    az = np.radians(2.0 * tau)
    df = pd.DataFrame({
        "Time": tau + marker_local,          # horloge locale du casque
        "DirX": np.sin(az), "DirY": 0.0, "DirZ": np.cos(az),
        "TrueOriginX": pos[0], "TrueOriginY": pos[1], "TrueOriginZ": pos[2],
    })
    df.to_csv(path, sep=";", index=False)


def test_roles_are_aligned_on_their_own_marker(tmp_path):
    tp, sc, grp = "T1_TEST", "S1", "bim011"
    markers = {"lecteur": 100.0, "calculateur": 130.0, "modelisateur": 75.0}   # casques lancés à des instants différents
    corrected = tmp_path / "eyetracking_corrected"
    corrected.mkdir()
    tau = np.arange(-20.0, 60.0, 1.0 / 30.0)
    role_paths = {}
    for i, (role, marker_local) in enumerate(markers.items()):
        src_dir = tmp_path / "data" / tp / "VR" / sc / grp / role
        src_dir.mkdir(parents=True)
        write_eye_csv(src_dir / "2026-11-09_10-00-00_EyeTrackingData.csv", marker_t=marker_local,
                      t_start=marker_local - 20.0, t_end=marker_local + 60.0)
        path = corrected / f"{tp}__{sc}__{grp}__{role}_EyeTrackingData_corrected.csv"
        _write_corrected(path, marker_local, tau, pos=(float(i), 1.6, 0.0))
        role_paths[role] = path

    args = SimpleNamespace(data_dir=tmp_path / "data", out_dir=tmp_path / "out", t0=None, t1=None, fs_grid=FS,
                           convergence_angle_deg=20.0, mutual_gaze_angle_deg=30.0, overlap_ms=100.0,
                           win=30.0, step=30.0)
    overall, _, participants = ag.run_one_group(f"{tp}__{sc}__{grp}", role_paths, args)

    # Les trois regards suivent la même direction au même instant de tâche : convergence totale.
    # Sans recalage, 30 s d'écart d'horloge font 60° d'écart de direction et aucune convergence.
    assert overall["gaze_convergence_ratio"].iloc[0] == pytest.approx(1.0, abs=0.01)
    assert overall["interaction_duration_s"].iloc[0] == pytest.approx(60.0, abs=0.1)
    assert (participants["pct_dir_valid"] > 0.99).all()


def test_analysis_window_never_starts_before_task():
    a = pd.DataFrame({"Time": np.arange(-30.0, 50.0)})
    b = pd.DataFrame({"Time": np.arange(-10.0, 80.0)})
    assert ag.analysis_window({"a": a, "b": b}, aligned=True) == (0.0, 49.0)
    assert ag.analysis_window({"a": a, "b": b}, aligned=False) == (-10.0, 49.0)   # sans MARKER : plage commune
    assert ag.analysis_window({"a": a, "b": b}, aligned=True, t0_arg=10.0, t1_arg=20.0) == (10.0, 20.0)
    # Enregistrement arrêté avant le MARKER : rien à analyser (l'ancien repli analysait la phase pré-MARKER).
    early = pd.DataFrame({"Time": np.arange(-30.0, -5.0)})
    assert ag.analysis_window({"a": early, "b": b}, aligned=True) is None


def test_no_partial_alignment_when_a_marker_is_missing():
    dfs = {"a": pd.DataFrame({"Time": [100.0, 101.0]}), "b": pd.DataFrame({"Time": [50.0, 51.0]})}
    out, aligned = ag.align_roles_on_marker(dfs, {"a": 100.0})
    assert aligned is False and out["a"]["Time"].iloc[0] == 100.0
    out, aligned = ag.align_roles_on_marker(dfs, {"a": 100.0, "b": 50.0})
    assert aligned is True and out["a"]["Time"].iloc[0] == 0.0 and out["b"]["Time"].iloc[0] == 0.0
    assert dfs["a"]["Time"].iloc[0] == 100.0   # entrées non modifiées
