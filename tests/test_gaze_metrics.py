"""Métriques de regard directionnel (analyse_inv/gaze/analyze_gaze.py) sur des directions synthétiques."""
import numpy as np
import pytest

from analyse_inv.gaze import analyze_gaze as ag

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
