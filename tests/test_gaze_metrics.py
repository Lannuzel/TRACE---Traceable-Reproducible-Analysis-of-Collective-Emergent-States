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
