"""Attention partagée par objet (analyse_inv/gaze/shared_object.py), utilisée par le sociogramme."""
import numpy as np
import pandas as pd
import pytest

from analyse_inv.gaze.shared_object import detect_fixations_per_participant, shared_object_metrics


def _gaze(participant: str, spans) -> pd.DataFrame:
    """Échantillons à 20 Hz : spans = [(t_debut, t_fin, objet), ...]."""
    rows = []
    for t0, t1, obj in spans:
        for t in np.arange(t0, t1, 0.05):
            rows.append({"participant": participant, "time": round(float(t), 3), "object_id": obj})
    return pd.DataFrame(rows)


def test_fixations_and_shared_episodes():
    gaze = pd.concat([
        _gaze("lecteur", [(0.0, 5.0, "Table"), (5.0, 10.0, "Wall")]),
        _gaze("calculateur", [(0.0, 2.0, "Chair"), (2.0, 8.0, "Table"), (8.0, 10.0, "Wall")]),
    ], ignore_index=True)
    fix = detect_fixations_per_participant(gaze, min_fix=0.2)
    assert len(fix) == 5
    assert set(fix["object_id"]) == {"Table", "Wall", "Chair"}

    m = shared_object_metrics(fix, 0.0, 10.0, fs_grid=20.0)
    # Table partagée de 2 à 5 s, Wall de 8 à 10 s : 2 épisodes, environ 5 s sur 10.
    assert m["n_episodes"] == 2
    assert m["dur_total_s"] == pytest.approx(5.0, abs=0.2)
    assert m["shared_ratio"] == pytest.approx(0.5, abs=0.02)


def test_shared_metrics_empty():
    empty = pd.DataFrame(columns=["participant", "object_id", "onset", "offset"])
    m = shared_object_metrics(empty, 0.0, 10.0, fs_grid=20.0)
    assert m["n_episodes"] == 0 and np.isnan(m["shared_ratio"])
