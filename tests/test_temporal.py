"""Utilitaires temporels (common/temporal.py)."""
import numpy as np

from common.temporal import drop_short_episodes, episodes_from_bool


def test_drop_short_episodes():
    fs = 20.0
    mask = np.zeros(100, dtype=bool)
    mask[10:11] = True      # 0,05 s : retiré
    mask[30:32] = True      # 0,10 s : conservé (seuil inclus)
    mask[50:90] = True      # 2 s : conservé
    out = drop_short_episodes(mask, fs, 0.10)
    assert not out[10] and out[30:32].all() and out[50:90].all()
    assert episodes_from_bool(out, fs)[0] == 2
    assert mask[10]                                              # entrée non modifiée
    assert drop_short_episodes(mask, fs, 0.0) is not None and drop_short_episodes(mask, fs, 0.0).sum() == mask.sum()
    assert drop_short_episodes(np.zeros(0, dtype=bool), fs, 0.1).size == 0
