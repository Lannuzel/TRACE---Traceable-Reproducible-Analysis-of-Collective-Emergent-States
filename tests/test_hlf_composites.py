"""Indices composites de haut niveau (analyse_inv/hlf/compute_high_level_features.py)."""
import numpy as np
import pandas as pd
import pytest

from analyse_inv.hlf import compute_high_level_features as hlf
from common.stats import zscore_series


def _speech_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "group_id": ["bim001", "bim002", "bim003", "bim004"],
        "condition": ["VR", "VR", "PC", "PC"],
        "scenario": ["S1"] * 4,
        "timepoint": ["T1"] * 4,
        "total_turns": [40.0, 55.0, 62.0, 30.0],
        "overlap_ratio": [0.05, 0.12, 0.08, 0.02],
        "mean_turn_s": [2.0, 3.5, 1.5, 4.0],
        "audio_participation_entropy": [1.05, 0.80, 0.95, 0.60],
        "max_speech_ratio": [0.40, 0.55, 0.45, 0.70],
        "speech_balance_cv": [0.10, 0.35, 0.20, 0.50],
    })


def test_specialization_index_includes_participation_entropy():
    df = _speech_frame()
    w = hlf.Weights()
    out = hlf.compute_composites(df, w=w)
    expected = (w.spec_mean_turn_s * zscore_series(df["mean_turn_s"])
                + w.spec_participation_entropy * zscore_series(df["audio_participation_entropy"])
                + w.spec_max_speech_ratio * zscore_series(df["max_speech_ratio"])
                + w.spec_speech_balance_cv * zscore_series(df["speech_balance_cv"]))
    np.testing.assert_allclose(out["tms_specialization_idx"].to_numpy(), expected.to_numpy())

    # Ancien nom de colonne seul présent : même résultat.
    legacy = df.rename(columns={"audio_participation_entropy": "participation_entropy"})
    out_legacy = hlf.compute_composites(legacy, w=w)
    np.testing.assert_allclose(out_legacy["tms_specialization_idx"].to_numpy(), expected.to_numpy())
