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


def test_composites_defined_for_pc_groups_without_gaze():
    df = _speech_frame()
    df["gaze_convergence_ratio"] = [0.30, 0.50, 0.99, 0.99]   # les valeurs PC sont forcées à NaN
    df["mutual_gaze_ratio"] = [0.10, 0.05, 0.99, 0.99]
    df["gaze_entropy_dir_mean"] = [0.70, 0.90, 0.99, 0.99]
    w = hlf.Weights()
    out = hlf.compute_composites(df, w=w)

    assert out["tms_coordination_idx"].notna().all()
    assert out["tms_credibility_idx"].notna().all()

    z_turns = zscore_series(df["total_turns"])
    z_ovl = zscore_series(df["overlap_ratio"])
    z_mean = zscore_series(df["mean_turn_s"])
    pc = (df["condition"] == "PC").to_numpy()
    coord_speech = w.coord_total_turns * z_turns + w.coord_mean_turn_s * z_mean + w.coord_overlap_ratio * z_ovl
    cred_speech = w.cred_total_turns * z_turns + w.cred_overlap_ratio * z_ovl
    np.testing.assert_allclose(out["tms_coordination_idx"].to_numpy()[pc], coord_speech.to_numpy()[pc])
    np.testing.assert_allclose(out["tms_credibility_idx"].to_numpy()[pc], cred_speech.to_numpy()[pc])
    # Les groupes VR reçoivent en plus leurs termes de regard.
    assert not np.allclose(out["tms_coordination_idx"].to_numpy()[~pc], coord_speech.to_numpy()[~pc])


def test_sum_available_terms_all_missing_is_nan():
    terms = [pd.Series([1.0, np.nan, np.nan]), pd.Series([2.0, 3.0, np.nan])]
    np.testing.assert_allclose(hlf._sum_available_terms(terms), [3.0, 3.0, np.nan])
    assert np.isnan(hlf._sum_available_terms([]))

def test_convergence_episode_mean_duration_is_total_over_count(tmp_path):
    path = tmp_path / "ALL_metrics_overall.csv"
    pd.DataFrame({
        "group_id": ["bim011", "bim012", "bim013"],
        "condition": ["VR"] * 3,
        "scenario": ["S1"] * 3,
        "timepoint": ["T1"] * 3,
        "interaction_duration_s": [600.0, 600.0, 600.0],
        "gaze_convergence_ratio": [0.4, 0.2, 0.0],
        "gaze_convergence_n_episodes": [40, 10, 0],
        "gaze_convergence_dur_total_s": [120.0, 45.0, 0.0],
    }).to_csv(path, index=False)
    out = hlf.load_gaze_group(str(path)).set_index("group_id")
    assert out.loc["bim011", "gaze_convergence_episode_dur_mean_s"] == pytest.approx(3.0)
    assert out.loc["bim012", "gaze_convergence_episode_dur_mean_s"] == pytest.approx(4.5)
    assert np.isnan(out.loc["bim013", "gaze_convergence_episode_dur_mean_s"])   # aucun épisode
    assert out.loc["bim011", "log_gaze_convergence_episode_dur_mean_s"] == pytest.approx(np.log1p(3.0))
