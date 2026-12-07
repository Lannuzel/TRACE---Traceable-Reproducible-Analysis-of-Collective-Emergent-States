"""Parole (analyse_inv/speech/analyze_audio.py) : VAD unique et valeurs non finies."""
import numpy as np
import pytest

from analyse_inv.speech import analyze_audio as aa

SR = 16000


def _track() -> np.ndarray:
    """20 s : bruit de fond, murmure faible (2-6 s, sous -30 dBFS), parole forte (10-14 s)."""
    rng = np.random.default_rng(7)
    t = np.arange(20 * SR) / SR
    y = rng.normal(0, 0.001, t.size)
    murmur = (t >= 2) & (t < 6)
    speech = (t >= 10) & (t < 14)
    y[murmur] += 0.01 * np.sin(2 * np.pi * 220 * t[murmur])
    y[speech] += 0.3 * np.sin(2 * np.pi * 220 * t[speech])
    return y.astype(np.float32)


def test_synchrony_vad_uses_same_mask_as_segments():
    y = _track()
    frame_t = np.arange(len(aa.vad_vector(y, SR, 6.0))) * aa.HOP_LENGTH / SR
    in_murmur = (frame_t > 2.5) & (frame_t < 5.5)
    in_speech = (frame_t > 10.5) & (frame_t < 13.5)

    relative_only = aa.vad_vector(y, SR, 6.0)
    assert relative_only[in_murmur].mean() > 0.9            # sans seuil absolu, le murmure passe

    vec = aa.vad_vector(y, SR, 6.0, abs_floor_dbfs=-30.0)
    assert vec[in_murmur].sum() == 0                        # avec le seuil des segments, il ne passe plus
    assert vec[in_speech].mean() > 0.99

    segs = aa.speech_segments(y, SR, 6.0, merge_gap=0.0, abs_floor_dbfs=-30.0)
    assert len(segs) == 1
    assert segs[0][0] == pytest.approx(10.0, abs=0.1) and segs[0][1] == pytest.approx(14.0, abs=0.1)
    assert vec.sum() * aa.HOP_LENGTH / SR == pytest.approx(segs[0][1] - segs[0][0], abs=0.1)

def test_undefined_ratios_are_nan_not_inf():
    assert aa.ratio_or_nan(12, 4) == 3.0
    assert aa.ratio_or_nan(1.0, 3.0) == 0.333
    assert np.isnan(aa.ratio_or_nan(12, 0))          # aucun backchannel, ou aucun silence
    assert np.isnan(aa.ratio_or_nan(0, 0))
    assert isinstance(aa.ratio_or_nan(12, 0), float)  # jamais la chaîne "inf"
