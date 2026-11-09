from pathlib import Path

import pytest

from common.audio_sync import detect_beep, read_wav_mono
from conftest import write_wav


def test_beep_found_despite_louder_click(tmp_path: Path):
    path = write_wav(tmp_path / "a.wav", duration_s=120.0, beep_t=60.0, click_t=20.0)
    det = detect_beep(path)
    assert det.method == "tone"
    assert det.reliable
    assert det.time_s == pytest.approx(60.0, abs=0.05)
    assert 0.3 <= det.duration_s <= 0.8


def test_beep_found_with_speech_before(tmp_path: Path):
    path = write_wav(tmp_path / "b.wav", duration_s=200.0, beep_t=150.0, click_t=None,
                     speech_bursts=[5.0, 30.0, 60.0, 90.0, 120.0])
    det = detect_beep(path)
    assert det.time_s == pytest.approx(150.0, abs=0.05)


def test_scan_window_limits_search(tmp_path: Path):
    path = write_wav(tmp_path / "c.wav", duration_s=120.0, beep_t=60.0, click_t=None)
    det = detect_beep(path, scan_s=30.0)
    # pas de bip dans les 30 premières secondes : repli amplitude, signalé comme non fiable
    assert det.method == "amplitude" and not det.reliable


def test_read_wav_mono_window(tmp_path: Path):
    path = write_wav(tmp_path / "d.wav", duration_s=5.0, beep_t=2.0, click_t=None)
    y, sr = read_wav_mono(path, 1.0, 2.0)
    assert sr == 44100 and len(y) == 2 * sr
