"""
audio_sync.py — Détection du bip de synchronisation dans les enregistrements vocaux VR.

L'application BIM_Project_VR insère au lancement de l'activité un bip de 1 kHz, 0,5 s, amplitude 0,8, dans
chaque fichier ``*_Audio.wav`` (et le joue dans le casque). Depuis novembre 2026 l'enregistrement démarre au
chargement de la scène : plusieurs minutes de parole peuvent précéder le bip. L'ancienne détection (échantillon
le plus fort de toute la piste) se trompait dès qu'un choc micro ou un cri dépassait 0,8 : la détection repose
désormais sur une tonalité pure et soutenue dans la bande du bip, avec repli sur l'amplitude.
"""
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

BEEP_FREQ_HZ = 1000.0
BEEP_BAND_HZ = (800.0, 1400.0)
NOISE_BAND_HZ = (100.0, 700.0)
BEEP_DURATION_S = 0.5
MIN_SUSTAIN_S = 0.3
FRAME_S = 0.02
RATIO_FACTOR = 6.0          # ratio bande bip / bande bruit ≥ facteur × médiane
MIN_CONFIDENCE = 3.0        # en deçà, le résultat est signalé comme peu fiable


@dataclass
class BeepDetection:
    time_s: float
    sr: int
    method: str          # "tone" (tonalité soutenue) ou "amplitude" (repli)
    confidence: float    # ratio au pic / médiane du ratio (tone) ; 1.0 pour le repli
    duration_s: float    # durée de la tonalité détectée (0 pour le repli)

    @property
    def reliable(self) -> bool:
        return self.method == "tone" and self.confidence >= MIN_CONFIDENCE


def read_wav_mono(path: Path | str, start_s: float = 0.0, duration_s: Optional[float] = None) -> Tuple[np.ndarray, int]:
    """Lecture PCM (8/16/32 bits) en float32 mono, sans dépendance externe ; repli sur soundfile/librosa."""
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            width = wf.getsampwidth()
            total = wf.getnframes()
            start = min(int(max(0.0, start_s) * sr), total)
            wf.setpos(start)
            count = total - start if duration_s is None else min(int(max(0.0, duration_s) * sr), total - start)
            raw = wf.readframes(count)
        dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
        if dtype is None:
            raise ValueError(f"largeur PCM non gérée : {width} octets")
        samples = np.frombuffer(raw, dtype=dtype)
        if n_channels > 1:
            samples = samples.reshape(-1, n_channels).mean(axis=1)
        if width == 1:
            y = (samples.astype(np.float32) - 128.0) / 128.0
        else:
            y = samples.astype(np.float32) / float(2 ** (8 * width - 1))
        return y.astype(np.float32, copy=False), sr
    except (wave.Error, EOFError, ValueError):
        try:
            import soundfile as sf  # type: ignore
            y, sr = sf.read(str(path), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
        except Exception:
            import librosa  # type: ignore
            y, sr = librosa.load(str(path), sr=None, mono=True)
        s0 = int(max(0.0, start_s) * sr)
        s1 = len(y) if duration_s is None else min(len(y), s0 + int(duration_s * sr))
        return y[s0:s1].astype(np.float32, copy=False), int(sr)


def _bandpass(y: np.ndarray, sr: int, low: float, high: float) -> np.ndarray:
    from scipy import signal as sps
    nyq = sr / 2.0
    high = min(high, nyq * 0.95)
    if low >= high:
        return y
    sos = sps.butter(4, [low / nyq, high / nyq], btype="band", output="sos")
    return sps.sosfiltfilt(sos, y).astype(np.float32, copy=False)


def _frame_rms(y: np.ndarray, frame: int) -> np.ndarray:
    n = len(y) // frame
    if n == 0:
        return np.array([], dtype=np.float32)
    blocks = y[: n * frame].reshape(n, frame)
    return np.sqrt(np.mean(blocks.astype(np.float64) ** 2, axis=1)).astype(np.float32)


def detect_beep(
    path: Path | str,
    *,
    scan_s: Optional[float] = None,
    min_sustain_s: float = MIN_SUSTAIN_S,
    max_sustain_s: float = 3.0,
    ratio_factor: float = RATIO_FACTOR,
) -> BeepDetection:
    """
    Instant du bip de synchronisation.

    Critère principal : énergie de la bande 800–1400 Hz rapportée à la bande 100–700 Hz, par trames de 20 ms ;
    le bip est la première plage où ce ratio dépasse ``ratio_factor`` fois sa médiane pendant au moins
    ``min_sustain_s`` (et au plus ``max_sustain_s`` : la voix chantée ou un larsen plus long sont écartés).
    Repli : échantillon d'amplitude maximale (ancienne méthode), signalé par ``method="amplitude"``.
    """
    y, sr = read_wav_mono(path, 0.0, scan_s)
    if y.size == 0:
        return BeepDetection(0.0, sr, "amplitude", 0.0, 0.0)

    frame = max(1, int(FRAME_S * sr))
    beep_rms = _frame_rms(_bandpass(y, sr, *BEEP_BAND_HZ), frame)
    noise_rms = _frame_rms(_bandpass(y, sr, *NOISE_BAND_HZ), frame)
    if beep_rms.size:
        ratio = beep_rms / (noise_rms + 1e-6)
        median = float(np.median(ratio)) if ratio.size else 0.0
        thr = max(median * ratio_factor, 1e-6)
        above = ratio >= thr
        min_frames = max(1, int(min_sustain_s / FRAME_S))
        max_frames = int(max_sustain_s / FRAME_S)
        i = 0
        n = len(above)
        while i < n:
            if above[i]:
                j = i
                while j < n and above[j]:
                    j += 1
                run = j - i
                if min_frames <= run <= max_frames:
                    peak = float(ratio[i:j].max())
                    confidence = peak / median if median > 0 else peak
                    return BeepDetection(i * FRAME_S, sr, "tone", confidence, run * FRAME_S)
                i = j
            else:
                i += 1

    idx = int(np.argmax(np.abs(y)))
    return BeepDetection(idx / sr, sr, "amplitude", 1.0, 0.0)


def describe_beeps(beeps: Dict[str, BeepDetection]) -> str:
    """Ligne de journal lisible : rôle → instant, méthode, confiance."""
    parts = []
    for role, b in beeps.items():
        flag = "" if b.reliable else " (peu fiable)"
        parts.append(f"{role}={b.time_s:.2f}s [{b.method}, conf {b.confidence:.1f}]{flag}")
    return ", ".join(parts)
