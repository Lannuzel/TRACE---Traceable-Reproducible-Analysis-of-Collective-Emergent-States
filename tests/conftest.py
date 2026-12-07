"""
Fixtures communes : génération de sessions synthétiques au format exact des fichiers produits par
l'application BIM_Project_VR (formats « legacy » d'avant novembre 2026 et format courant).
"""
from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

ROLES_BIM = {"lecteur": "Lecteur", "calculateur": "Calculateur", "modelisateur": "Modelisateur"}

# Sous-ensemble des 70 expressions OVRFaceExpressions écrites par l'application (ordre de l'énumération).
FACE_COLUMNS = [
    "BrowLowererL", "BrowLowererR", "CheekPuffL", "CheekPuffR", "CheekRaiserL", "CheekRaiserR",
    "ChinRaiserB", "ChinRaiserT", "InnerBrowRaiserL", "InnerBrowRaiserR", "JawDrop",
    "LipCornerDepressorL", "LipCornerDepressorR", "LipCornerPullerL", "LipCornerPullerR",
    "UpperLipRaiserL", "UpperLipRaiserR",
]


def _fmt(value: float, decimal: str, digits: int = 4) -> str:
    s = f"{value:.{digits}f}"
    return s.replace(".", ",") if decimal == "," else s


def _utc(seconds: float) -> str:
    base = np.datetime64("2026-11-09T10:00:00.000")
    return str(base + np.timedelta64(int(seconds * 1000), "ms")) + "Z"


def _stamp(t: float, net: float, fmt: str) -> str:
    """Colonnes de temps : 'current' = Time;NetTime;Utc ; 'legacy_time' = Time ; 'legacy_timestamp' = Timestamp."""
    if fmt == "current":
        return f"{t:.4f};{net:.3f};{_utc(t)}"
    return f"{t:.4f}"


def _time_header(fmt: str) -> str:
    if fmt == "current":
        return "Time;NetTime;Utc"
    if fmt == "legacy_timestamp":
        return "Timestamp"
    return "Time"


def write_eye_csv(path: Path, *, fmt: str = "current", decimal: str = ".", t_start: float = 40.0,
                  marker_t: float = 100.0, t_end: float = 160.0, fs: float = 30.0, net_offset: float = 500.0,
                  objects: Optional[List[str]] = None, origin=(2.2, 1.6, 0.4), with_end: bool = True) -> Path:
    objects = objects or ["Table", "Chair", "Wall", ""]
    rng = np.random.default_rng(1)
    lines = [_time_header(fmt) + ";RayOriginX;RayOriginY;RayOriginZ;HitPointX;HitPointY;HitPointZ;ObjectHit"]
    t = t_start
    marker_written = False
    while t <= t_end:
        if not marker_written and t >= marker_t:
            lines.append(_stamp(marker_t, marker_t + net_offset, fmt) + ";MARKER")
            marker_written = True
        hit = (origin[0] + rng.normal(0, 1.5), origin[1] + rng.normal(0, 0.5), origin[2] + 3 + rng.normal(0, 1))
        obj = objects[int(rng.integers(0, len(objects)))]
        fields = [_stamp(t, t + net_offset, fmt)] + [_fmt(v, decimal) for v in origin] + [_fmt(v, decimal) for v in hit] + [obj]
        lines.append(";".join(fields))
        t += 1.0 / fs
    text = "\n".join(lines) + "\n" + ("END" if with_end else "")
    path.write_text(text, encoding="utf-8")
    return path


def write_face_csv(path: Path, *, fmt: str = "current", decimal: str = ".", t_start: float = 40.0,
                   marker_t: float = 100.0, t_end: float = 160.0, fs: float = 30.0, net_offset: float = 500.0) -> Path:
    rng = np.random.default_rng(2)
    lines = [_time_header(fmt) + ";" + ";".join(FACE_COLUMNS)]
    t = t_start
    marker_written = False
    while t <= t_end:
        if not marker_written and t >= marker_t:
            lines.append(_stamp(marker_t, marker_t + net_offset, fmt) + ";MARKER")
            marker_written = True
        weights = np.clip(rng.beta(1.2, 8, size=len(FACE_COLUMNS)), 0, 1)
        lines.append(_stamp(t, t + net_offset, fmt) + ";" + ";".join(_fmt(w, decimal) for w in weights))
        t += 1.0 / fs
    path.write_text("\n".join(lines) + "\nEND", encoding="utf-8")
    return path


def write_positions_csv(path: Path, *, fmt: str = "current", decimal: str = ".", t_start: float = 40.0,
                        marker_t: float = 100.0, t_end: float = 160.0, fs: float = 2.0, net_offset: float = 500.0,
                        other: str = "Lecteur", missing_other: bool = False) -> Path:
    rng = np.random.default_rng(3)
    lines = [_time_header(fmt) + f";Player0_PosX;Player0_PosY;Player0_PosZ;{other}_PosX;{other}_PosY;{other}_PosZ"]
    t = t_start
    marker_written = False
    while t <= t_end:
        if not marker_written and t >= marker_t:
            lines.append(_stamp(marker_t, marker_t + net_offset, fmt) + ";MARKER")
            marker_written = True
        p0 = (2.2 + rng.normal(0, 0.05), 1.65, 0.4 + rng.normal(0, 0.05))
        if missing_other:
            tail = "N/A;N/A;N/A"
        else:
            tail = ";".join(_fmt(v, decimal) for v in (1.0, 1.6, 1.5))
        lines.append(_stamp(t, t + net_offset, fmt) + ";" + ";".join(_fmt(v, decimal) for v in p0) + ";" + tail)
        t += 1.0 / fs
    path.write_text("\n".join(lines) + "\nEND", encoding="utf-8")
    return path


def write_wav(path: Path, *, duration_s: float = 120.0, beep_t: float = 60.0, sr: int = 44100,
              click_t: Optional[float] = 20.0, speech_bursts: Optional[List[float]] = None) -> Path:
    """Bruit de fond + bouffées de « parole » (bruit 200-600 Hz) + éventuel clic plus fort que le bip + bip 1 kHz."""
    rng = np.random.default_rng(4)
    n = int(duration_s * sr)
    y = rng.normal(0, 0.01, n).astype(np.float32)
    tt = np.arange(n) / sr
    for b in (speech_bursts or [10.0, 35.0, 80.0, 100.0]):
        mask = (tt >= b) & (tt < b + 3.0)
        y[mask] += (0.3 * np.sin(2 * np.pi * 180 * tt[mask]) + 0.2 * np.sin(2 * np.pi * 420 * tt[mask])
                    + rng.normal(0, 0.05, mask.sum())).astype(np.float32)
    if click_t is not None:
        c0 = int(click_t * sr)
        y[c0: c0 + int(0.003 * sr)] = 0.98  # clic plus fort que le bip
    b0 = int(beep_t * sr)
    nb = int(0.5 * sr)
    env = np.ones(nb, dtype=np.float32)
    fade = int(0.01 * sr)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    y[b0: b0 + nb] += (0.8 * env * np.sin(2 * np.pi * 1000.0 * np.arange(nb) / sr)).astype(np.float32)
    pcm = np.clip(y, -1, 1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((pcm * 32767).astype("<i2").tobytes())
    return path


CHAIRS = [("Chair0(Clone)", 3.37, 0.0, 2.42, 90.0), ("Chair1(Clone)", 1.54, 0.0, 0.95, 0.0),
          ("TablePref(Clone)", -0.33, 0.0, -0.5, 180.0)]
RESERVATIONS = [("CylinderMurV2(Clone)", "Untagged", (5.1, 2.83, 3.81), (-0.5, 0.5, 0.5, 0.5), (0.32, 0.2, 0.32)),
                ("SquareHoleFloorV2(Clone)", "Untagged", (-1.25, 0.0, 7.4), (0.0, 0.0, 0.0, 1.0), (0.4, 0.2, 0.6))]
EQUIPMENTS = [("Radiateur1(Clone)", "Radiateur", (1.0, 0.5, 3.0), 0.0), ("Bouche2(Clone)", "Bouche", (-2.5, 2.4, 1.25), 0.75)]


def _unity_time(t: float, decimal: str) -> str:
    """`Time.time + ", "` : float.ToString() dans la langue du casque, sans zéros de fin."""
    return repr(float(t)).replace(".", decimal) if decimal == "," else repr(float(t))


def write_chair_bilan(path: Path, *, decimal: str = ",", marker_t: float = 100.0, t_end: float = 160.5,
                      status: str = "Succeed") -> Path:
    """Bilan XP1, ancien format (ChairPositionDataLogger avant le passage au CSV)."""
    rows = ["Time; ID ; Position", "", f"{marker_t};MARKER", f"Task Status , {status}", "",
            "time, name, position.x, position.y, position.z, rotation.y"]
    for name, x, y, z, rot in CHAIRS:
        rows.append(", ".join([_unity_time(t_end, decimal), name, _fmt(x, decimal, 3), _fmt(y, decimal, 3),
                               _fmt(z, decimal, 3), _fmt(rot, decimal, 1)]))
    path.write_text("\n".join(rows) + "\nEND", encoding="utf-8")
    return path


def write_reservation_bilan(path: Path, *, decimal: str = ",", marker_t: float = 100.0, t_end: float = 160.5,
                            status: str = "Succeed", with_tag: bool = True) -> Path:
    """Bilan XP2, ancien format ; with_tag=False reproduit les fichiers d'avant l'ajout du tag."""
    rows = ["Time; ID ; Position", "", f"{marker_t};MARKER", f"Task Status , {status}", "",
            "time,name,tag, position.x , position.y, position.z, rotation.x ,rotation.y ,rotation.z, rotation.w , scaleX ,scaleY, scaleZ"]
    for name, tag, pos, rot, scale in RESERVATIONS:
        fields = [_unity_time(t_end, decimal), name] + ([tag] if with_tag else [])
        fields += [_fmt(v, decimal, 3) for v in (*pos, *rot, *scale)]
        rows.append(", ".join(fields))
    path.write_text("\n".join(rows) + "\nEND", encoding="utf-8")
    return path


def write_calepinage_bilan(path: Path, *, decimal: str = ",", marker_t: float = 100.0, t_end: float = 160.5,
                           status: str = "Succeed") -> Path:
    """Bilan XP3, ancien format : `t; nom; type; (x, y, z);  taux` (Vector3.ToString())."""
    rows = ["Time; ID ; Position", "", f"{marker_t};MARKER", f"Task Status , {status}", ""]
    for name, kind, pos, taux in EQUIPMENTS:
        vec = "(" + ", ".join(_fmt(v, decimal, 2) for v in pos) + ")"
        rows.append(f"{_unity_time(t_end, decimal)}; {name}; {kind}; {vec};  {_unity_time(taux, decimal)}")
    path.write_text("\n".join(rows) + "\nEND", encoding="utf-8")
    return path


def write_bilan_csv(path: Path, kind: str, *, marker_t: float = 100.0, t_end: float = 160.5,
                    net_offset: float = 500.0, status: str = "Succeed") -> Path:
    """Bilan au nouveau format : vrai CSV `;`, colonnes de temps communes, culture invariante."""
    stamp_end = _stamp(t_end, t_end + net_offset, "current")
    if kind == "chair":
        rows = ["Time;NetTime;Utc;Name;X;Y;Z;RotY"]
        body = [";".join([stamp_end, n, f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", f"{r:.1f}"]) for n, x, y, z, r in CHAIRS]
    elif kind == "reservation":
        rows = ["Time;NetTime;Utc;Name;Tag;X;Y;Z;RotX;RotY;RotZ;RotW;ScaleX;ScaleY;ScaleZ"]
        body = [";".join([stamp_end, n, tag] + [f"{v:.3f}" for v in (*pos, *rot, *scale)])
                for n, tag, pos, rot, scale in RESERVATIONS]
    else:
        rows = ["Time;NetTime;Utc;Name;Type;X;Y;Z;TauxBrassage"]
        body = [";".join([stamp_end, n, typ] + [f"{v:.3f}" for v in (*pos, taux)]) for n, typ, pos, taux in EQUIPMENTS]
    rows += [_stamp(marker_t, marker_t + net_offset, "current") + ";MARKER", f"Task Status , {status}"] + body
    path.write_text("\n".join(rows) + "\nEND", encoding="utf-8")
    return path

def write_session_json(path: Path, *, role: str, scene: str, session: str = "Session_test",
                       marker_t: float = 100.0, files: Optional[List[Path]] = None, device: str = "Quest Pro") -> Path:
    data = {
        "sessionName": session,
        "role": role,
        "scene": scene,
        "applicationId": "CollectiveIntelligence.CESI.EXP1",
        "applicationVersion": "3.1",
        "unityVersion": "2022.3.56f1",
        "deviceModel": "Oculus Quest",
        "deviceName": device,
        "deviceId": "abc",
        "appStartedUtc": _utc(0.0),
        "markerLocalTime": marker_t,
        "markerNetTime": marker_t + 500.0,
        "markerUtc": _utc(marker_t),
        "endLocalTime": 160.0,
        "endNetTime": 660.0,
        "endUtc": _utc(160.0),
        "completed": True,
        "stoppedByTimeout": False,
        "feedbackGaze": False,
        "feedbackVoice": False,
        "feedbackFace": False,
        "files": [{"name": f.name, "bytes": f.stat().st_size} for f in (files or [])],
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def make_headset_folder(folder: Path, *, role_bim: str, scene: str = "Exp1_V3", fmt: str = "current",
                        decimal: str = ".", stamp: str = "2026-11-09_10-00-00", beep_t: float = 60.0) -> Dict[str, Path]:
    """Dossier Data/ d'un casque : les fichiers d'une session, tels que l'application les écrit."""
    folder.mkdir(parents=True, exist_ok=True)
    files = {
        "eye": write_eye_csv(folder / f"{stamp}_EyeTrackingData.csv", fmt=fmt, decimal=decimal),
        "face": write_face_csv(folder / f"{stamp}_FaceTrackingData.csv", fmt=fmt, decimal=decimal),
        "pos": write_positions_csv(folder / f"{stamp}_UsersPositions.csv", fmt=fmt, decimal=decimal),
        "wav": write_wav(folder / f"{stamp}_Audio.wav", beep_t=beep_t, duration_s=90.0),
        "chair": write_chair_bilan(folder / f"{stamp}_ChairePositionData.csv", decimal=decimal),
    }
    files["manifest"] = write_session_json(folder / f"{stamp}_Session.json", role=role_bim, scene=scene,
                                           files=list(files.values()))
    return files


def make_trace_group(root: Path, *, timepoint: str = "T1_TEST", scenario: str = "S1", group: str = "bim001",
                     fmt: str = "current", decimal: str = ".") -> Path:
    """Arborescence attendue par TRACE : <root>/<timepoint>/VR/<Sn>/<group>/<role>/..."""
    group_dir = root / timepoint / "VR" / scenario / group
    for role, role_bim in ROLES_BIM.items():
        make_headset_folder(group_dir / role, role_bim=role_bim, fmt=fmt, decimal=decimal)
    return group_dir


@pytest.fixture
def trace_group(tmp_path: Path) -> Path:
    return make_trace_group(tmp_path / "data")


@pytest.fixture
def receiver_tree(tmp_path: Path) -> Path:
    """Sortie de docs/receive_data.py : <out>/<markerUtc>_<session>/<Rôle>_<casque>/fichiers."""
    out = tmp_path / "sessions"
    session_dir = out / "2026-11-09T10-01-40_Session_test"
    for role, role_bim in ROLES_BIM.items():
        make_headset_folder(session_dir / f"{role_bim}_Quest-{role[:3]}", role_bim=role_bim)
    return out
