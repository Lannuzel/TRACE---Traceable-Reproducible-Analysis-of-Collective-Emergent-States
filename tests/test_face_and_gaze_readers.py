"""Les lecteurs des modules existants acceptent le format BIM_Project_VR de novembre 2026 (Time;NetTime;Utc)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyse_inv.face.analyze_aus_group import preprocess_time_align, _interpolate_gaps
from analyse_inv.gaze import reconstruct_eyetracking as rec
from analyse_inv.gaze import diagnose_eyetracking as diag
from analyse_inv.gaze import refine_yaw_eyetracking as ref
from analyse_inv.gaze.analyze_gaze import _extract_marker_time
from common.unity_csv import read_unity_csv
from conftest import write_eye_csv, write_face_csv, write_positions_csv


@pytest.mark.parametrize("fmt", ["current", "legacy_timestamp"])
def test_face_preprocess_accepts_both_headers(tmp_path: Path, fmt: str):
    path = write_face_csv(tmp_path / "face.csv", fmt=fmt, decimal=",")
    parsed = read_unity_csv(path, time_col="Timestamp", drop_aux_time=True)
    df = preprocess_time_align(parsed.df, time_col="Timestamp", origin=parsed.marker_time)
    assert df.index.name == "Timestamp"
    assert df.index.min() == pytest.approx(-60.0, abs=0.1)   # 40 s de données avant le MARKER à 100 s
    assert "Utc" not in df.columns and "NetTime" not in df.columns
    assert df["CheekRaiserL"].notna().all()


def test_face_preprocess_marker_detection_without_origin(tmp_path: Path):
    path = write_face_csv(tmp_path / "face.csv", fmt="current", decimal=".")
    raw = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False, skipfooter=1, engine="python")
    df = preprocess_time_align(raw, time_col="Timestamp")
    assert df.index.min() == pytest.approx(-60.0, abs=0.1)


def test_interpolate_gaps_keeps_long_gaps_nan():
    t = np.arange(0, 10, 0.5)
    s = np.sin(t)
    s[2:3] = np.nan          # trou de 0,5 s → comblé
    s[8:14] = np.nan         # trou de 3 s → conservé NaN
    df = pd.DataFrame({"a": s}, index=t)
    out = _interpolate_gaps(df, max_gap_s=1.0)
    assert out["a"].iloc[2] == pytest.approx((s[1] + s[3]) / 2)
    assert out["a"].iloc[8:14].isna().all()
    assert out["a"].iloc[0] == pytest.approx(s[0])  # pas d'extrapolation : bords inchangés


def test_reconstruct_readers_keep_text_columns(tmp_path: Path):
    eye = write_eye_csv(tmp_path / "eye.csv", fmt="current", decimal=",")
    pos = write_positions_csv(tmp_path / "pos.csv", fmt="current", decimal=",")
    df_eye, markers, dec = rec.read_eye_csv(eye)
    assert dec == "," and markers and float(markers[0][0]) == pytest.approx(100.0)
    assert df_eye["ObjectHit"].dtype == object and (df_eye["ObjectHit"] == "Table").any()
    assert df_eye["RayOriginX"].dtype.kind == "f"
    df_pos, tcol = rec.read_pos_csv(pos)
    assert tcol == "Time" and df_pos["Player0_PosX"].notna().all()


def test_diagnose_and_refine_readers(tmp_path: Path):
    eye = write_eye_csv(tmp_path / "eye.csv", fmt="legacy_time", decimal=".")
    pos = write_positions_csv(tmp_path / "pos.csv", fmt="legacy_timestamp", decimal=".")
    df, markers, dec, warn = diag.read_eye_csv(eye)
    assert warn == "OK" and len(markers) == 1 and len(df) > 1000
    dpos, tcol, warn2 = diag.read_pos_csv(pos)
    assert warn2 == "OK" and tcol == "Timestamp"
    assert ref.read_eye_raw(eye)["Time"].is_monotonic_increasing
    rpos, rtcol = ref.read_pos(pos)
    assert rtcol == "Timestamp" and len(rpos) == len(dpos)


def test_analyze_gaze_marker_from_source(tmp_path: Path):
    eye = write_eye_csv(tmp_path / "eye.csv", fmt="current", decimal=",")
    assert _extract_marker_time(eye) == pytest.approx(100.0)
