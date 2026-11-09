from pathlib import Path

import pytest

from common.unity_csv import (
    choose_role_file,
    detect_decimal,
    marker_time_of_file,
    read_unity_csv,
    resolve_time_col,
)
from conftest import write_eye_csv, write_face_csv, write_positions_csv


@pytest.mark.parametrize("fmt", ["current", "legacy_time", "legacy_timestamp"])
@pytest.mark.parametrize("decimal", [".", ","])
def test_eye_csv_all_formats(tmp_path: Path, fmt: str, decimal: str):
    path = write_eye_csv(tmp_path / "eye.csv", fmt=fmt, decimal=decimal)
    parsed = read_unity_csv(path)
    assert parsed.time_col == ("Timestamp" if fmt == "legacy_timestamp" else "Time")
    assert parsed.has_end
    assert parsed.decimal == decimal
    assert parsed.marker_time == pytest.approx(100.0)
    df = parsed.df
    for col in ("RayOriginX", "HitPointZ"):
        assert df[col].dtype.kind == "f", col
    assert df["ObjectHit"].dtype == object
    assert set(df["ObjectHit"].unique()) <= {"Table", "Chair", "Wall", ""}
    # la ligne MARKER n'est pas dans les données
    assert not (df["ObjectHit"].str.upper() == "MARKER").any()
    assert df[parsed.time_col].is_monotonic_increasing
    if fmt == "current":
        assert parsed.has_nettime
        assert parsed.marker_nettime == pytest.approx(600.0)
        assert df["Utc"].str.startswith("2026-").all()
    else:
        assert not parsed.has_nettime


def test_face_header_time_and_drop_aux(tmp_path: Path):
    path = write_face_csv(tmp_path / "face.csv", fmt="current", decimal=",")
    parsed = read_unity_csv(path, time_col="Timestamp", drop_aux_time=True)
    assert parsed.time_col == "Time"
    assert "NetTime" not in parsed.df.columns and "Utc" not in parsed.df.columns
    assert parsed.df["CheekRaiserL"].between(0, 1).all()


def test_positions_na_becomes_nan(tmp_path: Path):
    path = write_positions_csv(tmp_path / "pos.csv", missing_other=True)
    parsed = read_unity_csv(path)
    assert parsed.df["Lecteur_PosX"].isna().all()
    assert parsed.df["Player0_PosY"].notna().all()


def test_marker_time_of_file_fast(tmp_path: Path):
    path = write_eye_csv(tmp_path / "eye.csv", decimal=",")
    assert marker_time_of_file(path) == pytest.approx(100.0)
    assert marker_time_of_file(tmp_path / "absent.csv") is None


def test_no_marker_and_no_end(tmp_path: Path):
    path = write_eye_csv(tmp_path / "eye.csv", marker_t=10_000.0, with_end=False)
    parsed = read_unity_csv(path)
    assert parsed.marker_time is None and not parsed.has_end
    assert len(parsed.df) > 100


def test_missing_time_column(tmp_path: Path):
    path = tmp_path / "bad.csv"
    path.write_text("A;B\n1;2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_unity_csv(path)


def test_detect_decimal_ignores_dates_and_text():
    assert detect_decimal(["12,5", "2026-11-09T10:00:00.000Z", "Table"]) == ","
    assert detect_decimal(["2026-11-09T10:00:00.000Z", "Table"]) is None
    assert detect_decimal(["3.14", "x"]) == "."


def test_resolve_time_col():
    assert resolve_time_col(["Time ", "X"], "Timestamp") == "Time"
    assert resolve_time_col(["Timestamp", "X"], "Time") == "Timestamp"
    assert resolve_time_col(["Foo"], "Time") is None


def test_choose_role_file_prefers_merged_then_latest(tmp_path: Path):
    (tmp_path / "2026-01-01_10-00-00_EyeTrackingData.csv").write_text("Time\n", encoding="utf-8")
    (tmp_path / "2026-01-02_10-00-00_EyeTrackingData.csv").write_text("Time\n", encoding="utf-8")
    (tmp_path / "2026-01-03_10-00-00_EyeTrackingData_old.csv").write_text("Time\n", encoding="utf-8")
    chosen = choose_role_file(tmp_path, "*EyeTrackingData*.csv")
    assert chosen.name.startswith("2026-01-02")
    (tmp_path / "merged_EyeTrackingData.csv").write_text("Time\n", encoding="utf-8")
    assert choose_role_file(tmp_path, "*EyeTrackingData*.csv", merged_name="merged_EyeTrackingData.csv").name == "merged_EyeTrackingData.csv"
