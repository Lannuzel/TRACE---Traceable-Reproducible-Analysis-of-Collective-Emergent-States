"""Lecteur unique des bilans de fin de tâche (common/unity_bilan.py) : ancien et nouveau format."""
from pathlib import Path

import pytest

from common.unity_bilan import read_unity_bilan
from conftest import (CHAIRS, EQUIPMENTS, RESERVATIONS, write_bilan_csv, write_calepinage_bilan,
                      write_chair_bilan, write_reservation_bilan)


@pytest.mark.parametrize("decimal", [",", "."])
def test_chair_bilan_old_format_both_cultures(tmp_path: Path, decimal: str):
    b = read_unity_bilan(write_chair_bilan(tmp_path / "2026-11-09_10-00-00_ChairePositionData.csv", decimal=decimal))
    assert (b.kind, b.fmt, b.task_status, b.ended) == ("chair", "freeform", "Succeed", True)
    assert b.marker_time == 100.0
    assert b.duration_s == pytest.approx(60.5)          # du MARKER à la fin, pas depuis le lancement
    assert list(b.final["Name"]) == [c[0] for c in CHAIRS]
    assert b.final.loc[0, ["X", "Y", "Z", "RotY"]].tolist() == pytest.approx([3.37, 0.0, 2.42, 90.0])
    assert b.final.loc[2, "X"] == pytest.approx(-0.33)


@pytest.mark.parametrize("decimal", [",", "."])
@pytest.mark.parametrize("with_tag", [True, False])
def test_reservation_bilan_old_format(tmp_path: Path, decimal: str, with_tag: bool):
    path = write_reservation_bilan(tmp_path / "x_ReservationPositionData.csv", decimal=decimal, with_tag=with_tag)
    b = read_unity_bilan(path)
    assert b.kind == "reservation" and len(b.final) == len(RESERVATIONS)
    row = b.final.iloc[0]
    assert row["Name"] == "CylinderMurV2(Clone)"
    assert ("Tag" in b.df.columns) == with_tag
    assert [row["X"], row["Y"], row["Z"]] == pytest.approx([5.1, 2.83, 3.81])
    assert [row["RotX"], row["RotW"]] == pytest.approx([-0.5, 0.5])
    assert [row["ScaleX"], row["ScaleY"], row["ScaleZ"]] == pytest.approx([0.32, 0.2, 0.32])


@pytest.mark.parametrize("decimal", [",", "."])
def test_calepinage_bilan_old_format(tmp_path: Path, decimal: str):
    b = read_unity_bilan(write_calepinage_bilan(tmp_path / "x_CalepinagePositionData.csv", decimal=decimal))
    assert b.kind == "calepinage" and len(b.final) == len(EQUIPMENTS)
    row = b.final.iloc[1]
    assert (row["Name"], row["Type"]) == ("Bouche2(Clone)", "Bouche")     # « (Clone) » intact
    assert [row["X"], row["Y"], row["Z"], row["TauxBrassage"]] == pytest.approx([-2.5, 2.4, 1.25, 0.75])


@pytest.mark.parametrize("kind, n, extra", [("chair", len(CHAIRS), "RotY"), ("reservation", len(RESERVATIONS), "ScaleZ"),
                                            ("calepinage", len(EQUIPMENTS), "TauxBrassage")])
def test_bilan_new_csv_format(tmp_path: Path, kind: str, n: int, extra: str):
    b = read_unity_bilan(write_bilan_csv(tmp_path / "bilan.csv", kind))     # nom neutre : type lu dans l'en-tête
    assert (b.kind, b.fmt, b.task_status, b.ended) == (kind, "csv", "Succeed", True)
    assert len(b.final) == n and extra in b.df.columns
    assert b.marker_time == pytest.approx(100.0) and b.duration_s == pytest.approx(60.5)
    assert b.final["X"].dtype.kind == "f" and b.final["Name"].iloc[0].endswith("(Clone)")


def test_old_and_new_formats_agree(tmp_path: Path):
    old = read_unity_bilan(write_reservation_bilan(tmp_path / "a_ReservationPositionData.csv", decimal=","))
    new = read_unity_bilan(write_bilan_csv(tmp_path / "b_ReservationPositionData.csv", "reservation"))
    cols = ["Name", "Tag", "X", "Y", "Z", "RotX", "RotY", "RotZ", "RotW", "ScaleX", "ScaleY", "ScaleZ"]
    assert old.final[cols].to_dict("records") == new.final[cols].to_dict("records")


def test_first_generation_chair_lines_and_last_snapshot(tmp_path: Path):
    path = tmp_path / "old_ChairePositionData.csv"
    path.write_text("Time; ID ; Position\n\n1200,5;MARKER\n"
                    "2000,1, TablePref(Clone), (1.00, 0.00, 1.00)\n"
                    "2283,4, TablePref(Clone), (3.99, 0.00, 2.32)\n2283,4,Chair(Clone), (-1.50, 0.00, 0.25)\nEND",
                    encoding="utf-8")
    b = read_unity_bilan(path)
    assert len(b.df) == 3 and len(b.final) == 2                 # seul le dernier relevé est l'état final
    assert b.final["Name"].tolist() == ["TablePref(Clone)", "Chair(Clone)"]
    assert b.final.loc[1, ["X", "Y", "Z"]].tolist() == pytest.approx([-1.5, 0.0, 0.25])
    assert b.duration_s == pytest.approx(1082.9)


def test_empty_task_is_zero_objects_but_garbage_is_an_error(tmp_path: Path):
    empty = tmp_path / "e_ChairePositionData.csv"
    empty.write_text("Time; ID ; Position\n\n100;MARKER\nTask Status , TimeOut\n\n"
                     "time, name, position.x, position.y, position.z, rotation.y\nEND", encoding="utf-8")
    b = read_unity_bilan(empty)
    assert b.df.empty and b.final.empty and b.task_status == "TimeOut" and b.duration_s is None

    garbage = tmp_path / "g_ChairePositionData.csv"
    garbage.write_text("Time; ID ; Position\n100;MARKER\n160 Chair0 3 0 2\n161 Chair1 1 0 0\nEND", encoding="utf-8")
    with pytest.raises(ValueError, match="illisibles"):
        read_unity_bilan(garbage)
