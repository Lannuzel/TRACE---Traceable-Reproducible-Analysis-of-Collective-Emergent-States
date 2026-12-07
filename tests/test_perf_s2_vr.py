"""Consignes du scénario 2 en VR (evaluation_performance_scenario/S2/VR/eval_consignes_s2.py)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from evaluation_performance_scenario.S2.VR import eval_consignes_s2 as s2vr
from evaluation_performance_scenario.S2.VR import performance_eval as perf


@pytest.mark.parametrize("name, host, shape", [
    ("1_CylinderMurV2", "MUR", "CIRCULAIRE"),
    ("8_SquareHoleWallV2", "MUR", "RECTANGULAIRE"),
    ("10_CylinderSolV2", "SOL", "CIRCULAIRE"),
    ("15_SquareHoleFloorV2", "SOL", "RECTANGULAIRE"),
    ("CylinderMurV2(Clone)", "MUR", "CIRCULAIRE"),
    ("SquareHoleFloorV2(Clone)", "SOL", "RECTANGULAIRE"),
    ("Chair(Clone)", "UNK", "UNK"),
])
def test_host_and_shape_are_read_from_prefab_names(name, host, shape):
    # Avant : hôte toujours « UNK » (expression à frontières de mot), donc règle R3 toujours vraie.
    assert s2vr.parse_host_shape(name) == (host, shape)

# --- performance_eval.py : lecture des bilans et appariement -------------------------------------------

SOLUTION = Path(perf.__file__).resolve().parents[2] / "corrections" / "VR_S2.csv"


def _solution_rows() -> pd.DataFrame:
    sol = perf._normalize_cols(perf._read_table(str(SOLUTION)))
    sol.columns = [c.strip() for c in sol.columns]
    for c in ("position.x", "position.y", "position.z", "scaleX", "scaleY", "scaleZ"):
        sol[c] = perf._to_float_series(sol[c])
    return sol.dropna(subset=["position.x"]).reset_index(drop=True)


def _clone_name(solution_name: str) -> str:
    """"1_CylinderMurV2" (solution) -> "CylinderMurV2(Clone)" (objet instancié par l'application)."""
    return str(solution_name).strip().split("_", 1)[-1] + "(Clone)"


def _write_participant(path: Path, rows: pd.DataFrame, fmt: str, decimal: str = ",") -> Path:
    """Bilan participant reprenant les positions données, au format ancien (libre) ou nouveau (CSV)."""
    def num(v, digits=3):
        s = f"{v:.{digits}f}"
        return s.replace(".", ",") if (fmt == "old" and decimal == ",") else s
    if fmt == "old":
        t_end = "1660,5" if decimal == "," else "1660.5"
        lines = ["Time; ID ; Position", "", "1000;MARKER", "Task Status , Succeed", "",
                 "time,name,tag, position.x , position.y, position.z, rotation.x ,rotation.y ,rotation.z, rotation.w , scaleX ,scaleY, scaleZ"]
        for _, r in rows.iterrows():
            vals = [r["position.x"], r["position.y"], r["position.z"], 0, 0, 0, 1, r["scaleX"], r["scaleY"], r["scaleZ"]]
            lines.append(", ".join([t_end, _clone_name(r["name"]), "Untagged"] + [num(v) for v in vals]))
    else:
        lines = ["Time;NetTime;Utc;Name;Tag;X;Y;Z;RotX;RotY;RotZ;RotW;ScaleX;ScaleY;ScaleZ",
                 "1000.0000;1500.000;2026-11-09T10:16:40.000Z;MARKER", "Task Status , Succeed"]
        for _, r in rows.iterrows():
            vals = [r["position.x"], r["position.y"], r["position.z"], 0, 0, 0, 1, r["scaleX"], r["scaleY"], r["scaleZ"]]
            lines.append(";".join(["1660.5000", "2160.500", "2026-11-09T10:27:40.500Z", _clone_name(r["name"]), "Untagged"]
                                  + [num(v) for v in vals]))
    path.write_text("\n".join(lines) + "\nEND", encoding="utf-8")
    return path


@pytest.mark.parametrize("fmt, decimal", [("old", ","), ("old", "."), ("new", ".")])
def test_perfect_placement_is_read_in_every_format(tmp_path: Path, fmt: str, decimal: str):
    sol = _solution_rows()
    part = _write_participant(tmp_path / "x_ReservationPositionData.csv", sol, fmt, decimal)
    report, summary, *_ = perf.compute_performance(str(SOLUTION), str(part))
    assert summary["n_expected"] == summary["n_placed"] == summary["n_matched"] == len(sol) == 16
    assert summary["n_within_tolerance"] == 16
    assert summary["sum_distance_m"] == pytest.approx(0.0, abs=0.02)
    # Durée de tâche comptée du MARKER (660,5 s), et non depuis le lancement de l'application (1660,5 s).
    assert summary["duration_s"] == pytest.approx(660.5) and summary["duration_origin"] == "marker"
    assert summary["task_status"] == "Succeed"


def test_matching_is_3d_height_errors_count(tmp_path: Path):
    sol = _solution_rows()
    moved = sol.copy()
    moved["position.y"] = moved["position.y"] + 0.3          # tout est posé 30 cm trop haut
    part = _write_participant(tmp_path / "x_ReservationPositionData.csv", moved, "new")
    _, summary_3d, *_ = perf.compute_performance(str(SOLUTION), str(part))
    _, summary_2d, *_ = perf.compute_performance(str(SOLUTION), str(part), axes=("position.x", "position.z"))
    assert summary_3d["sum_distance_m"] == pytest.approx(0.3 * 16, abs=0.05)
    assert summary_3d["n_within_tolerance"] == 0
    assert summary_2d["sum_distance_m"] == pytest.approx(0.0, abs=0.02)   # l'ancien appariement en plan ne voyait rien


def test_unreadable_bilan_is_an_error_and_empty_bilan_is_zero_placement(tmp_path: Path):
    empty = tmp_path / "e_ReservationPositionData.csv"
    empty.write_text("Time; ID ; Position\n\n1000;MARKER\nTask Status , TimeOut\n\nEND", encoding="utf-8")
    _, summary, *_ = perf.compute_performance(str(SOLUTION), str(empty))
    assert summary["n_placed"] == 0 and summary["n_matched"] == 0 and summary["task_status"] == "TimeOut"

    bad = tmp_path / "b_ReservationPositionData.csv"
    bad.write_text("Time; ID ; Position\n1000;MARKER\n1660 Cylinder 5 2 3\nEND", encoding="utf-8")
    with pytest.raises(ValueError, match="illisibles"):
        perf.compute_performance(str(SOLUTION), str(bad))

# --- eval_consignes_s2.py : même lecteur de bilans -----------------------------------------------------

def _run_consignes(tmp_path: Path, participant: Path, monkeypatch) -> dict:
    out_json = tmp_path / "consignes_report.json"
    monkeypatch.setattr("sys.argv", ["eval_consignes_s2.py", "--participant", str(participant), "--solution", str(SOLUTION),
                                     "--out_json", str(out_json), "--out_csv", str(tmp_path / "diag.csv")])
    s2vr.main()
    return json.loads(out_json.read_text(encoding="utf-8"))


@pytest.mark.parametrize("fmt, decimal", [("old", ","), ("old", "."), ("new", ".")])
def test_consignes_all_satisfied_for_the_solution_itself(tmp_path: Path, monkeypatch, fmt: str, decimal: str):
    part = _write_participant(tmp_path / "x_ReservationPositionData.csv", _solution_rows(), fmt, decimal)
    report = _run_consignes(tmp_path, part, monkeypatch)
    assert report["counts"] == {"n_expected": 16, "n_participant": 16, "n_present": 16, "n_extra": 0}
    assert all(report["rules"].values())
    assert report["M1_rule_conformity_score_0_100"] == pytest.approx(100.0)


def test_consignes_detect_wrong_host(tmp_path: Path, monkeypatch):
    rows = _solution_rows()
    rows.loc[0, "name"] = "1_CylinderSolV2"        # une réservation de sol posée à l'emplacement d'une réservation de mur
    part = _write_participant(tmp_path / "x_ReservationPositionData.csv", rows, "new")
    report = _run_consignes(tmp_path, part, monkeypatch)
    assert report["rules"]["R3_host_type_SOL_vs_MUR"] is False      # toujours vraie avant la correction de l'hôte
    assert report["constraints"]["details"]["host_ok"] == 15
