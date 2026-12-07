"""Scénario 1 (chaises / tables) : lecture des bilans par les évaluateurs de performance et de consignes."""
from pathlib import Path

import pandas as pd
import pytest

from evaluation_performance_scenario.S1 import performance_eval_unified as perf
from evaluation_performance_scenario.S1.VR import eval_consignes_align as cons

SOLUTION = Path(perf.__file__).resolve().parents[1] / "corrections" / "VR_S1.xlsx"


def _solution() -> pd.DataFrame:
    return perf._normalize_cols(pd.read_excel(SOLUTION))


def _write_participant(path: Path, sol: pd.DataFrame, fmt: str, decimal: str = ",") -> Path:
    """Bilan de chaises aux positions de la solution : formats "paren" (1re génération), "old", "new"."""
    def num(v, digits=3):
        s = f"{v:.{digits}f}"
        return s.replace(".", ",") if decimal == "," else s
    t_end = "1660,5" if decimal == "," else "1660.5"
    lines = ["Time; ID ; Position", "", "1000;MARKER", "Task Status , Succeed", ""]
    if fmt == "paren":
        for _, r in sol.iterrows():
            lines.append(f"{t_end}, TablePref(Clone), ({r['PositionX']:.2f}, {r['PositionY']:.2f}, {r['PositionZ']:.2f})")
    elif fmt == "old":
        lines.append("time, name, position.x, position.y, position.z, rotation.y")
        for _, r in sol.iterrows():
            lines.append(", ".join([t_end, "TablePref(Clone)", num(r["PositionX"]), num(r["PositionY"]),
                                    num(r["PositionZ"]), num(90.0, 1)]))
    else:
        lines = ["Time;NetTime;Utc;Name;X;Y;Z;RotY", "1000.0000;1500.000;2026-11-09T10:16:40.000Z;MARKER",
                 "Task Status , Succeed"]
        for _, r in sol.iterrows():
            lines.append(";".join(["1660.5000", "2160.500", "2026-11-09T10:27:40.500Z", "TablePref(Clone)",
                                   f"{r['PositionX']:.3f}", f"{r['PositionY']:.3f}", f"{r['PositionZ']:.3f}", "90.0"]))
    path.write_text("\n".join(lines) + "\nEND", encoding="utf-8")
    return path


FORMATS = [("paren", "."), ("old", ","), ("old", "."), ("new", ".")]


@pytest.mark.parametrize("fmt, decimal", FORMATS)
def test_s1_performance_reads_every_bilan_generation(tmp_path: Path, fmt: str, decimal: str):
    sol = _solution()
    part = _write_participant(tmp_path / "x_ChairePositionData.csv", sol, fmt, decimal)
    report, summary, *_ = perf.compute_performance_unified(str(SOLUTION), str(part))
    assert summary["n_expected"] == summary["n_placed"] == summary["n_matched"] == len(sol)
    assert summary["n_within_tolerance"] == len(sol)
    assert summary["sum_distance_m"] == pytest.approx(0.0, abs=0.1)
    assert summary["duration_s"] == pytest.approx(660.5) and summary["duration_origin"] == "marker"
    assert summary["task_status"] == "Succeed"


@pytest.mark.parametrize("fmt, decimal", FORMATS)
def test_s1_consignes_load_points_from_every_bilan_generation(tmp_path: Path, fmt: str, decimal: str):
    sol = _solution()
    part = _write_participant(tmp_path / "x_ChairePositionData.csv", sol, fmt, decimal)
    pts = cons.load_points(str(part))
    assert len(pts) == len(sol)
    assert sorted(pts["PositionX"].round(2)) == pytest.approx(sorted(sol["PositionX"].round(2)), abs=0.01)
    assert sorted(pts["PositionZ"].round(2)) == pytest.approx(sorted(sol["PositionZ"].round(2)), abs=0.01)


def test_s1_unreadable_or_empty_bilan_is_an_error(tmp_path: Path):
    bad = tmp_path / "b_ChairePositionData.csv"
    bad.write_text("Time; ID ; Position\n1000;MARKER\n1660 Table 3 0 2\nEND", encoding="utf-8")
    with pytest.raises(ValueError):
        perf.compute_performance_unified(str(SOLUTION), str(bad))
    with pytest.raises(ValueError):
        cons.load_points(str(bad))
