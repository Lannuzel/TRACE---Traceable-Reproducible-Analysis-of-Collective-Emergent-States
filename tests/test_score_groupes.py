"""Agrégation des scores de performance (evaluation_performance_scenario/score_groupes.py)."""
import json

import pytest

from common.constants import PERF_WEIGHTS
from evaluation_performance_scenario import score_groupes as sg


def _group(root, name, *, duration=600.0, n_rules=(4, 5)):
    gdir = root / name
    (gdir / "consigne").mkdir(parents=True)
    (gdir / "performance").mkdir()
    (gdir / "consigne" / "consignes_report.json").write_text(
        json.dumps({"n_rules_passed": n_rules[0], "n_rules_total": n_rules[1]}), encoding="utf-8")
    (gdir / "performance" / "performance_summary.json").write_text(
        json.dumps({"n_expected": 16, "n_placed": 16, "n_matched": 16, "sum_distance_m": 3.2,
                    "duration_s": duration}), encoding="utf-8")
    return gdir


def test_unknown_duration_gives_undefined_m4_not_zero(tmp_path, monkeypatch):
    M1, M2, M3, M4, final = sg.score_simple_plus(4, 5, 16, 16, 16, 3.2, duration_s=None)
    assert M4 is None
    assert final == pytest.approx(PERF_WEIGHTS["M1_consignes"] * M1 + PERF_WEIGHTS["M3_precision"] * M3)

    row = sg.score_one_group(_group(tmp_path, "bim011", duration=None), tol_m=0.8, tref_s=1500.0)
    assert row["M4_temps_%"] == "" and row["duration_s"] == ""
    assert row["Score_perf_tsk"] != ""

    # Si le temps comptait dans le score, une durée inconnue rendrait le score indéfini, pas plus bas.
    monkeypatch.setitem(PERF_WEIGHTS, "M4_temps", 0.10)
    assert sg.score_simple_plus(4, 5, 16, 16, 16, 3.2, duration_s=None)[4] is None
    assert sg.score_simple_plus(4, 5, 16, 16, 16, 3.2, duration_s=750.0)[3] == pytest.approx(50.0)
