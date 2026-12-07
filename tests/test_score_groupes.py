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

def test_excluded_groups_are_not_scored(tmp_path, monkeypatch, capsys):
    root = tmp_path / "performance_VR" / "S1"
    for name in ("bim011", "bim065", "bim065_2", "bim002"):
        _group(root, name)
    assert [p.name for p in sg.iter_group_dirs(root)] == ["bim002", "bim011", "bim065", "bim065_2"]
    assert [p.name for p in sg.iter_group_dirs(root, {"bim002", "bim065_2"})] == ["bim011", "bim065"]

    out = tmp_path / "recap.csv"
    monkeypatch.setattr("sys.argv", ["score_groupes.py", "--root", str(root), "--out", str(out)])
    sg.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    scored = [line.split(",")[2] for line in lines[1:]]
    assert scored == ["bim011", "bim065"]          # bim065 conservé, bim065_2 et bim002 exclus
    assert "bim002" in capsys.readouterr().out      # l'exclusion est annoncée, pas silencieuse

    monkeypatch.setattr("sys.argv", ["score_groupes.py", "--root", str(root), "--out", str(out), "--include-excluded"])
    sg.main()
    assert len(out.read_text(encoding="utf-8").splitlines()) == 5

def test_m2_counts_only_placements_within_tolerance():
    # 16 objets posés pour 16 attendus, tous appariés, mais 4 seulement au bon endroit.
    legacy = sg.score_simple_plus(4, 5, 16, 16, 16, 12.0, 600.0)
    fixed = sg.score_simple_plus(4, 5, 16, 16, 16, 12.0, 600.0, n_within_tolerance=4)
    assert legacy[1] == pytest.approx(100.0)        # ancien calcul : ne dépend que des effectifs
    assert fixed[1] == pytest.approx(25.0)          # F1 avec 4 corrects, 12 faux positifs, 12 manquants
    assert fixed[2] == legacy[2]                    # M3 inchangé (erreur moyenne sur toutes les paires)
    assert fixed[4] == legacy[4]                    # score final inchangé tant que le poids de M2 est nul
    assert sg.score_simple_plus(4, 5, 16, 16, 16, 0.5, 600.0, n_within_tolerance=16)[1] == pytest.approx(100.0)
