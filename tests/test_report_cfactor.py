"""Analyse de familiarité du rapport c-factor (rapport/v2/py/cfactor_population_report.py)."""
import subprocess
import sys
import textwrap
from pathlib import Path

V2_DIR = Path(__file__).resolve().parents[1] / "scripts" / "rapport" / "v2"

# Le paquet du rapport s'appelle `py`, comme un module qu'installe pytest : le code est exécuté
# dans un interpréteur séparé, lancé depuis rapport/v2.
SNIPPET = textwrap.dedent("""
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd
    from py.cfactor_population_report import _vr_rows_first

    perf = pd.DataFrame({
        "group_id": ["bim011", "bim011", "bim012", "bim013"],
        "modalite": ["PC", "VR", "VR", "PC"],
        "Score_perf_tsk": [10.0, 80.0, 60.0, 20.0],
    })
    kept = _vr_rows_first(perf).drop_duplicates(subset=["group_id"]).set_index("group_id")
    assert kept.loc["bim011", "Score_perf_tsk"] == 80.0, kept     # valait 10 (ligne PC, la première)
    assert kept.loc["bim012", "Score_perf_tsk"] == 60.0
    assert "bim013" not in kept.index                              # PC seulement : pas de score VR
    assert len(_vr_rows_first(perf.drop(columns="modalite"))) == 4  # modalité inconnue : inchangé
    print("ok")
""")


def test_vr_performance_is_selected_before_deduplication():
    result = subprocess.run([sys.executable, "-c", SNIPPET], cwd=V2_DIR, capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stdout + result.stderr
