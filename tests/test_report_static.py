"""Contrôles statiques du rapport et des statistiques (modules trop lourds pour être importés ici)."""
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
STAT_DIRS = ["rapport", "sem", "analyse_TCI", "analyse_performance", "analyse_questionnaire",
             "visualisation_sociale"]


def test_no_undefined_name_in_report_modules():
    # Un nom indéfini dans un `try/except Exception` passe inaperçu à l'exécution : le cache bayésien
    # de la section 3.1.5 n'était jamais relu (`_read_csv` n'existait pas).
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--isolated", "--select", "F821,F823",
         "--output-format", "concise", *[str(SCRIPTS / d) for d in STAT_DIRS]],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
