"""Contrôles statiques du rapport et des statistiques (modules trop lourds pour être importés ici)."""
import re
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


def test_no_seed_from_builtin_hash():
    # `hash("texte")` change à chaque lancement de Python (PYTHONHASHSEED) : une graine qui en dérive
    # rend les bootstraps non reproductibles (sem/pls_sem_vr.py, effet de la dispersion par dimension).
    builtin_hash = re.compile(r"(?<![\w.])hash\(")
    offenders = [
        f"{path.relative_to(SCRIPTS).as_posix()}:{number}"
        for path in SCRIPTS.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
        if builtin_hash.search(line.split("#")[0])
    ]
    assert offenders == []
