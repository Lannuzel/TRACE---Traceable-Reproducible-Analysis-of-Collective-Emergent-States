"""Les indices comportementaux lisent leurs entrées sous le `results_dir` du rapport principal."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

# Le paquet du rapport s'appelle `py`, comme un module qu'installe pytest : chargement par chemin.
_PATH = Path(__file__).resolve().parents[1] / "scripts" / "rapport" / "v2" / "py" / "behavioral_indices_build.py"
_spec = importlib.util.spec_from_file_location("behavioral_indices_build", _PATH)
build = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = build          # requis par @dataclass à l'import
_spec.loader.exec_module(build)


def _write_questionnaire(results_dir: Path) -> None:
    path = results_dir / "questionnaire" / "analyse" / "scores_dimension_par_participant.csv"
    path.parent.mkdir(parents=True)
    pd.DataFrame({
        "Groupe": ["bim011", "bim011"], "Session": ["T1", "T1"], "Scenario": ["S1", "S1"],
        "Modalite": ["VR", "VR"], "dimension": ["CRE", "SPE"], "score": [4.0, 3.0],
    }).to_csv(path, index=False)


def test_inputs_are_read_under_the_given_results_dir(tmp_path):
    # Avant : `<dépôt>/results` en dur, quel que soit le --results-dir du rapport principal.
    _write_questionnaire(tmp_path)
    log = build.RunLogger([])
    scores = build._load_questionnaire_group_scores(log, tmp_path)
    assert scores.loc[0, "group_id"] == "bim011" and scores.loc[0, "CRE"] == 4.0

    with pytest.raises(FileNotFoundError) as err:
        build.build_master_dataset(log, results_dir=tmp_path)
    missing = Path(str(err.value))
    assert tmp_path in missing.parents          # fichier suivant cherché au même endroit
    assert missing.name == "recap_scores_all.csv"
