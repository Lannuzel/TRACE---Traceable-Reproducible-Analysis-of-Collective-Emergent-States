"""Format long du questionnaire (analyse_questionnaire/py/scenario_modalite.py)."""
import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from analyse_questionnaire.py import scenario_modalite as sm  # noqa: E402
from analyse_questionnaire.py.io_read import read_survey  # noqa: E402

RAW = (
    "ID de la réponse;Session;Modalité;Scénario;Groupe;G3Q00008;G1Q00001[COR01];G1Q00001[CRE01]\n"
    "412;T1;VR;S1;bim011;Lecteur;7;5\n"
    "598;T1;VR;S1;bim011;Calculateur;6;4\n"
    "731;T2;PC;S2;bim011_2;Lecteur;3;8\n"
)


def test_participant_is_the_survey_id_not_the_row_rank(tmp_path):
    path = tmp_path / "questionnaire.csv"
    path.write_text(RAW, encoding="utf-8")
    long = sm._build_long(read_survey(path))
    # valait {"0", "1", "2"} : `read_survey` renomme la colonne, que `_build_long` ne retrouvait plus
    assert set(long["Participant"]) == {"412", "598", "731"}
    assert set(long.loc[long["Participant"] == "731", "Groupe"]) == {"bim011_2"}
    scores = sm._compute_scores(long)
    assert len(scores) == 6 and scores["score"].notna().all()


def test_participant_falls_back_to_original_column_then_index():
    raw = pd.DataFrame({"ID de la réponse": [41, 42], "Groupe": ["bim011", "bim011"],
                        "G1Q00001[COR01]": [7, 6]}, index=[10, 20])
    assert set(sm._build_long(raw)["Participant"]) == {"41", "42"}
    assert set(sm._build_long(raw.drop(columns="ID de la réponse"))["Participant"]) == {"10", "20"}


def test_scores_survive_a_missing_metadata_column(tmp_path):
    # Sans colonne de rôle (G3Q00008), `Role` est vide : le groupby écartait alors toutes les lignes
    # et le tableau des scores sortait vide, sans erreur.
    path = tmp_path / "questionnaire.csv"
    lines = [";".join(part for i, part in enumerate(line.split(";")) if i != 5) for line in RAW.splitlines()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    scores = sm._compute_scores(sm._build_long(read_survey(path)))
    assert len(scores) == 6 and scores["Role"].isna().all()
    assert sorted(scores.loc[scores["Participant"] == "412", "score"]) == [5.0, 7.0]
