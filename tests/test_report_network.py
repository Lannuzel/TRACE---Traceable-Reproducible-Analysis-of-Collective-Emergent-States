"""Familles de variables du réseau de corrélations (rapport/v2/py/network.py, section 4.2)."""
import importlib.util
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

# Le paquet du rapport s'appelle `py`, comme un module qu'installe pytest : chargement par chemin.
_PATH = Path(__file__).resolve().parents[1] / "scripts" / "rapport" / "v2" / "py" / "network.py"
_spec = importlib.util.spec_from_file_location("report_network", _PATH)
network = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(network)
classify_variable = network.classify_variable


@pytest.mark.parametrize("name, family", [
    # l'ancien classement par sous-chaîne rangeait ces variables dans « questionnaire »
    ("audio_avg_speaking_turn_duration_s", "audio"),      # « spe » dans speaking
    ("audio_successful_interruption_ratio", "audio"),
    ("audio_backchannel_rate_per_min", "audio"),
    ("face_facial_synchrony", "face"),
    ("gaze_convergence_ratio", "gaze"),
    ("gaze_attention_coordination_idx", "gaze"),
    ("mutual_gaze_ratio", "gaze"),
    ("shared_obj_n_episodes", "gaze"),
    ("tms_credibility_idx", "high_level"),                # « cre » : composite HLF, pas le questionnaire
    ("tms_specialization_idx", "high_level"),
    ("tms_coordination_idx", "high_level"),
    ("affect_alignment_idx", "face"),
    # questionnaire : codes en mots entiers et libellés longs
    ("CRE", "questionnaire"), ("SPE", "questionnaire"), ("COR", "questionnaire"),
    ("SOC", "questionnaire"), ("TSK", "questionnaire"), ("COM", "questionnaire"),
    ("Cohesion_questionnaire_score", "questionnaire"),
    ("tms_credibilite", "questionnaire"),
    ("cohesion_sociale", "questionnaire"),
    # autres familles inchangées
    ("Score_perf_tsk", "performance"),
    ("c_score", "tci"), ("c_factor", "tci"), ("rme_mean", "tci"),
    ("skill_congruence_mean", "riedl"), ("effort_task_norm", "riedl"), ("strategy_norm", "riedl"),
    ("variable_inconnue", "other"),
])
def test_classify_variable(name, family):
    assert classify_variable(name) == family
