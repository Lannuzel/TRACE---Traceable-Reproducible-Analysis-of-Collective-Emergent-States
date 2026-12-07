"""Identifiants de groupes des indicateurs de Riedl (analyse_TCI/compute_team_indicators_rields.py)."""
from analyse_TCI import compute_team_indicators_rields as riedl
from common.constants import EXCLUDED_GROUPS


def test_session_suffix_is_kept():
    assert riedl.normalize_group_id("BIM065") == "bim065"
    assert riedl.normalize_group_id("65") == "bim065"
    assert riedl.normalize_group_id(" bim7 ") == "bim007"
    assert riedl.normalize_group_id("bim065_2") == "bim065_2"
    assert riedl.normalize_group_id("65_2") == "bim065_2"
    assert riedl.normalize_group_id("bim065_20261109") == "bim065"   # date d'export, pas une session
    assert riedl.normalize_group_id("sans numero") == "sans numero"


def test_only_the_excluded_session_is_excluded():
    # `bim065_2` est exclu, `bim065` est conservé : l'ancienne normalisation les confondait et
    # excluait les deux.
    excluded = {riedl.normalize_group_id(g) for g in EXCLUDED_GROUPS}
    assert riedl.normalize_group_id("bim065_2") in excluded
    assert riedl.normalize_group_id("bim065") not in excluded
    assert riedl.normalize_group_id("bim002") in excluded
