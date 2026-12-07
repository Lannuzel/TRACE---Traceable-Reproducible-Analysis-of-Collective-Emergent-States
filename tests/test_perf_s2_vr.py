"""Consignes du scénario 2 en VR (evaluation_performance_scenario/S2/VR/eval_consignes_s2.py)."""
import pytest

from evaluation_performance_scenario.S2.VR import eval_consignes_s2 as s2vr


@pytest.mark.parametrize("name, host, shape", [
    ("1_CylinderMurV2", "MUR", "CIRCULAIRE"),
    ("8_SquareHoleWallV2", "MUR", "RECTANGULAIRE"),
    ("10_CylinderSolV2", "SOL", "CIRCULAIRE"),
    ("15_SquareHoleFloorV2", "SOL", "RECTANGULAIRE"),
    ("CylinderMurV2(Clone)", "MUR", "CIRCULAIRE"),
    ("SquareHoleFloorV2(Clone)", "SOL", "RECTANGULAIRE"),
    ("Chair(Clone)", "UNK", "UNK"),
])
def test_host_and_shape_are_read_from_prefab_names(name, host, shape):
    # Avant : hôte toujours « UNK » (expression à frontières de mot), donc règle R3 toujours vraie.
    assert s2vr.parse_host_shape(name) == (host, shape)
