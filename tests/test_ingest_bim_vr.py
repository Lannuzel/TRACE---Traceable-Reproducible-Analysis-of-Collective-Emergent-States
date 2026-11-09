import json
from pathlib import Path


import ingest_bim_vr as ingest
from common.io_utils import find_groups, is_vr_group
from common.metadata import extract_all_metadata


def test_normalize_role_and_scenario():
    assert ingest.normalize_role("Modélisateur") == "modelisateur"
    assert ingest.normalize_role("LECTEUR ") == "lecteur"
    assert ingest.scenario_of_scene("Exp1_V3") == "S1"
    assert ingest.scenario_of_scene("Exp2-V1-09-06-2025_EXP2_User") == "S2"
    assert ingest.scenario_of_scene("Exp3-V0.2-10-02-26") == "S3"
    assert ingest.scenario_of_scene("Tutorial") is None


def test_ingest_receiver_tree_builds_trace_layout(receiver_tree: Path, tmp_path: Path):
    dest = tmp_path / "data"
    rc = ingest.main(["--source", str(receiver_tree), "--dest", str(dest), "--timepoint", "T1_TEST", "--group", "bim042"])
    assert rc == 0
    group_dir = dest / "T1_TEST" / "VR" / "S1" / "bim042"
    assert is_vr_group(group_dir)
    assert find_groups(dest) == [group_dir]
    assert extract_all_metadata(group_dir / "lecteur") == ("VR", "S1", "T1")
    for role in ("lecteur", "calculateur", "modelisateur"):
        names = {p.name[20:] for p in (group_dir / role).iterdir()}  # sans le préfixe horodaté
        assert {"EyeTrackingData.csv", "FaceTrackingData.csv", "UsersPositions.csv", "Audio.wav",
                "ChairePositionData.csv", "Session.json"} <= names
    manifest = json.loads((group_dir / "ingest_manifest.json").read_text(encoding="utf-8"))
    assert manifest["roles"] == ["calculateur", "lecteur", "modelisateur"] and manifest["missing_roles"] == []


def test_ingest_dry_run_writes_nothing(receiver_tree: Path, tmp_path: Path):
    dest = tmp_path / "data"
    rc = ingest.main(["--source", str(receiver_tree), "--dest", str(dest), "--timepoint", "T1", "--group", "bim001", "--dry-run"])
    assert rc == 0 and not dest.exists()


def test_ingest_requires_group_id(receiver_tree: Path, tmp_path: Path):
    rc = ingest.main(["--source", str(receiver_tree), "--dest", str(tmp_path / "d"), "--timepoint", "T1"])
    assert rc == 1


def test_ingest_missing_role_is_reported(receiver_tree: Path, tmp_path: Path):
    # retire le casque du Calculateur
    for p in receiver_tree.rglob("Calculateur_*"):
        for f in p.iterdir():
            f.unlink()
        p.rmdir()
    rc = ingest.main(["--source", str(receiver_tree), "--dest", str(tmp_path / "d"), "--timepoint", "T1", "--group", "bim001"])
    assert rc == 0  # rôle manquant signalé mais ingestion des autres casques effectuée
    group_dir = tmp_path / "d" / "T1" / "VR" / "S1" / "bim001"
    assert not (group_dir / "calculateur").exists()
    manifest = json.loads((group_dir / "ingest_manifest.json").read_text(encoding="utf-8"))
    assert manifest["missing_roles"] == ["calculateur"]
