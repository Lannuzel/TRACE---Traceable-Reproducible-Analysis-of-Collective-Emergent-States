"""Ingestion des exports POGS (scripts/ingest_pogs.py) vers <data>/data_TCI/<groupe>/."""
import zipfile

import pytest

import ingest_pogs
from analyse_TCI import TCI

TASKSCORE = (
    "Export POGS\n"
    "StudyPrefix;SessionSuffix;SessionId;TaskName;SoloTask;TotalScore\n"
    "bim;012;41;Sudoku;false;12\n"
    "bim;012;41;Memory Grid;false;7\n"
)
EVENTLOG = "SessionId;SessionSuffix;EventType\n41;012;TASK_ATTRIBUTE\n"


def _session(tmp_path, zipped=True):
    source = tmp_path / "exports"
    source.mkdir()
    if zipped:
        with zipfile.ZipFile(source / "TaskScore_41.zip", "w") as zf:
            zf.writestr("TaskScore_41.csv", TASKSCORE)
        with zipfile.ZipFile(source / "Event_Log_Session_41.zip", "w") as zf:
            zf.writestr("EventLog_41.csv", EVENTLOG)
        with zipfile.ZipFile(source / "TaskSnapshot_41.zip", "w") as zf:
            zf.writestr("snapshot_1.csv", "a;b\n1;2\n")
    else:
        (source / "TaskScore_41.csv").write_text(TASKSCORE, encoding="utf-8")
        (source / "EventLog_41.csv").write_text(EVENTLOG, encoding="utf-8")
    (source / "notes.txt").write_text("hors export", encoding="utf-8")
    return source


@pytest.mark.parametrize("zipped", [True, False])
def test_session_is_filed_where_tci_reads_it(tmp_path, zipped):
    dest = tmp_path / "data"
    report = ingest_pogs.ingest(_session(tmp_path, zipped), dest, "BIM012")
    target = dest / "data_TCI" / "bim012"
    assert report["target"] == target and report["warnings"] == []
    assert not list(target.rglob("notes.txt"))
    if zipped:
        # dossiers au nom des archives : c'est ce que compute_team_indicators_rields.py reconnaît
        assert (target / "TaskSnapshot_41" / "snapshot_1.csv").exists()
        assert (target / "Event_Log_Session_41" / "EventLog_41.csv").exists()

    # TCI.py retrouve le fichier, son en-tête et le groupe par le nom du dossier
    files = TCI.expand_paths([str(dest / "data_TCI")])
    assert len(files) == 1
    frame = TCI.read_tci_csv(files[0])
    assert set(frame["group_id"]) == {"bim012"} and frame["TotalScore"].sum() == 19


def test_group_must_be_a_base_identifier(tmp_path):
    source = _session(tmp_path)
    for bad in ("bim12", "bim012_2", "groupe1"):
        with pytest.raises(ValueError):
            ingest_pogs.ingest(source, tmp_path / "data", bad)


def test_existing_group_is_not_overwritten_silently(tmp_path):
    source, dest = _session(tmp_path), tmp_path / "data"
    ingest_pogs.ingest(source, dest, "bim012")
    with pytest.raises(FileExistsError):
        ingest_pogs.ingest(source, dest, "bim012")
    assert ingest_pogs.ingest(source, dest, "bim012", force=True)["warnings"] == []


def test_warnings_when_the_export_is_incomplete_or_unreadable(tmp_path):
    source = tmp_path / "exports"
    source.mkdir()
    (source / "TaskScore_41.csv").write_text("titre\nSessionId;TaskName\n41;Sudoku\n", encoding="utf-8")
    report = ingest_pogs.ingest(source, tmp_path / "data", "bim012")
    assert any("colonnes absentes" in w for w in report["warnings"])
    assert any("EventLog" in w for w in report["warnings"])
    assert ingest_pogs.main(["--source", str(source), "--dest", str(tmp_path / "d2"), "--group", "bim012"]) == 1


def test_zip_members_cannot_escape_the_group_folder(tmp_path):
    source = tmp_path / "exports"
    source.mkdir()
    with zipfile.ZipFile(source / "TaskScore_41.zip", "w") as zf:
        zf.writestr("../../evil.csv", "x")
    with pytest.raises(ValueError):
        ingest_pogs.ingest(source, tmp_path / "data", "bim012")
    assert not (tmp_path / "evil.csv").exists()


def test_dry_run_writes_nothing(tmp_path):
    dest = tmp_path / "data"
    ingest_pogs.ingest(_session(tmp_path), dest, "bim012", dry_run=True)
    assert not dest.exists()
