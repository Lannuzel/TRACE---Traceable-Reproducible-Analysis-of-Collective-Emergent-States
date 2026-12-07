"""La liste des groupes exclus n'a qu'une définition : common/constants.py."""
import re
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
DEFINITION = re.compile(r"^\s*EXCLUDED_GROUPS\s*(?::[^=]+)?=\s*[{\[(]", re.MULTILINE)


def test_excluded_groups_defined_once():
    # Sept copies coexistaient, dont une inversée (`bim065` exclu au lieu de `bim065_2`).
    definers = sorted(
        path.relative_to(SCRIPTS).as_posix()
        for path in SCRIPTS.rglob("*.py")
        if DEFINITION.search(path.read_text(encoding="utf-8", errors="replace"))
    )
    assert definers == ["common/constants.py"]


def test_kept_and_excluded_sessions():
    from common.constants import EXCLUDED_GROUPS
    assert "bim065_2" in EXCLUDED_GROUPS and "bim065" not in EXCLUDED_GROUPS
