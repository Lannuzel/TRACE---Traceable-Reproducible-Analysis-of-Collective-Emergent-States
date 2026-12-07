#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ingest_pogs.py — Range les exports d'une session POGS (batterie d'intelligence collective, dépôt
https://github.com/Lannuzel/POGS_Fr) dans l'arborescence attendue par TRACE :
``<dest>/data_TCI/<groupe>/``.

POGS exporte, par session, des archives ``TaskScore_*.zip`` (scores par tâche), ``Event_Log_Session_*.zip``
(journal d'événements) et ``TaskSnapshot_*.zip`` (état des tâches). ``analyse_TCI/TCI.py`` lit les
``TaskScore_*.csv`` (c-factor) et ``analyse_TCI/compute_team_indicators_rields.py`` les ``EventLog*.csv`` et
les dossiers ``TaskSnapshot_*`` (indicateurs de Riedl). Les deux retrouvent le groupe par le nom du dossier
``bimNNN`` : c'est ce script qui fait le lien entre une session POGS et l'identifiant de groupe utilisé par
les enregistrements BIM_Project_VR (``ingest_bim_vr.py --group``) et par le rapport.

Exemples ::

    python ingest_pogs.py --source ./exports_pogs/session_12 --dest ./data --group bim012
    python ingest_pogs.py --source ./exports_pogs/session_12 --dest ./data --group bim012 --dry-run

``--source`` contient les fichiers d'UNE session : archives ``.zip`` (extraites chacune dans un dossier à son
nom) et / ou fichiers ``.csv`` et dossiers ``TaskSnapshot_*`` déjà extraits (copiés tels quels).
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import List, Optional

GROUP_RE = re.compile(r"^bim\d{3}$")          # TCI.py ne reconnaît que les dossiers `bimNNN`
KNOWN_PREFIXES = ("TaskScore", "Event_Log", "EventLog", "TaskSnapshot", "CompletedTask", "Subject")
TASKSCORE_COLUMNS = {"StudyPrefix", "SessionId", "TaskName", "SoloTask", "TotalScore"}


def _is_pogs_export(path: Path) -> bool:
    return path.name.startswith(KNOWN_PREFIXES)


def _safe_extract(archive: Path, target: Path) -> List[Path]:
    """Extrait `archive` dans `target` en refusant tout membre qui en sortirait."""
    written: List[Path] = []
    root = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            out = (target / member.filename).resolve()
            if root != out and root not in out.parents:
                raise ValueError(f"{archive.name}: membre hors de l'archive refusé ({member.filename})")
            if member.is_dir():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            written.append(out)
    return written


def check_taskscore(path: Path) -> Optional[str]:
    """None si le fichier a l'en-tête lu par TCI.py (2e ligne, séparateur `;`), sinon le problème."""
    try:
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError as exc:
        return f"illisible ({exc})"
    if len(lines) < 2:
        return "moins de deux lignes"
    missing = TASKSCORE_COLUMNS.difference(c.strip() for c in lines[1].split(";"))
    return f"colonnes absentes : {', '.join(sorted(missing))}" if missing else None


def ingest(source: Path, dest: Path, group: str, *, dry_run: bool = False, force: bool = False) -> dict:
    """Copie / extrait les exports POGS de `source` dans `<dest>/data_TCI/<group>/`. Retourne un bilan."""
    group = group.strip().lower()
    if not GROUP_RE.match(group):
        raise ValueError(f"groupe {group!r} : attendu `bimNNN` (trois chiffres, sans suffixe de session)")
    if not source.is_dir():
        raise FileNotFoundError(f"dossier source introuvable : {source}")

    items = sorted(p for p in source.iterdir() if _is_pogs_export(p))
    if not items:
        raise FileNotFoundError(f"aucun export POGS (TaskScore_*, Event_Log_*, TaskSnapshot_*) dans {source}")

    target = dest / "data_TCI" / group
    if target.exists() and any(target.iterdir()) and not force and not dry_run:
        raise FileExistsError(f"{target} contient déjà des fichiers (--force pour compléter / écraser)")

    report = {"target": target, "archives": 0, "files": 0, "taskscore": [], "eventlog": [], "warnings": []}
    for item in items:
        if dry_run:
            print(f"[dry-run] {item.name} -> {target}")
            continue
        target.mkdir(parents=True, exist_ok=True)
        if item.is_file() and item.suffix.lower() == ".zip":
            written = _safe_extract(item, target / item.stem)
            report["archives"] += 1
        elif item.is_dir():
            shutil.copytree(item, target / item.name, dirs_exist_ok=True)
            written = [p for p in (target / item.name).rglob("*") if p.is_file()]
        else:
            shutil.copy2(item, target / item.name)
            written = [target / item.name]
        report["files"] += len(written)

    if dry_run:
        return report

    report["taskscore"] = sorted(target.rglob("TaskScore_*.csv"))
    report["eventlog"] = sorted(target.rglob("EventLog*.csv"))
    if not report["taskscore"]:
        report["warnings"].append("aucun TaskScore_*.csv : le c-factor (TCI.py) ne verra pas ce groupe")
    for path in report["taskscore"]:
        problem = check_taskscore(path)
        if problem:
            report["warnings"].append(f"{path.name} : {problem}")
    if not report["eventlog"]:
        report["warnings"].append("aucun EventLog*.csv : pas d'indicateurs de Riedl pour ce groupe")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Range les exports d'une session POGS dans <dest>/data_TCI/<groupe>/")
    ap.add_argument("--source", required=True, type=Path, help="Dossier des exports POGS d'une session")
    ap.add_argument("--dest", required=True, type=Path, help="Racine des données TRACE (--data-dir des analyses)")
    ap.add_argument("--group", required=True, help="Identifiant du groupe, ex. bim012 (le même que pour la VR)")
    ap.add_argument("--force", action="store_true", help="Compléter / écraser un dossier de groupe existant")
    ap.add_argument("--dry-run", action="store_true", help="Afficher sans écrire")
    args = ap.parse_args(argv)

    try:
        report = ingest(args.source, args.dest, args.group, dry_run=args.dry_run, force=args.force)
    except (ValueError, OSError) as exc:
        print(f"[ERREUR] {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        return 0
    print(f"[OK] {report['target']} : {report['archives']} archive(s), {report['files']} fichier(s), "
          f"{len(report['taskscore'])} TaskScore, {len(report['eventlog'])} EventLog")
    for warning in report["warnings"]:
        print(f"[WARN] {warning}")
    return 1 if report["warnings"] else 0


if __name__ == "__main__":
    sys.exit(main())
