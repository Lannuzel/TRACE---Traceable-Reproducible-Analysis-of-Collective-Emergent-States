#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ingest_bim_vr.py — Range les fichiers produits par l'application BIM_Project_VR dans l'arborescence attendue
par TRACE : ``<dest>/<timepoint>/VR/<Sn>/<groupe>/<calculateur|lecteur|modelisateur>/``.

Entrée : un dossier contenant, à n'importe quelle profondeur, les fichiers d'un ou plusieurs casques tels que
l'application les écrit (``*_Session.json``, ``*_EyeTrackingData.csv``, ``*_FaceTrackingData.csv``,
``*_UsersPositions.csv``, ``*_Audio.wav``, bilans ``*_ChairePositionData.csv`` / ``*_ReservationPositionData.csv`` /
``*_CalepinagePositionData.csv``, ``*_FeedbackData.csv``). Cela couvre le dossier de sortie du récepteur
``docs/receive_data.py`` de l'application (``<out>/<marqueur>_<session>/<Rôle>_<casque>/``) comme une copie
brute du dossier ``Data/`` de chaque casque.

Le manifeste ``*_Session.json`` fournit le rôle, la scène (``Exp1_V3`` → ``S1``, ``Exp2…`` → ``S2``, ``Exp3…`` →
``S3``), l'heure du marqueur (qui regroupe les trois casques d'une même session) et la liste des fichiers.

Exemples ::

    python ingest_bim_vr.py --source ./sessions --dest ./data --timepoint T1_2026_11 --group bim001
    python ingest_bim_vr.py --source ./sessions --dest ./data --timepoint T1 --group-map groupes.csv --copy
    python ingest_bim_vr.py --source ./sessions --dest ./data --timepoint T1 --auto-group-start 1 --dry-run

``--group-map`` : CSV ``session;groupe`` où ``session`` est la clé affichée par ``--dry-run`` (``<markerUtc>_<sessionName>``).
Par défaut les fichiers sont copiés ; ``--move`` les déplace, ``--link`` crée des liens physiques.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.constants import ROLES  # noqa: E402

SCENE_TO_SCENARIO = [(re.compile(r"exp\s*(\d+)", re.I), "S{}")]
REQUIRED_SUFFIXES = ("_EyeTrackingData.csv", "_FaceTrackingData.csv", "_UsersPositions.csv", "_Audio.wav")
OPTIONAL_SUFFIXES = ("_ChairePositionData.csv", "_ReservationPositionData.csv", "_CalepinagePositionData.csv",
                     "_FeedbackData.csv", "_Session.json")
PARTICIPANT_ROLES = set(ROLES)


def normalize_role(role: str) -> str:
    """``Modelisateur`` / ``Modélisateur`` / ``LECTEUR`` → ``modelisateur`` / ``lecteur``."""
    text = unicodedata.normalize("NFKD", role or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.strip().lower()


def scenario_of_scene(scene: str) -> Optional[str]:
    for rx, fmt in SCENE_TO_SCENARIO:
        m = rx.search(scene or "")
        if m:
            return fmt.format(int(m.group(1)))
    return None


@dataclass
class Headset:
    manifest: Path
    role: str
    role_raw: str
    scene: str
    scenario: Optional[str]
    session_name: str
    marker_utc: str
    device: str
    files: List[Path] = field(default_factory=list)

    @property
    def session_key(self) -> str:
        marker = (self.marker_utc or "")[:16].replace(":", "-")  # à la minute près : même session, trois casques
        return f"{marker}_{self.session_name}" if marker else self.session_name


def _files_of(manifest: Path, data: dict) -> List[Path]:
    folder = manifest.parent
    names = [f.get("name") for f in data.get("files", []) if isinstance(f, dict) and f.get("name")]
    files = [folder / n for n in names if (folder / n).exists()]
    if not files:
        # repli : fichiers du dossier partageant le préfixe horodaté du manifeste
        stem = manifest.name.replace("_Session.json", "")
        files = [p for p in folder.iterdir() if p.is_file() and p.name.startswith(stem) and p != manifest]
    return files


def discover(source: Path) -> List[Headset]:
    headsets: List[Headset] = []
    for manifest in sorted(source.rglob("*_Session.json")):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as e:
            print(f"[WARN] manifeste illisible {manifest}: {e}")
            continue
        role_raw = str(data.get("role", ""))
        headsets.append(Headset(
            manifest=manifest,
            role=normalize_role(role_raw),
            role_raw=role_raw,
            scene=str(data.get("scene", "")),
            scenario=scenario_of_scene(str(data.get("scene", ""))),
            session_name=str(data.get("sessionName", "")),
            marker_utc=str(data.get("markerUtc", "")),
            device=str(data.get("deviceName", "")),
            files=_files_of(manifest, data),
        ))
    return headsets


def group_sessions(headsets: List[Headset]) -> Dict[str, List[Headset]]:
    sessions: Dict[str, List[Headset]] = defaultdict(list)
    for h in headsets:
        sessions[h.session_key].append(h)
    return dict(sessions)


def read_group_map(path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.reader(fh, delimiter=";"):
            if len(row) >= 2 and row[0].strip() and not row[0].startswith("#"):
                mapping[row[0].strip()] = row[1].strip()
    return mapping


def transfer(src: Path, dst: Path, mode: str, dry_run: bool) -> None:
    if dry_run:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "move":
        shutil.move(str(src), str(dst))
    elif mode == "link":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def ingest(source: Path, dest: Path, timepoint: str, *, group: Optional[str], group_map: Dict[str, str],
           auto_group_start: Optional[int], mode: str, dry_run: bool, force_scenario: Optional[str]) -> int:
    headsets = discover(source)
    if not headsets:
        print(f"[ERREUR] aucun *_Session.json sous {source}")
        return 2
    sessions = group_sessions(headsets)
    print(f"[INFO] {len(headsets)} casque(s), {len(sessions)} session(s) sous {source}")

    if group and len(sessions) > 1 and not group_map:
        print("[ERREUR] plusieurs sessions trouvées : utiliser --group-map ou --auto-group-start, pas --group :")
        for key in sessions:
            print(f"    {key}")
        return 2

    errors = 0
    next_auto = auto_group_start
    summary = []
    for key, members in sorted(sessions.items()):
        gid = group_map.get(key) or group
        if gid is None and next_auto is not None:
            gid = f"bim{next_auto:03d}"
            next_auto += 1
        if gid is None:
            print(f"[ERREUR] session {key} : aucun identifiant de groupe (--group, --group-map ou --auto-group-start)")
            errors += 1
            continue

        scenarios = {m.scenario for m in members if m.scenario}
        scenario = force_scenario or (scenarios.pop() if len(scenarios) == 1 else None)
        if scenario is None:
            print(f"[ERREUR] session {key} : scénario indéterminé (scènes {sorted({m.scene for m in members})}) ; "
                  f"utiliser --scenario")
            errors += 1
            continue

        group_dir = dest / timepoint / "VR" / scenario / gid
        roles_seen: Dict[str, Headset] = {}
        for h in members:
            if h.role not in PARTICIPANT_ROLES:
                print(f"[INFO] {key} : casque « {h.role_raw} » ({h.device}) ignoré (pas un participant)")
                continue
            if h.role in roles_seen:
                print(f"[WARN] {key} : rôle {h.role} en double ({roles_seen[h.role].device} et {h.device}) ; "
                      f"le plus récent est conservé")
                if h.marker_utc <= roles_seen[h.role].marker_utc:
                    continue
            roles_seen[h.role] = h

        missing_roles = sorted(PARTICIPANT_ROLES - set(roles_seen))
        if missing_roles:
            print(f"[WARN] {key} → {gid} : rôle(s) absent(s) {missing_roles}")

        for role, h in sorted(roles_seen.items()):
            role_dir = group_dir / role
            copied = []
            for f in h.files + [h.manifest]:
                transfer(f, role_dir / f.name, mode, dry_run)
                copied.append(f.name)
            present = {s for s in REQUIRED_SUFFIXES if any(n.endswith(s) for n in copied)}
            lacking = [s for s in REQUIRED_SUFFIXES if s not in present]
            status = "OK" if not lacking else f"manque {lacking}"
            print(f"  {gid}/{scenario}/{role:<13} {len(copied):2d} fichier(s)  {status}   ← {h.manifest.parent}")
            if lacking:
                errors += 1
        summary.append({"session": key, "group": gid, "scenario": scenario, "timepoint": timepoint,
                        "roles": sorted(roles_seen), "missing_roles": missing_roles,
                        "sources": {r: str(h.manifest.parent) for r, h in roles_seen.items()}})
        if not dry_run:
            group_dir.mkdir(parents=True, exist_ok=True)
            (group_dir / "ingest_manifest.json").write_text(json.dumps(summary[-1], indent=2, ensure_ascii=False),
                                                            encoding="utf-8")

    print(f"[DONE] {len(summary)} groupe(s) {'simulé(s)' if dry_run else 'écrit(s)'} sous {dest}" +
          (f" ; {errors} problème(s)" if errors else ""))
    return 1 if errors else 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, type=Path, help="Dossier contenant les fichiers des casques")
    ap.add_argument("--dest", required=True, type=Path, help="Racine des données TRACE (--data-dir des analyses)")
    ap.add_argument("--timepoint", required=True, help="Dossier de temps de mesure, ex. T1_2026_11 ou T2")
    ap.add_argument("--group", default=None, help="Identifiant du groupe (une seule session dans --source)")
    ap.add_argument("--group-map", type=Path, default=None, help="CSV session;groupe pour plusieurs sessions")
    ap.add_argument("--auto-group-start", type=int, default=None, help="Numérote bimNNN à partir de cette valeur")
    ap.add_argument("--scenario", default=None, help="Forcer S1/S2/S3 si la scène du manifeste ne suffit pas")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--copy", action="store_const", const="copy", dest="mode", help="Copier (défaut)")
    mode.add_argument("--move", action="store_const", const="move", dest="mode", help="Déplacer")
    mode.add_argument("--link", action="store_const", const="link", dest="mode", help="Liens physiques")
    ap.add_argument("--dry-run", action="store_true", help="Afficher sans écrire")
    ap.set_defaults(mode="copy")
    args = ap.parse_args(argv)

    group_map = read_group_map(args.group_map) if args.group_map else {}
    return ingest(args.source.resolve(), args.dest.resolve(), args.timepoint, group=args.group, group_map=group_map,
                  auto_group_start=args.auto_group_start, mode=args.mode, dry_run=args.dry_run,
                  force_scenario=args.scenario)


if __name__ == "__main__":
    sys.exit(main())
