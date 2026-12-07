"""
unity_bilan.py — lecteur unique des « bilans » de fin de tâche écrits par l'application BIM_Project_VR :
`*_ChairePositionData.csv` (XP1 / S1), `*_ReservationPositionData.csv` (XP2 / S2) et
`*_CalepinagePositionData.csv` (XP3 / S3).

Deux générations de fichiers coexistent, et les données déjà collectées sont à l'ancien format :

* **format « csv »** (application à partir de fin 2026) : vrai CSV `;`, en-tête
  `Time;NetTime;Utc;Name;…`, nombres en culture invariante, ligne `t;net;utc;MARKER` ;
* **format « libre »** (avant) : en-tête `Time; ID ; Position`, ligne `t;MARKER`, puis des lignes
  `t, nom[, tag], x, y, z, …` séparées par « virgule espace » dont les décimales suivent la langue du
  casque (`3,370` ou `3.370`), ou `t; nom; type; (x, y, z); taux` pour le calepinage, ou encore
  `t, nom, (x, y, z)` pour les tout premiers fichiers de chaises.

Dans les deux cas le fichier contient une ligne `Task Status , Succeed|TimeOut` et se termine par `END`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd

KIND_CHAIR = "chair"
KIND_RESERVATION = "reservation"
KIND_CALEPINAGE = "calepinage"
KIND_UNKNOWN = "unknown"

# Colonnes numériques qui suivent Time, Name (et l'étiquette éventuelle) dans le format libre.
_VALUE_COLUMNS = {
    KIND_CHAIR: ["X", "Y", "Z", "RotY"],
    KIND_RESERVATION: ["X", "Y", "Z", "RotX", "RotY", "RotZ", "RotW", "ScaleX", "ScaleY", "ScaleZ"],
    KIND_CALEPINAGE: ["X", "Y", "Z", "TauxBrassage"],
    KIND_UNKNOWN: ["X", "Y", "Z", "V4", "V5", "V6", "V7", "V8", "V9", "V10"],
}
_LABEL_COLUMN = {KIND_RESERVATION: "Tag", KIND_CALEPINAGE: "Type"}
_TEXT_COLUMNS = {"Name", "Tag", "Type", "Utc"}

_NUMBER_RE = re.compile(r"^-?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?$")
_TIME_THEN_NAME_RE = re.compile(r"^(-?\d+(?:[.,]\d+)?),\s*(\D.*)$")
_SPLIT_RE = re.compile(r"\s*;\s*|,\s+")
_VECTOR_RE = re.compile(r"\(\s*(-?\d[^()]*)\)")
_STATUS_RE = re.compile(r"^task\s+status\s*[,;:]\s*(\w+)", re.IGNORECASE)


@dataclass
class Bilan:
    """Contenu d'un bilan : toutes les lignes d'objets, et ce qui entoure la tâche."""

    df: pd.DataFrame                 # Time, Name, [Tag | Type], X, Y, Z, colonnes propres au scénario
    kind: str                        # chair | reservation | calepinage | unknown
    fmt: str                         # "csv" (nouveau) | "freeform" (ancien)
    marker_time: Optional[float]     # temps local du MARKER (début de tâche), None s'il manque
    task_status: Optional[str]       # "Succeed" | "TimeOut" | None
    ended: bool                      # ligne END présente
    path: Optional[Path] = None

    @property
    def final(self) -> pd.DataFrame:
        """État final : les objets du dernier instant écrit (un bilan peut contenir plusieurs relevés)."""
        if self.df.empty:
            return self.df.copy()
        return self.df[self.df["Time"] == self.df["Time"].max()].reset_index(drop=True)

    @property
    def end_time(self) -> Optional[float]:
        return None if self.df.empty else float(self.df["Time"].max())

    @property
    def duration_s(self) -> Optional[float]:
        """Durée de la tâche : du MARKER au dernier relevé. None sans MARKER ou sans relevé.

        `Time` compte depuis le lancement de l'application : le dernier temps seul inclut l'attente
        avant le début de tâche et n'est pas une durée.
        """
        if self.marker_time is None or self.end_time is None:
            return None
        return max(0.0, self.end_time - self.marker_time)


def bilan_kind_from_name(name: str) -> str:
    low = name.lower()
    if "chair" in low:               # ChairePositionData
        return KIND_CHAIR
    if "reservation" in low:
        return KIND_RESERVATION
    if "calepinage" in low:
        return KIND_CALEPINAGE
    return KIND_UNKNOWN


def _to_float(token: str) -> float:
    return float(token.strip().replace(",", "."))


def _kind_from_header(columns: List[str]) -> str:
    cols = set(columns)
    if "TauxBrassage" in cols:
        return KIND_CALEPINAGE
    if "ScaleX" in cols or "Tag" in cols:
        return KIND_RESERVATION
    if "RotY" in cols:
        return KIND_CHAIR
    return KIND_UNKNOWN


def _parse_freeform_row(line: str, kind: str) -> Optional[dict]:
    """Une ligne d'objet du format libre, ou None si la ligne n'en est pas une."""
    # « (x, y, z) » de Vector3.ToString() : parenthèses retirées, sans toucher à « Nom(Clone) »
    tokens = [tok.strip() for tok in _SPLIT_RE.split(_VECTOR_RE.sub(r" \1 ", line).strip())]
    tokens = [tok for tok in tokens if tok != ""]
    if not tokens:
        return None
    if not _NUMBER_RE.match(tokens[0]):
        # « 2270,851,Nom(Clone) » : pas d'espace après la virgule qui suit le temps
        glued = _TIME_THEN_NAME_RE.match(tokens[0])
        if not glued:
            return None
        tokens = [glued.group(1), glued.group(2).strip()] + tokens[1:]
    if len(tokens) < 5:              # temps, nom, x, y, z au minimum
        return None

    row = {"Time": _to_float(tokens[0]), "Name": tokens[1]}
    rest = tokens[2:]
    labels = []
    while rest and not _NUMBER_RE.match(rest[0]):
        labels.append(rest.pop(0))
    values = []
    for tok in rest:
        if not _NUMBER_RE.match(tok):
            break
        values.append(_to_float(tok))
    if len(values) < 3:
        return None

    label_col = _LABEL_COLUMN.get(kind)
    if labels:
        row[label_col or "Label"] = " ".join(labels)
    for col, val in zip(_VALUE_COLUMNS.get(kind, _VALUE_COLUMNS[KIND_UNKNOWN]), values):
        row[col] = val
    return row


def read_unity_bilan(path, kind: Optional[str] = None) -> Bilan:
    """
    Lit un bilan de l'application, ancien ou nouveau format.

    kind : chair | reservation | calepinage ; déduit du nom du fichier (ou de l'en-tête) par défaut.
    Lève ValueError si le fichier contient des lignes de données qu'aucun des deux formats n'explique :
    un bilan illisible ne doit pas passer pour « aucun objet placé ».
    Un bilan sans aucune ligne d'objet (tâche arrêtée sans rien placer) donne un tableau vide.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    kind = kind or bilan_kind_from_name(path.name)

    header: Optional[List[str]] = None
    if lines:
        first = [c.strip() for c in lines[0].split(";")]
        if first[:3] == ["Time", "NetTime", "Utc"] and "Name" in first:
            header = first
            if kind == KIND_UNKNOWN:
                kind = _kind_from_header(header)

    marker_time: Optional[float] = None
    task_status: Optional[str] = None
    ended = False
    rows: List[dict] = []
    unparsed: List[str] = []

    for line in (lines[1:] if header else lines):
        if line.upper() == "END":
            ended = True
            continue
        status = _STATUS_RE.match(line)
        if status:
            task_status = status.group(1)
            continue
        fields = [f.strip() for f in line.split(";")]
        if fields[-1].upper() == "MARKER":
            try:
                marker_time = _to_float(fields[0])
            except ValueError:
                unparsed.append(line)
            continue

        if header is not None:
            if len(fields) != len(header):
                unparsed.append(line)
                continue
            try:
                rows.append({col: (val if col in _TEXT_COLUMNS else _to_float(val))
                             for col, val in zip(header, fields)})
            except ValueError:
                unparsed.append(line)
            continue

        row = _parse_freeform_row(line, kind)
        if row is not None:
            rows.append(row)
        elif line[:1].isdigit() or line[:1] == "-":
            unparsed.append(line)        # commence comme une donnée mais n'en est pas une lisible
        # sinon : ligne d'en-tête (« Time; ID ; Position », « time, name, position.x, … »)

    if unparsed and not rows:
        raise ValueError(
            f"{path.name}: {len(unparsed)} ligne(s) de données illisibles, aucune lue "
            f"(première : {unparsed[0][:120]!r})"
        )

    if rows:
        df = pd.DataFrame(rows)
    else:
        label = [_LABEL_COLUMN[kind]] if kind in _LABEL_COLUMN else []
        df = pd.DataFrame(columns=["Time", "Name"] + label + ["X", "Y", "Z"])
    df.attrs["unparsed_lines"] = len(unparsed)

    return Bilan(df=df, kind=kind, fmt="csv" if header else "freeform", marker_time=marker_time,
                 task_status=task_status, ended=ended, path=path)

# Noms de colonnes de la solution VR du scénario 2 (corrections/VR_S2.csv), attendus par ses évaluateurs.
_RESERVATION_COLUMNS = {
    "Time": "time", "Name": "name", "Tag": "tag", "X": "position.x", "Y": "position.y", "Z": "position.z",
    "RotX": "rotation.x", "RotY": "rotation.y", "RotZ": "rotation.z", "RotW": "rotation.w",
    "ScaleX": "scaleX", "ScaleY": "scaleY", "ScaleZ": "scaleZ",
}


def reservation_frame(bilan: Bilan) -> pd.DataFrame:
    """État final d'un bilan de réservations, avec les noms de colonnes de VR_S2.csv."""
    df = bilan.final.rename(columns=_RESERVATION_COLUMNS)
    for col in ("time", "name", "position.x", "position.y", "position.z", "scaleX", "scaleY", "scaleZ"):
        if col not in df.columns:
            df[col] = pd.Series(dtype=object if col == "name" else float)
    df["name"] = df["name"].astype(str)
    return df

# Noms de colonnes de la solution du scénario 1 (corrections/VR_S1), attendus par ses évaluateurs.
_CHAIR_COLUMNS = {"Time": "time", "Name": "name", "X": "PositionX", "Y": "PositionY", "Z": "PositionZ"}


def chair_frame(bilan: Bilan) -> pd.DataFrame:
    """État final d'un bilan de chaises / tables (XP1), avec les noms de colonnes de la solution S1."""
    df = bilan.final.rename(columns=_CHAIR_COLUMNS)
    for col in ("time", "name", "PositionX", "PositionY", "PositionZ"):
        if col not in df.columns:
            df[col] = pd.Series(dtype=object if col == "name" else float)
    df["name"] = df["name"].astype(str)
    return df
