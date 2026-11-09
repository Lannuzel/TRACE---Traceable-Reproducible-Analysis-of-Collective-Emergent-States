"""
unity_csv.py — Lecteur unique des CSV produits par l'application BIM_Project_VR (Unity, Meta Quest Pro).

Remplace les cinq lecteurs et parseurs de MARKER qui coexistaient (analyze_gaze, reconstruct_eyetracking,
diagnose_eyetracking, refine_yaw_eyetracking, analyze_aus_group) avec des comportements différents.

Formats pris en charge (voir le README de BIM_Project_VR, section « Données enregistrées ») :
- en-tête ``Time;NetTime;Utc;…`` (application depuis novembre 2026) ou ``Timestamp;…`` / ``Time;…``
  (versions antérieures) ;
- séparateur ``;`` ; décimale ``.`` ou ``,`` selon la culture du casque (détectée sur les données) ;
- une ligne MARKER au lancement de l'activité : ``t;MARKER`` (ancien) ou ``t;net;utc;MARKER`` (nouveau) ;
  toute ligne dont un champ vaut exactement ``MARKER`` est traitée comme marqueur ;
- un token ``END`` en fin de fichier (collé ou non à la dernière ligne) ;
- colonnes texte (``ObjectHit``, ``PlayerLooked``, ``Utc``) préservées ; toutes les autres converties en nombres,
  ``N/A`` et cellules vides devenant NaN.

Conventions de temps : ``Time`` est l'horloge Unity du casque (secondes depuis le lancement de l'application) ;
``NetTime`` est l'horloge réseau Photon Fusion, identique sur les trois casques d'une session (-1 hors session) ;
``Utc`` est l'heure UTC ISO 8601 du casque.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import pandas as pd

TIME_CANDIDATES: Sequence[str] = ("Time", "Timestamp")
NETTIME_COL = "NetTime"
UTC_COL = "Utc"
TEXT_COLUMNS = frozenset({"ObjectHit", "PlayerLooked", "Utc", "direction_assumption"})
MARKER_TOKEN = "MARKER"
END_TOKEN = "END"
_END_RE = re.compile(r"(?:^|[\r\n;,\s])END\s*$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T")


@dataclass
class UnityCsv:
    """Résultat de :func:`read_unity_csv`."""

    path: Path
    df: pd.DataFrame
    time_col: str
    markers: List[float] = field(default_factory=list)
    marker_nettimes: List[float] = field(default_factory=list)
    decimal: str = "."
    has_end: bool = False

    @property
    def marker_time(self) -> Optional[float]:
        """Temps (colonne temps) du premier MARKER, c'est-à-dire du lancement de l'activité."""
        return self.markers[0] if self.markers else None

    @property
    def marker_nettime(self) -> Optional[float]:
        """Heure réseau du premier MARKER si le fichier la porte (format novembre 2026)."""
        return self.marker_nettimes[0] if self.marker_nettimes else None

    @property
    def has_nettime(self) -> bool:
        return NETTIME_COL in self.df.columns


def detect_decimal(fields: Iterable[str]) -> Optional[str]:
    """Décimale (``,`` ou ``.``) déduite des champs numériques d'une ligne ; None si indécidable."""
    for f in fields:
        f = f.strip()
        if not f or _ISO_DATE_RE.match(f) or any(ch.isalpha() for ch in f):
            continue
        if "," in f and "." not in f:
            return ","
        if "." in f and "," not in f:
            return "."
    return None


def resolve_time_col(columns: Iterable[str], preferred: str = "Time") -> Optional[str]:
    """Nom de la colonne temps présente dans ``columns`` (``Time`` ou ``Timestamp``), ``preferred`` d'abord."""
    cols = [str(c).strip() for c in columns]
    if preferred in cols:
        return preferred
    for cand in TIME_CANDIDATES:
        if cand in cols:
            return cand
    return None


def is_marker_fields(fields: Sequence[str]) -> bool:
    return any(f.strip().upper() == MARKER_TOKEN for f in fields)


def _to_float(text: str) -> Optional[float]:
    try:
        return float(text.strip().replace(",", "."))
    except (TypeError, ValueError):
        return None


def strip_end_token(raw: str) -> tuple[str, bool]:
    """Retire le token END final ; retourne (texte, présence du token)."""
    stripped = raw.rstrip()
    if _END_RE.search(stripped):
        return _END_RE.sub("", stripped), True
    return stripped, False


def read_unity_csv(
    path: Path | str,
    *,
    sep: str = ";",
    time_col: Optional[str] = None,
    keep_text: Iterable[str] = TEXT_COLUMNS,
    drop_aux_time: bool = False,
) -> UnityCsv:
    """
    Lit un CSV Unity (regard, visage, positions, feedbacks).

    :param time_col: nom de colonne temps attendu (``Time`` ou ``Timestamp``) ; l'autre est accepté.
    :param keep_text: colonnes à laisser en texte (les autres sont converties en nombres).
    :param drop_aux_time: retirer ``NetTime`` et ``Utc`` du tableau (utile pour les traitements qui
        convertissent toutes les colonnes restantes en signaux).
    :raises ValueError: en-tête vide ou colonne temps introuvable.
    """
    path = Path(path)
    raw = path.read_bytes().decode("utf-8-sig", errors="replace")
    raw, has_end = strip_end_token(raw)
    lines = raw.splitlines()
    if not lines or not lines[0].strip():
        raise ValueError(f"{path}: fichier vide ou sans en-tête")

    header = [c.strip() for c in lines[0].split(sep)]
    data_lines: List[str] = []
    marker_rows: List[List[str]] = []
    for ln in lines[1:]:
        s = ln.strip()
        if not s:
            continue
        fields = s.split(sep)
        if is_marker_fields(fields):
            marker_rows.append(fields)
            continue
        data_lines.append(s)

    # Décimale des valeurs : l'application écrit la colonne temps en culture invariante (point) mais les
    # mesures avec la culture du casque (virgule en français) : on juge sur les champs hors colonne temps.
    decimal = "."
    aux = set(TIME_CANDIDATES) | {NETTIME_COL, UTC_COL} | set(keep_text)
    value_idx = [i for i, c in enumerate(header) if c not in aux]
    for s in data_lines[:50]:
        fields = s.split(sep)
        found = detect_decimal(fields[i] for i in value_idx if i < len(fields))
        if found:
            decimal = found
            break

    if data_lines:
        df = pd.read_csv(
            StringIO("\n".join([sep.join(header)] + data_lines)),
            sep=sep,
            dtype=str,
            header=0,
            names=header,
            index_col=False,
            keep_default_na=False,
            na_filter=False,
            skipinitialspace=True,
        )
    else:
        df = pd.DataFrame(columns=header)
    df.columns = [str(c).strip() for c in df.columns]

    keep = set(keep_text)
    for col in df.columns:
        series = df[col].astype(str).str.strip()
        if col in keep:
            df[col] = series.astype(object)
            continue
        # Virgule décimale remplacée champ par champ (un même fichier peut mêler les deux conventions).
        has_dot = series.str.contains(".", regex=False)
        series = series.where(has_dot, series.str.replace(",", ".", regex=False))
        df[col] = pd.to_numeric(series, errors="coerce")

    resolved = resolve_time_col(df.columns, time_col or "Time")
    if resolved is None:
        raise ValueError(
            f"{path}: colonne temps introuvable (attendu {time_col or '/'.join(TIME_CANDIDATES)}) ; "
            f"colonnes : {list(df.columns)[:12]}"
        )

    if drop_aux_time:
        df = df.drop(columns=[c for c in (NETTIME_COL, UTC_COL) if c in df.columns])

    markers: List[float] = []
    marker_nettimes: List[float] = []
    for fields in marker_rows:
        t = _to_float(fields[0]) if fields else None
        if t is None:
            continue
        markers.append(t)
        # Format novembre 2026 : t;net;utc;MARKER
        if len(fields) >= 4 and fields[-1].strip().upper() == MARKER_TOKEN:
            net = _to_float(fields[1])
            if net is not None:
                marker_nettimes.append(net)

    return UnityCsv(
        path=path,
        df=df,
        time_col=resolved,
        markers=markers,
        marker_nettimes=marker_nettimes,
        decimal=decimal,
        has_end=has_end,
    )


def marker_time_of_file(path: Path | str, sep: str = ";") -> Optional[float]:
    """Temps du premier MARKER d'un CSV Unity, sans charger les données (None si absent)."""
    path = Path(path)
    try:
        with path.open("rb") as fh:
            for raw_line in fh:
                line = raw_line.decode("utf-8-sig", errors="replace")
                if MARKER_TOKEN not in line.upper():
                    continue
                fields = line.strip().split(sep)
                if is_marker_fields(fields):
                    return _to_float(fields[0])
    except OSError:
        return None
    return None


def rebase_time(df: pd.DataFrame, time_col: str, origin: Optional[float]) -> pd.DataFrame:
    """Copie de ``df`` dont la colonne temps est exprimée depuis ``origin`` (sans effet si None)."""
    if origin is None:
        return df
    out = df.copy()
    out[time_col] = out[time_col] - float(origin)
    return out


def choose_role_file(folder: Path, pattern: str, *, merged_name: Optional[str] = None,
                     exclude_substring: str = "_old") -> Path:
    """
    Fichier d'un rôle : ``merged_name`` s'il existe, sinon le plus récent (par nom d'horodatage, puis mtime)
    correspondant à ``pattern``, en ignorant les chemins contenant ``exclude_substring``.
    """
    if merged_name:
        merged = folder / merged_name
        if merged.exists():
            return merged
    cands = [p for p in folder.glob(pattern) if exclude_substring not in p.name]
    if not cands:
        raise FileNotFoundError(f"{folder}: aucun fichier {pattern}")
    cands.sort(key=lambda p: (p.name, p.stat().st_mtime))
    return cands[-1]
