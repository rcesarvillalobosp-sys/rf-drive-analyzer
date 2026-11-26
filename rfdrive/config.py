"""Carga de configuracion (umbrales, alias de columnas) y utilidades de clasificacion."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .utils import read_json

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_THRESHOLDS_PATH = CONFIG_DIR / "thresholds.json"
DEFAULT_ALIASES_PATH = CONFIG_DIR / "column_aliases.json"

KPI_COLUMNS = ("rsrp_dbm", "rsrq_db", "sinr_db")


@lru_cache(maxsize=8)
def _load_json_cached(path_str: str, mtime: float) -> dict:
    return read_json(path_str)


def load_thresholds(path: str | Path | None = None) -> dict:
    """Carga el JSON de umbrales (con cache invalidada por mtime)."""
    target = Path(path) if path else DEFAULT_THRESHOLDS_PATH
    if not target.exists():
        raise FileNotFoundError(f"No se encontro el archivo de umbrales: {target}")
    return _load_json_cached(str(target), target.stat().st_mtime)


def load_aliases(path: str | Path | None = None) -> dict[str, list[str]]:
    target = Path(path) if path else DEFAULT_ALIASES_PATH
    payload = _load_json_cached(str(target), target.stat().st_mtime)
    return payload.get("aliases", payload)


def level_labels(thresholds: dict) -> list[str]:
    return list(thresholds["levels"])


def level_colors(thresholds: dict) -> list[str]:
    return list(thresholds["colors"])


def color_map(thresholds: dict) -> dict[str, str]:
    return dict(zip(thresholds["levels"], thresholds["colors"]))


def grade_series(values: pd.Series, kpi: str, thresholds: dict) -> pd.Series:
    """Clasifica una serie de un KPI en los niveles definidos.

    `edges` se interpreta de mejor a peor para KPIs donde mas alto es mejor
    (RSRP, RSRQ, SINR): valores >= edges[0] son nivel 0, entre edges[0] y
    edges[1] nivel 1, etc.
    """
    spec = thresholds["kpis"][kpi]
    edges = [float(e) for e in spec["edges"]]
    levels = thresholds["levels"]
    vals = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)

    idx = np.full(vals.shape, -1, dtype=int)
    valid = ~np.isnan(vals)
    if spec.get("higher_better", True):
        # De peor a mejor para que el nivel mas alto (mejor) prevalezca.
        for i in range(len(edges) - 1, -1, -1):
            idx[valid & (vals >= edges[i])] = i
        idx[valid & (vals < edges[-1])] = len(edges)
    else:  # pragma: no cover - soportado por completitud
        for i, edge in enumerate(edges):
            idx[valid & (vals <= edge)] = i
        idx[valid & (vals > edges[-1])] = len(edges)

    out = pd.Series(pd.NA, index=values.index, dtype="object")
    valid_mask = idx >= 0
    if valid_mask.any():
        out.loc[valid_mask] = [levels[i] for i in idx[valid_mask]]
    return out


def grade_index_series(values: pd.Series, kpi: str, thresholds: dict) -> pd.Series:
    """Indice numerico del nivel 0..4 (0 = mejor). NaN si no hay dato."""
    labels = grade_series(values, kpi, thresholds)
    lookup = {lvl: i for i, lvl in enumerate(thresholds["levels"])}
    return labels.map(lookup).astype("Float64")


def all_grade_columns(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Columnas `grade_<kpi>` (etiqueta) y `grade_idx_<kpi>` (0 mejor .. 4 peor)."""
    out = pd.DataFrame(index=df.index)
    lookup = {lvl: i for i, lvl in enumerate(thresholds["levels"])}
    for kpi in KPI_COLUMNS:
        if kpi in df.columns:
            short = kpi.split("_")[0]
            labels = grade_series(df[kpi], kpi, thresholds)
            out[f"grade_{short}"] = labels
            out[f"grade_idx_{short}"] = labels.map(lookup).astype("Float64")
    return out


def thresholds_fingerprint(thresholds: dict) -> str:
    import hashlib
    import json

    payload = json.dumps(thresholds, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def describe_thresholds(thresholds: dict) -> list[dict[str, Any]]:
    """Tabla legible de umbrales usados, para incluirla en el PDF."""
    rows = []
    levels = thresholds["levels"]
    for kpi, spec in thresholds["kpis"].items():
        edges = spec["edges"]
        bounds = [f"≥ {edges[0]:g}"] + [
            f"{edges[i + 1]:g} – {edges[i]:g}" for i in range(len(edges) - 1)
        ] + [f"< {edges[-1]:g}"]
        for i, lvl in enumerate(levels):
            rows.append(
                {
                    "KPI": spec["short"],
                    "Nivel": lvl,
                    "Rango": bounds[i] + f" {spec['unit']}",
                }
            )
    return rows
