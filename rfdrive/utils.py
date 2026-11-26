"""Utilidades comunes: geometria, JSON seguro, hashes y formateo."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EARTH_R_M = 6_371_008.8


# --------------------------------------------------------------------------- #
# Geometria
# --------------------------------------------------------------------------- #
def haversine_m(lat1, lon1, lat2, lon2):
    """Distancia haversine en metros. Acepta escalares o arrays (broadcasting)."""
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_R_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def cumulative_distance_m(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """Distancia acumulada a lo largo del recorrido (metros)."""
    lat = pd.to_numeric(lat, errors="coerce").to_numpy(dtype=float)
    lon = pd.to_numeric(lon, errors="coerce").to_numpy(dtype=float)
    if len(lat) == 0:
        return pd.Series(dtype=float)
    steps = np.zeros(len(lat), dtype=float)
    if len(lat) > 1:
        steps[1:] = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    # Los saltos absurdos (p.ej. > 5 km entre muestras de 1 s) se ignoran para
    # no inflar la distancia del recorrido por errores de posicionamiento.
    steps = np.where(steps > 5000.0, 0.0, steps)
    return pd.Series(np.cumsum(steps))


def bounding_box(lat: pd.Series, lon: pd.Series) -> dict[str, float]:
    return {
        "lat_min": float(np.nanmin(lat)),
        "lat_max": float(np.nanmax(lat)),
        "lon_min": float(np.nanmin(lon)),
        "lon_max": float(np.nanmax(lon)),
    }


def meters_per_degree(lat: float) -> tuple[float, float]:
    """Metros por grado de latitud y de longitud a una latitud dada."""
    lat_rad = math.radians(lat)
    m_per_deg_lat = 111_132.92 - 559.82 * math.cos(2 * lat_rad) + 1.175 * math.cos(4 * lat_rad)
    m_per_deg_lon = 111_412.84 * math.cos(lat_rad) - 93.5 * math.cos(3 * lat_rad)
    return float(m_per_deg_lat), float(abs(m_per_deg_lon))


# --------------------------------------------------------------------------- #
# JSON / ficheros
# --------------------------------------------------------------------------- #
def iso_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def json_safe(obj: Any) -> Any:
    """Convierte tipos numpy/pandas/datetime a algo serializable en JSON estricto."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if math.isnan(val) or math.isinf(val) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, Path):
        return str(obj)
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(json_safe(payload), fh, ensure_ascii=False, indent=2)
    return path


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def df_to_records(df: pd.DataFrame) -> list[dict]:
    return json_safe(df.to_dict(orient="records"))


# --------------------------------------------------------------------------- #
# Formateo para informes
# --------------------------------------------------------------------------- #
def fmt_num(value: Any, digits: int = 1, suffix: str = "") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA:
        return "n/d"
    try:
        return f"{float(value):,.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def fmt_pct(value: Any, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/d"
    return f"{float(value):.{digits}f} %"


def fmt_int(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/d"
    try:
        return f"{int(round(float(value))):,}".replace(",", " ")
    except (TypeError, ValueError):
        return str(value)


def slugify(text: str) -> str:
    out = []
    for ch in str(text).lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in " -_/":
            out.append("_")
    slug = "".join(out).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "run"
