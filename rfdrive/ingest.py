"""Importacion y normalizacion de archivos CSV de mediciones (drive test / walk test).

El importador es deliberadamente tolerante con el formato de entrada: acepta
distintos nombres de columna, separadores (`,` `;` tabulador), codificaciones y
sufijos de unidad. Todo lo que hace queda registrado en un informe de ingesta
para que el resultado sea auditable.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import KPI_COLUMNS, load_aliases
from .utils import bounding_box, cumulative_distance_m, sha256_file

REQUIRED_COLUMNS = ("latitude", "longitude", "rsrp_dbm")

# Limites de plausibilidad fisica. Fuera de ellos el valor se descarta y se
# contabiliza en el informe de ingesta (posible error de exportacion).
PLAUSIBLE_RANGE = {
    "rsrp_dbm": (-160.0, -20.0),
    "rsrq_db": (-30.0, 10.0),
    "sinr_db": (-30.0, 50.0),
    "speed_kmh": (0.0, 400.0),
    "altitude_m": (-500.0, 9000.0),
}


class IngestError(ValueError):
    """Error de importacion con mensaje apto para el usuario."""


def normalize_header(name: str) -> str:
    text = str(name).strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"\([^)]*\)", " ", text)          # quita unidades: rsrp (dBm)
    text = re.sub(r"\[[^\]]*\]", " ", text)          # quita unidades: rsrp [dBm]
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def build_column_map(columns: Sequence[str], aliases: dict[str, list[str]] | None = None) -> dict[str, str]:
    """Devuelve {columna_canonica: columna_original}."""
    aliases = aliases or load_aliases()
    normalized = {normalize_header(c): c for c in columns}
    mapping: dict[str, str] = {}
    used: set[str] = set()

    for canonical, names in aliases.items():
        candidates = [normalize_header(n) for n in names] + [normalize_header(canonical)]
        for cand in candidates:
            if cand in normalized and normalized[cand] not in used:
                mapping[canonical] = normalized[cand]
                used.add(normalized[cand])
                break
    return mapping


def _read_text_table(path: Path) -> tuple[pd.DataFrame, str, str]:
    """Lee un CSV/TXT detectando codificacion y separador."""
    raw = path.read_bytes()
    if not raw.strip():
        raise IngestError(f"El archivo esta vacio: {path}")

    encoding = "utf-8-sig"
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        encoding = "latin-1"
        text = raw.decode(encoding)

    sample = text[:8192]
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        counts = {d: sample.count(d) for d in ",;\t|"}
        delimiter = max(counts, key=counts.get)

    df = pd.read_csv(path, sep=delimiter, encoding=encoding, dtype=str, skip_blank_lines=True)
    if df.shape[1] == 1 and delimiter != ";":
        for alt in (";", "\t", "|"):
            candidate = pd.read_csv(path, sep=alt, encoding=encoding, dtype=str)
            if candidate.shape[1] > df.shape[1]:
                df, delimiter = candidate, alt
                break
    df.columns = [str(c).strip() for c in df.columns]
    return df, encoding, delimiter


def _coerce_numeric(series: pd.Series) -> pd.Series:
    """Convierte a numero aceptando coma decimal y separadores de miles simples."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    text = series.astype("string").str.strip()
    text = text.str.replace("\u00a0", "", regex=False)
    # "1.234,5" -> "1234.5" | "1,234.5" -> "1234.5" | "-95,3" -> "-95.3"
    def _fix(value: str | None) -> float:
        if value is None or value == "" or value.lower() in {"nan", "none", "null", "n/d", "nd"}:
            return np.nan
        v = value.replace(" ", "")
        v = re.sub(r"[^0-9,.\-+eE]", "", v)
        if "," in v and "." in v:
            if v.rfind(",") > v.rfind("."):
                v = v.replace(".", "").replace(",", ".")
            else:
                v = v.replace(",", "")
        elif "," in v:
            v = v.replace(",", ".")
        try:
            return float(v)
        except ValueError:
            return np.nan

    return text.map(_fix).astype(float)


def _parse_timestamps(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    finite = numeric.dropna()
    if len(finite) and len(finite) >= 0.8 * len(series):
        median = float(finite.median())
        if median > 1e11:      # epoch en milisegundos
            return pd.to_datetime(numeric, unit="ms", errors="coerce")
        if median > 1e8:       # epoch en segundos
            return pd.to_datetime(numeric, unit="s", errors="coerce")

    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    if parsed.notna().mean() < 0.5:
        alt = pd.to_datetime(series, errors="coerce", dayfirst=True, format="mixed")
        if alt.notna().sum() > parsed.notna().sum():
            parsed = alt
    return parsed


def ingest_file(
    path: str | Path,
    dataset_id: str | None = None,
    aliases: dict[str, list[str]] | None = None,
    sample_interval_s: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Importa un unico archivo y devuelve (DataFrame canonico, informe)."""
    path = Path(path)
    if not path.exists():
        raise IngestError(f"No existe el archivo: {path}")

    raw, encoding, delimiter = _read_text_table(path)
    mapping = build_column_map(list(raw.columns), aliases)
    missing = [c for c in REQUIRED_COLUMNS if c not in mapping]
    if missing:
        raise IngestError(
            f"{path.name}: faltan columnas obligatorias {missing}. "
            f"Columnas detectadas: {list(raw.columns)[:20]}"
        )

    report: dict = {
        "path": str(path),
        "dataset_id": dataset_id or path.stem,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "encoding": encoding,
        "delimiter": delimiter,
        "rows_in": int(len(raw)),
        "source_columns": list(raw.columns),
        "column_map": mapping,
        "dropped": {},
        "warnings": [],
    }

    df = pd.DataFrame(index=raw.index)
    df["dataset_id"] = report["dataset_id"]
    df["latitude"] = _coerce_numeric(raw[mapping["latitude"]])
    df["longitude"] = _coerce_numeric(raw[mapping["longitude"]])

    for kpi in KPI_COLUMNS:
        if kpi in mapping:
            df[kpi] = _coerce_numeric(raw[mapping[kpi]])
        else:
            df[kpi] = np.nan
    if "rsrq_db" not in mapping:
        report["warnings"].append("Sin columna RSRQ: el analisis de calidad usara solo RSRP y SINR.")
    if "sinr_db" not in mapping:
        report["warnings"].append("Sin columna SINR: el analisis de calidad usara solo RSRP y RSRQ.")

    optional_text = ("cell_id", "band", "technology", "operator")
    for col in optional_text:
        df[col] = raw[mapping[col]].astype("string") if col in mapping else pd.NA
    df["pci"] = _coerce_numeric(raw[mapping["pci"]]) if "pci" in mapping else np.nan
    df["speed_kmh"] = _coerce_numeric(raw[mapping["speed_kmh"]]) if "speed_kmh" in mapping else np.nan
    df["altitude_m"] = _coerce_numeric(raw[mapping["altitude_m"]]) if "altitude_m" in mapping else np.nan

    has_ts = "timestamp" in mapping
    if has_ts:
        df["timestamp"] = _parse_timestamps(raw[mapping["timestamp"]])
        bad_ts = int(df["timestamp"].isna().sum())
        if bad_ts:
            report["warnings"].append(f"{bad_ts} marcas de tiempo no interpretables (se conservan como NaT).")
    else:
        df["timestamp"] = pd.NaT
        report["warnings"].append(
            "Sin columna de fecha/hora: el orden de las filas se toma como secuencia temporal "
            f"asumiendo {sample_interval_s:g} s entre muestras."
        )

    rows_before = len(df)
    drop_detail: dict[str, int] = {}

    invalid_coords = df["latitude"].isna() | df["longitude"].isna()
    drop_detail["coordenadas_no_numericas"] = int(invalid_coords.sum())
    df = df.loc[~invalid_coords]

    out_of_bounds = (
        (df["latitude"] < -90) | (df["latitude"] > 90)
        | (df["longitude"] < -180) | (df["longitude"] > 180)
    )
    drop_detail["coordenadas_fuera_de_rango"] = int(out_of_bounds.sum())
    df = df.loc[~out_of_bounds]

    if df["timestamp"].notna().any():
        df = df.drop_duplicates(subset=["latitude", "longitude", "timestamp"], keep="first")
    else:
        df = df.drop_duplicates(keep="first")
    report["rows_after_dedup"] = int(len(df))

    for col, (lo, hi) in PLAUSIBLE_RANGE.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        bad = values.notna() & ((values < lo) | (values > hi))
        if bad.any():
            report["warnings"].append(
                f"{int(bad.sum())} valores de {col} fuera del rango plausible [{lo:g}, {hi:g}]: descartados."
            )
            df.loc[bad, col] = np.nan

    for col in KPI_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[list(KPI_COLUMNS)].notna().sum().sum() == 0:
        raise IngestError(f"{path.name}: no hay ni un valor valido de RSRP/RSRQ/SINR tras la validacion.")

    # Orden temporal cuando es posible; si no, se respeta el orden del archivo.
    df["_row_order"] = np.arange(len(df))
    if df["timestamp"].notna().any():
        df = df.sort_values(["timestamp", "_row_order"], na_position="last")

    df = df.reset_index(drop=True)
    df["sample_idx"] = np.arange(len(df), dtype=int)
    df["row_order"] = df["_row_order"].astype(int)
    df = df.drop(columns=["_row_order"])

    # Tiempo transcurrido y cinematica derivada.
    if df["timestamp"].notna().any():
        t0 = df["timestamp"].min()
        elapsed = (df["timestamp"] - t0).dt.total_seconds()
        # Filas sin timestamp quedan en NaN; se interpolan para no romper ventanas.
        elapsed = elapsed.interpolate(limit_direction="both")
        df["elapsed_s"] = elapsed.astype(float)
    else:
        df["elapsed_s"] = np.arange(len(df), dtype=float) * float(sample_interval_s)

    df["distance_m"] = cumulative_distance_m(df["latitude"], df["longitude"]).to_numpy()
    dt = df["elapsed_s"].diff()
    step = df["distance_m"].diff()
    dt = dt.where(dt > 0)
    derived_speed = (step / dt) * 3.6
    derived_speed = derived_speed.where((derived_speed >= 0) & (derived_speed <= 250))
    if df["speed_kmh"].notna().any():
        df["speed_kmh"] = df["speed_kmh"].where(df["speed_kmh"].notna(), derived_speed)
    else:
        df["speed_kmh"] = derived_speed
    df["speed_kmh"] = df["speed_kmh"].astype(float)
    df["dt_s"] = dt.astype(float)
    df["step_m"] = step.astype(float)

    report.update(
        {
            "rows_out": int(len(df)),
            "dropped": {k: v for k, v in drop_detail.items() if v},
            "rows_dropped_total": int(rows_before - len(df)),
            "has_timestamp": bool(df["timestamp"].notna().any()),
            "has_pci": bool(df["pci"].notna().any()),
            "has_cell_id": bool(df["cell_id"].notna().any()),
            "available_kpis": [k for k in KPI_COLUMNS if df[k].notna().any()],
            "valid_kpi_values": {k: int(df[k].notna().sum()) for k in KPI_COLUMNS},
            "missing_optional": [c for c in ("timestamp", "pci", "cell_id", "band", "technology", "speed_kmh")
                                 if c not in mapping],
            "bounds": bounding_box(df["latitude"], df["longitude"]),
            "duration_s": float(df["elapsed_s"].max() - df["elapsed_s"].min()) if len(df) else 0.0,
            "distance_m": float(df["distance_m"].max()) if len(df) else 0.0,
            "kpi_min_max": {
                k: [float(df[k].min()), float(df[k].max())] for k in KPI_COLUMNS if df[k].notna().any()
            },
        }
    )
    return df, report


def ingest_sources(
    paths: Iterable[str | Path],
    aliases: dict[str, list[str]] | None = None,
    sample_interval_s: float = 1.0,
    dataset_ids: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Importa uno o varios archivos y los concatena en un unico dataset."""
    paths = [Path(p) for p in paths]
    if not paths:
        raise IngestError("No se proporciono ningun archivo de entrada.")
    aliases = aliases or load_aliases()

    frames: list[pd.DataFrame] = []
    files: list[dict] = []
    for i, path in enumerate(paths):
        ds_id = dataset_ids[i] if dataset_ids else None
        df, rep = ingest_file(path, dataset_id=ds_id, aliases=aliases, sample_interval_s=sample_interval_s)
        frames.append(df)
        files.append(rep)

    data = pd.concat(frames, ignore_index=True)
    data["dataset_id"] = data["dataset_id"].astype(str)
    summary = {
        "files": files,
        "rows_in": int(sum(f["rows_in"] for f in files)),
        "rows_out": int(len(data)),
        "datasets": sorted(data["dataset_id"].unique().tolist()),
        "available_kpis": [k for k in KPI_COLUMNS if data[k].notna().any()],
        "has_timestamp": bool(data["timestamp"].notna().any()),
        "has_pci": bool(data["pci"].notna().any()),
        "bounds": bounding_box(data["latitude"], data["longitude"]),
        "distance_m": float(
            data.groupby("dataset_id")["distance_m"].max().sum()
        ) if len(data) else 0.0,
        "warnings": [w for f in files for w in f["warnings"]],
    }
    return data, summary
