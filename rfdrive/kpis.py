"""Analisis de KPIs: clasificacion por niveles, indices de severidad y estadisticas."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import KPI_COLUMNS, all_grade_columns, grade_index_series


def add_kpi_indicators(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Anade niveles, indice de severidad, flag de problema y clases de cobertura/calidad."""
    out = df.copy()
    grades = all_grade_columns(out, thresholds)
    out = pd.concat([out, grades], axis=1)

    score_cfg = thresholds["problem"]["score_range"]
    weights = thresholds["problem"]["weights"]
    severity = pd.Series(0.0, index=out.index)
    weight_total = 0.0
    for kpi, (good, worst) in score_cfg.items():
        if kpi not in out.columns:
            continue
        values = pd.to_numeric(out[kpi], errors="coerce")
        deficit = ((good - values) / (good - worst)).clip(lower=0.0, upper=1.0)
        severity = severity.add(deficit.fillna(0.0) * weights.get(kpi, 0.0), fill_value=0.0)
        weight_total += weights.get(kpi, 0.0)
    out["severity"] = (severity / weight_total * 100.0).round(2) if weight_total else np.nan

    min_idx = int(thresholds["problem"].get("min_grade_index", 3))
    idx_cols = [c for c in out.columns if c.startswith("grade_idx_")]
    if idx_cols:
        worst = out[idx_cols].max(axis=1)
        out["problem"] = worst >= min_idx
        out["worst_grade_idx"] = worst.astype("Int64")
    else:
        out["problem"] = False
        out["worst_grade_idx"] = pd.NA

    cov = thresholds["coverage"]
    rsrp = pd.to_numeric(out.get("rsrp_dbm"), errors="coerce")
    out["coverage_class"] = np.select(
        [rsrp >= cov["rsrp_good_dbm"], rsrp >= cov["rsrp_acceptable_dbm"]],
        ["con_cobertura", "cobertura_limite"],
        default="sin_cobertura",
    )
    out.loc[rsrp.isna(), "coverage_class"] = "sin_dato"

    sinr = pd.to_numeric(out.get("sinr_db"), errors="coerce")
    out["quality_class"] = np.select(
        [sinr >= cov["sinr_good_db"], sinr >= cov["sinr_acceptable_db"]],
        ["calidad_buena", "calidad_limite"],
        default="calidad_degradada",
    )
    out.loc[sinr.isna(), "quality_class"] = "sin_dato"
    return out


def _ecdf_share(values: pd.Series, threshold: float) -> float | None:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return None
    return float((v >= threshold).mean() * 100.0)


def kpi_stats(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Una fila por KPI con estadisticos y porcentajes por nivel."""
    rows: list[dict[str, Any]] = []
    levels = thresholds["levels"]
    for kpi in KPI_COLUMNS:
        if kpi not in df.columns or df[kpi].notna().sum() == 0:
            continue
        spec = thresholds["kpis"][kpi]
        values = pd.to_numeric(df[kpi], errors="coerce").dropna()
        row: dict[str, Any] = {
            "kpi": spec["short"],
            "columna": kpi,
            "unidad": spec["unit"],
            "n": int(values.size),
            "media": round(float(values.mean()), 2),
            "desv": round(float(values.std(ddof=1)), 2) if values.size > 1 else np.nan,
            "min": round(float(values.min()), 2),
            "p05": round(float(values.quantile(0.05)), 2),
            "p50": round(float(values.quantile(0.50)), 2),
            "p95": round(float(values.quantile(0.95)), 2),
            "max": round(float(values.max()), 2),
        }
        grade_col = f"grade_{spec['short'].lower()}" if f"grade_{spec['short'].lower()}" in df.columns else None
        if grade_col:
            shares = df[grade_col].value_counts(normalize=True, dropna=True) * 100.0
            for lvl in levels:
                row[f"pct_{lvl}"] = round(float(shares.get(lvl, 0.0)), 1)
            bad_levels = levels[int(thresholds["problem"]["min_grade_index"]):]
            row["pct_problematicas"] = round(
                float(df[grade_col].isin(bad_levels).mean() * 100.0), 1
            )
        row["pct_sobre_umbral_cobertura"] = _ecdf_share(values, thresholds["coverage"]["rsrp_good_dbm"]) if kpi == "rsrp_dbm" else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def dataset_summary(df: pd.DataFrame, thresholds: dict) -> dict:
    """Indicadores agregados usados en el resumen ejecutivo y la comparacion."""
    cov = thresholds["coverage"]
    n = int(len(df))
    if n == 0:
        return {"n": 0}

    def share(mask: pd.Series) -> float:
        return float(mask.mean() * 100.0)

    rsrp = pd.to_numeric(df.get("rsrp_dbm"), errors="coerce")
    sinr = pd.to_numeric(df.get("sinr_db"), errors="coerce")
    rsrq = pd.to_numeric(df.get("rsrq_db"), errors="coerce")
    distance_km = float(df["distance_m"].max() / 1000.0) if "distance_m" in df else 0.0
    duration_min = float((df["elapsed_s"].max() - df["elapsed_s"].min()) / 60.0) if "elapsed_s" in df else 0.0
    ho_count = int(df["handover_event"].sum()) if "handover_event" in df else 0

    summary = {
        "n": n,
        "n_datasets": int(df["dataset_id"].nunique()) if "dataset_id" in df else 1,
        "distance_km": round(distance_km, 2),
        "duration_min": round(duration_min, 1),
        "samples_per_km": round(n / distance_km, 1) if distance_km > 0.05 else np.nan,
        "pct_cobertura_buena": round(share(rsrp >= cov["rsrp_good_dbm"]), 1) if rsrp.notna().any() else np.nan,
        "pct_cobertura_aceptable": round(share(rsrp >= cov["rsrp_acceptable_dbm"]), 1) if rsrp.notna().any() else np.nan,
        "pct_sin_cobertura": round(share(rsrp < cov["rsrp_acceptable_dbm"]), 1) if rsrp.notna().any() else np.nan,
        "pct_calidad_buena": round(share(sinr >= cov["sinr_good_db"]), 1) if sinr.notna().any() else np.nan,
        "pct_calidad_aceptable": round(share(sinr >= cov["sinr_acceptable_db"]), 1) if sinr.notna().any() else np.nan,
        "pct_calidad_degradada": round(share(sinr < cov["sinr_acceptable_db"]), 1) if sinr.notna().any() else np.nan,
        "pct_problematicas": round(share(df["problem"].fillna(False)), 1) if "problem" in df else np.nan,
        "severidad_media": round(float(df["severity"].mean()), 1) if "severity" in df else np.nan,
        "rsrp_mediana": round(float(rsrp.median()), 1) if rsrp.notna().any() else np.nan,
        "sinr_mediana": round(float(sinr.median()), 1) if sinr.notna().any() else np.nan,
        "rsrq_mediana": round(float(rsrq.median()), 1) if rsrq.notna().any() else np.nan,
        "handovers": ho_count,
        "handovers_por_km": round(ho_count / distance_km, 2) if distance_km > 0.05 else np.nan,
        "pci_distintos": int(df["pci"].nunique()) if "pci" in df else 0,
    }
    return summary


def per_dataset_table(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Comparacion interna cuando un archivo contiene varias rutas/operadores."""
    if "dataset_id" not in df.columns or df["dataset_id"].nunique() <= 1:
        return pd.DataFrame()
    rows = []
    for ds, part in df.groupby("dataset_id", sort=True):
        s = dataset_summary(part, thresholds)
        s["dataset_id"] = ds
        rows.append(s)
    return pd.DataFrame(rows)


def grade_share_table(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Porcentaje de muestras por nivel y KPI (para el grafico de barras apiladas)."""
    rows = []
    for kpi in KPI_COLUMNS:
        grade_col = f"grade_{thresholds['kpis'][kpi]['short'].lower()}"
        if grade_col not in df.columns:
            continue
        counts = df[grade_col].value_counts(dropna=True)
        total = int(counts.sum())
        if total == 0:
            continue
        row = {"kpi": thresholds["kpis"][kpi]["short"]}
        for lvl in thresholds["levels"]:
            row[lvl] = round(float(counts.get(lvl, 0) / total * 100.0), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in KPI_COLUMNS if c in df.columns and df[c].notna().sum() > 2]
    if len(cols) < 2:
        return pd.DataFrame()
    corr = df[cols].corr(method="pearson").round(3)
    corr.index = [thresholds_short(c) for c in corr.index]
    corr.columns = [thresholds_short(c) for c in corr.columns]
    return corr


def thresholds_short(column: str) -> str:
    return {"rsrp_dbm": "RSRP", "rsrq_db": "RSRQ", "sinr_db": "SINR"}.get(column, column)


__all__ = [
    "add_kpi_indicators",
    "kpi_stats",
    "dataset_summary",
    "per_dataset_table",
    "grade_share_table",
    "correlation_matrix",
    "grade_index_series",
]
