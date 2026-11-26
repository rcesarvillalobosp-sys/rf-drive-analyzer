"""Clasificacion de zonas problematicas mediante clustering espacial (DBSCAN).

Las muestras marcadas como problematicas se agrupan por proximidad geografica.
Cada grupo se caracteriza con estadisticas de KPI, se etiqueta con un tipo de
problema y se exporta como zona (CSV + GeoJSON) para mapas e informes.

El clustering usa la metrica haversine de scikit-learn, de modo que `eps` se
expresa directamente en metros.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from sklearn.cluster import DBSCAN

from .utils import EARTH_R_M, meters_per_degree

ZONE_TYPES_ES = {
    "coverage_hole": "Hueco de cobertura",
    "weak_coverage": "Cobertura debil",
    "pilot_pollution": "Contaminacion de pilotos",
    "severe_interference": "Interferencia severa",
    "quality_degradation": "Calidad degradada",
    "mixed_degradation": "Degradacion mixta",
    "handover_problem": "Handover problematico",
}

ZONE_ACTIONS_ES = {
    "coverage_hole": "Revisar ubicacion/azimut de sitio, altura de antena o necesidad de nuevo nodo. Verificar si es zona de exclusion (tunel, sótano).",
    "weak_coverage": "Ajustar potencia/tilt o anadir cobertura dirigida; validar RSRP tras optimizacion.",
    "pilot_pollution": "Revisar solapes y potencias de celdas vecinas; ajustar tilt/azimut para reducir celdas dominantes multiples.",
    "severe_interference": "Analizar interferencia intra/inter celda, PCI/PRACH y carga; revisar coordinacion de frecuencias.",
    "quality_degradation": "Revisar carga de celda, modulacion y posible overshoot; contrastar con horario de la medicion.",
    "mixed_degradation": "Requiere analisis detallado: revisar simultaneamente cobertura y calidad en la zona.",
    "handover_problem": "Revisar vecindades, histeresis/time-to-trigger y parametros de movilidad entre las celdas implicadas.",
}


def _hull_polygon(lat: np.ndarray, lon: np.ndarray, lat0: float) -> list[list[float]]:
    """Poligono convexo (lon, lat) de la nube de puntos; caja si no hay hull."""
    if len(lat) >= 3:
        m_lat, m_lon = meters_per_degree(lat0)
        x = lon * m_lon
        y = lat * m_lat
        try:
            hull = ConvexHull(np.column_stack([x, y]))
            verts = hull.vertices
            pts = [[float(lon[i]), float(lat[i])] for i in verts]
            pts.append(pts[0])
            return pts
        except (QhullError, ValueError):
            pass
    lon_min, lon_max = float(np.min(lon)), float(np.max(lon))
    lat_min, lat_max = float(np.min(lat)), float(np.max(lat))
    pad_lon = max((lon_max - lon_min) * 0.05, 3e-5)
    pad_lat = max((lat_max - lat_min) * 0.05, 3e-5)
    return [
        [lon_min - pad_lon, lat_min - pad_lat],
        [lon_max + pad_lon, lat_min - pad_lat],
        [lon_max + pad_lon, lat_max + pad_lat],
        [lon_min - pad_lon, lat_max + pad_lat],
        [lon_min - pad_lon, lat_min - pad_lat],
    ]


def _hull_area_m2(lat: np.ndarray, lon: np.ndarray) -> float:
    if len(lat) < 3:
        return 0.0
    m_lat, m_lon = meters_per_degree(float(np.mean(lat)))
    x = lon * m_lon
    y = lat * m_lat
    try:
        hull = ConvexHull(np.column_stack([x, y]))
        return float(hull.volume)  # en 2D, volume == area
    except (QhullError, ValueError):
        return float((x.max() - x.min()) * (y.max() - y.min()))


def _classify_zone(stats: dict[str, Any]) -> str:
    rsrp = stats.get("rsrp_media")
    rsrq = stats.get("rsrq_media")
    sinr = stats.get("sinr_media")
    sh = stats.get("share_rsrp_critica", 0.0)

    if rsrp is not None and rsrp < -115:
        return "coverage_hole"
    if rsrp is not None and rsrp < -105:
        return "weak_coverage"
    if sinr is not None and sinr < 0 and (rsrp is None or rsrp > -105):
        return "severe_interference"
    if sinr is not None and sinr < 5 and rsrp is not None and rsrp > -95:
        return "pilot_pollution"
    if rsrq is not None and rsrq < -16:
        return "quality_degradation"
    if sh > 0.4:
        return "coverage_hole"
    return "mixed_degradation"


def detect_problem_zones(
    df: pd.DataFrame,
    thresholds: dict,
    min_samples: int | None = None,
    eps_m: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Agrupa muestras problematicas y devuelve (zonas, muestras etiquetadas).

    `zonas` incluye geometria (GeoJSON), estadisticas, tipo y prioridad.
    `muestras` son las muestras problematicas con su `zone_id` asignado.
    """
    sp = thresholds["spatial"]
    eps_m = float(eps_m if eps_m is not None else sp["zone_eps_m"])
    min_samples = int(min_samples if min_samples is not None else sp["zone_min_samples"])

    required = {"problem", "latitude", "longitude"}
    if not required.issubset(df.columns):
        raise ValueError(f"Faltan columnas para clasificar zonas: {required - set(df.columns)}")

    problem = df[df["problem"].fillna(False)].copy()
    problem = problem.dropna(subset=["latitude", "longitude"])
    if problem.empty:
        return pd.DataFrame(), problem.assign(zone_id=pd.Series(dtype="string"))

    coords = np.radians(problem[["latitude", "longitude"]].to_numpy(dtype=float))
    labels = DBSCAN(
        eps=eps_m / EARTH_R_M,
        min_samples=min_samples,
        metric="haversine",
        algorithm="ball_tree",
    ).fit_predict(coords)
    problem["cluster"] = labels

    rows: list[dict[str, Any]] = []
    cluster_ids = sorted(i for i in set(labels) if i >= 0)
    for cid in cluster_ids:
        part = problem[problem["cluster"] == cid]
        lat = part["latitude"].to_numpy(dtype=float)
        lon = part["longitude"].to_numpy(dtype=float)
        lat0 = float(np.mean(lat))

        stats: dict[str, Any] = {
            "n_samples": int(len(part)),
            "lat_centro": round(float(np.mean(lat)), 6),
            "lon_centro": round(float(np.mean(lon)), 6),
            "lat_min": round(float(lat.min()), 6),
            "lat_max": round(float(lat.max()), 6),
            "lon_min": round(float(lon.min()), 6),
            "lon_max": round(float(lon.max()), 6),
            "area_m2": round(_hull_area_m2(lat, lon), 0),
            "severidad_media": round(float(part["severity"].mean()), 1),
            "severidad_max": round(float(part["severity"].max()), 1),
        }
        for kpi, short in (("rsrp_dbm", "rsrp"), ("rsrq_db", "rsrq"), ("sinr_db", "sinr")):
            values = pd.to_numeric(part.get(kpi), errors="coerce")
            stats[f"{short}_media"] = round(float(values.mean()), 1) if values.notna().any() else None
            stats[f"{short}_mediana"] = round(float(values.median()), 1) if values.notna().any() else None
            grade_col = f"grade_{short}"
            if grade_col in part.columns:
                stats[f"share_{short}_critica"] = float((part[grade_col] == "critica").mean())
        stats["share_rsrp_critica"] = stats.get("share_rsrp_critica", 0.0)

        if "pci" in part.columns and part["pci"].notna().any():
            top = part["pci"].value_counts().head(3)
            stats["pcis"] = ", ".join(str(int(p)) for p in top.index)
        else:
            stats["pcis"] = ""
        if "cell_id" in part.columns and part["cell_id"].notna().any():
            stats["celdas"] = ", ".join(str(c) for c in part["cell_id"].dropna().unique()[:3])
        else:
            stats["celdas"] = ""
        if "handover_event" in part.columns:
            stats["handover_eventos"] = int(part["handover_event"].sum())
        if "handover_problem" in part.columns:
            stats["handover_problemas"] = int(part["handover_problem"].sum())

        zone_type = _classify_zone(stats)
        if stats.get("handover_problemas", 0) >= 3 and zone_type in {"mixed_degradation", "quality_degradation"}:
            zone_type = "handover_problem"

        stats["tipo"] = zone_type
        stats["tipo_es"] = ZONE_TYPES_ES[zone_type]
        stats["accion_recomendada"] = ZONE_ACTIONS_ES[zone_type]
        stats["radio_m"] = round(
            float(max(
                np.ptp(lat) * meters_per_degree(lat0)[0],
                np.ptp(lon) * meters_per_degree(lat0)[1],
            ) / 2.0), 1)
        # Impacto = severidad media ponderada por cantidad de muestras afectadas.
        stats["impacto"] = round(stats["severidad_media"] * (1.0 + math.log10(max(stats["n_samples"], 1))), 1)
        stats["prioridad"] = "alta" if stats["severidad_media"] >= 60 else ("media" if stats["severidad_media"] >= 40 else "baja")
        stats["geometria"] = _hull_polygon(lat, lon, lat0)
        rows.append({"cluster": cid, **stats})

    zones = pd.DataFrame(rows)
    if zones.empty:
        return zones, problem.assign(zone_id=pd.Series(dtype="string"))

    zones = zones.sort_values(["impacto", "n_samples"], ascending=False).reset_index(drop=True)
    zones.insert(0, "zone_id", [f"Z-{i + 1:02d}" for i in range(len(zones))])
    mapping = dict(zip(zones["cluster"], zones["zone_id"]))
    problem["zone_id"] = problem["cluster"].map(mapping).astype("string")
    problem.loc[problem["zone_id"].isna(), "zone_id"] = "ruido"
    return zones, problem


def zones_to_geojson(zones: pd.DataFrame) -> dict:
    """FeatureCollection con un feature por zona (poligono + propiedades)."""
    features = []
    for _, row in zones.iterrows():
        geom = row.get("geometria")
        if not isinstance(geom, list) or len(geom) < 4:
            continue
        props = {
            k: v for k, v in row.items()
            if k != "geometria" and not isinstance(v, (list, dict))
        }
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [geom]},
                "properties": props,
            }
        )
    return {"type": "FeatureCollection", "features": features}


def zone_summary_for_report(zones: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """Tabla compacta en espanol para el informe PDF."""
    if zones.empty:
        return pd.DataFrame()
    cols = {
        "zone_id": "Zona",
        "tipo_es": "Tipo",
        "prioridad": "Prioridad",
        "n_samples": "Muestras",
        "radio_m": "Radio (m)",
        "rsrp_media": "RSRP med. (dBm)",
        "sinr_media": "SINR med. (dB)",
        "severidad_media": "Severidad",
        "pcis": "PCI",
    }
    table = zones.head(top)[list(cols)].rename(columns=cols)
    return table
