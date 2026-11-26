"""Identificacion de posibles zonas de handover problematico.

El analisis se apoya en la secuencia de PCI servidor a lo largo del recorrido
(orden temporal). Se detectan:

* handovers tardios: el PCI cambia cuando el servidor ya esta muy debil;
* handovers prematuros: el cambio ocurre sin ventaja clara del destino;
* ping-pong: A->B->A en poco tiempo y poca distancia;
* tormentas de handover: muchos handovers en una ventana corta;
* handovers perdidos: tramos largos con servidor muy debil y sin cambio de PCI;
* posibles conflictos de PCI (mismo PCI en celdas distintas o muy alejadas);
* zonas calientes (clusters) donde se concentran los eventos problematicos.

Todas las reglas son heuristicas, configurables en `config/thresholds.json`, y
se documentan en el informe. No sustituyen a la traza de senalizacion del
operador (RRC/X2), que es la fuente autoritativa.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN

from .utils import EARTH_R_M, meters_per_degree

HANDOVER_TYPES_ES = {
    "pingpong": "Ping-pong",
    "late": "Handover tardio",
    "early": "Handover prematuro",
    "storm": "Tormenta de handover",
    "missing": "Posible handover perdido",
}


def _median_window(values: pd.Series, end: int, size: int, backwards: bool) -> float:
    if backwards:
        chunk = values.iloc[max(0, end - size + 1): end + 1]
    else:
        chunk = values.iloc[end: min(len(values), end + size)]
    chunk = pd.to_numeric(chunk, errors="coerce").dropna()
    return float(chunk.median()) if not chunk.empty else float("nan")


def _events_for_dataset(part: pd.DataFrame, ho_cfg: dict) -> pd.DataFrame:
    """Extrae los eventos de handover de un dataset (ya ordenado en el tiempo)."""
    if "pci" not in part.columns or part["pci"].isna().sum() == len(part):
        return pd.DataFrame()

    work = part.loc[part["pci"].notna()].copy()
    work["_orig_index"] = work.index
    work = work.sort_values("elapsed_s", kind="stable").reset_index(drop=True)
    work["pci"] = work["pci"].astype(int)
    changes = work["pci"].ne(work["pci"].shift()) & work["pci"].shift().notna()
    idxs = np.flatnonzero(changes.to_numpy())
    if len(idxs) == 0:
        return pd.DataFrame()

    rsrp = work["rsrp_dbm"] if "rsrp_dbm" in work.columns else pd.Series(np.nan, index=work.index)
    window = 3
    rows = []
    for k, i in enumerate(idxs):
        pci_from = int(work["pci"].iloc[i - 1])
        pci_to = int(work["pci"].iloc[i])
        rsrp_from = _median_window(rsrp, i - 1, window, backwards=True)
        rsrp_to = _median_window(rsrp, i, window, backwards=False)
        rows.append(
            {
                "event_idx": k + 1,
                "row_index": int(work["_orig_index"].iloc[i]),
                "sample_idx": int(work["sample_idx"].iloc[i]),
                "elapsed_s": float(work["elapsed_s"].iloc[i]),
                "elapsed_min": round(float(work["elapsed_s"].iloc[i]) / 60.0, 3),
                "latitude": float(work["latitude"].iloc[i]),
                "longitude": float(work["longitude"].iloc[i]),
                "distance_m": float(work["distance_m"].iloc[i]) if "distance_m" in work else np.nan,
                "pci_from": pci_from,
                "pci_to": pci_to,
                "rsrp_from": rsrp_from,
                "rsrp_to": rsrp_to,
                "delta_db": (rsrp_to - rsrp_from) if not (math.isnan(rsrp_from) or math.isnan(rsrp_to)) else np.nan,
                "speed_kmh": float(work["speed_kmh"].iloc[i]) if "speed_kmh" in work else np.nan,
                "cell_from": str(work["cell_id"].iloc[i - 1]) if "cell_id" in work.columns and pd.notna(work["cell_id"].iloc[i - 1]) else "",
                "cell_to": str(work["cell_id"].iloc[i]) if "cell_id" in work.columns and pd.notna(work["cell_id"].iloc[i]) else "",
            }
        )
    events = pd.DataFrame(rows)
    if events.empty:
        return events

    # --- Handover tardio / prematuro -------------------------------------
    events["late_handover"] = events["rsrp_from"] < float(ho_cfg["late_handover_serving_rsrp_dbm"])
    events["early_handover"] = (
        (events["rsrp_from"] > -90.0)
        & (events["delta_db"] < 1.0)
    )

    # --- Ping-pong --------------------------------------------------------
    events["pingpong"] = False
    win = float(ho_cfg["pingpong_window_s"])
    rad = float(ho_cfg["pingpong_radius_m"])
    max_ev = int(ho_cfg["pingpong_max_events"])
    lat = events["latitude"].to_numpy()
    lon = events["longitude"].to_numpy()
    for i in range(len(events)):
        for j in range(i + 1, min(len(events), i + max_ev + 1)):
            if events["elapsed_s"].iloc[j] - events["elapsed_s"].iloc[i] > win:
                break
            if (events["pci_from"].iloc[j] == events["pci_to"].iloc[i]
                    and events["pci_to"].iloc[j] == events["pci_from"].iloc[i]):
                # Distancia entre ambos eventos (haversine simple).
                dlat = math.radians(lat[j] - lat[i])
                dlon = math.radians(lon[j] - lon[i])
                a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat[i])) * math.cos(math.radians(lat[j])) * math.sin(dlon / 2) ** 2
                dist = 2 * EARTH_R_M * math.asin(min(1.0, math.sqrt(a)))
                if dist <= rad:
                    events.loc[i, "pingpong"] = True
                    events.loc[j, "pingpong"] = True

    # --- Tormenta de handover --------------------------------------------
    events["storm"] = False
    sw = float(ho_cfg["storm_window_s"])
    min_ho = int(ho_cfg["storm_min_handovers"])
    t = events["elapsed_s"].to_numpy()
    left = 0
    for right in range(len(events)):
        while t[right] - t[left] > sw:
            left += 1
        if right - left + 1 >= min_ho:
            events.loc[left:right, "storm"] = True

    events["handover_problem"] = events[["late_handover", "early_handover", "pingpong", "storm"]].any(axis=1)
    return events


def _missing_handover_events(part: pd.DataFrame, ho_cfg: dict) -> pd.DataFrame:
    """Tramos con servidor muy debil y sin cambio de PCI (posible vecindad faltante)."""
    if "pci" not in part.columns or part["pci"].isna().all() or "rsrp_dbm" not in part.columns:
        return pd.DataFrame()
    work = part.sort_values("elapsed_s", kind="stable").reset_index(drop=True)
    weak = (pd.to_numeric(work["rsrp_dbm"], errors="coerce") < float(ho_cfg["late_handover_serving_rsrp_dbm"]))
    pci = work["pci"]
    grp = (weak.ne(weak.shift()) | pci.ne(pci.shift())).cumsum()
    rows = []
    for _, seg in work.groupby(grp, sort=True):
        if len(seg) < int(ho_cfg["missing_handover_min_samples"]):
            continue
        if not bool(pd.to_numeric(seg["rsrp_dbm"], errors="coerce").lt(
                float(ho_cfg["late_handover_serving_rsrp_dbm"])).all()):
            continue
        rows.append(
            {
                "event_idx": np.nan,
                "sample_idx": int(seg["sample_idx"].iloc[len(seg) // 2]),
                "elapsed_s": float(seg["elapsed_s"].iloc[0]),
                "elapsed_min": round(float(seg["elapsed_s"].iloc[0]) / 60.0, 3),
                "latitude": float(seg["latitude"].mean()),
                "longitude": float(seg["longitude"].mean()),
                "distance_m": float(seg["distance_m"].iloc[0]) if "distance_m" in seg else np.nan,
                "pci_from": int(seg["pci"].iloc[0]),
                "pci_to": int(seg["pci"].iloc[0]),
                "rsrp_from": float(pd.to_numeric(seg["rsrp_dbm"], errors="coerce").median()),
                "rsrp_to": float(pd.to_numeric(seg["rsrp_dbm"], errors="coerce").median()),
                "delta_db": np.nan,
                "speed_kmh": float(seg["speed_kmh"].median()) if "speed_kmh" in seg else np.nan,
                "cell_from": "",
                "cell_to": "",
                "late_handover": False,
                "early_handover": False,
                "pingpong": False,
                "storm": False,
                "handover_problem": True,
                "missing_handover": True,
                "n_samples": int(len(seg)),
            }
        )
    return pd.DataFrame(rows)


def _hotspots(events: pd.DataFrame, ho_cfg: dict) -> pd.DataFrame:
    bad = events[events["handover_problem"]].copy()
    bad = bad.dropna(subset=["latitude", "longitude"])
    if bad.empty:
        return pd.DataFrame()
    eps = float(ho_cfg["hotspot_eps_m"])
    min_ev = int(ho_cfg["hotspot_min_events"])
    coords = np.radians(bad[["latitude", "longitude"]].to_numpy(dtype=float))
    labels = DBSCAN(eps=eps / EARTH_R_M, min_samples=min_ev, metric="haversine", algorithm="ball_tree").fit_predict(coords)
    bad["cluster"] = labels

    rows = []
    for cid in sorted(i for i in set(labels) if i >= 0):
        part = bad[bad["cluster"] == cid]
        lat = part["latitude"].to_numpy(dtype=float)
        lon = part["longitude"].to_numpy(dtype=float)
        lat0 = float(lat.mean())
        m_lat, m_lon = meters_per_degree(lat0)
        tipos = []
        if part["pingpong"].any():
            tipos.append("ping-pong")
        if part["late_handover"].any():
            tipos.append("tardio")
        if part["early_handover"].any():
            tipos.append("prematuro")
        if part["storm"].any():
            tipos.append("tormenta")
        if "missing_handover" in part.columns and part["missing_handover"].any():
            tipos.append("perdido")
        pcis = sorted(set(part["pci_from"]).union(set(part["pci_to"])))
        severity = (
            2.0 * int(part["pingpong"].sum())
            + 1.5 * int(part["late_handover"].sum())
            + 1.0 * int(part["early_handover"].sum())
            + 2.0 * int(part["storm"].sum())
            + 2.5 * int(part.get("missing_handover", pd.Series(False, index=part.index)).sum())
        )
        pct_problem = float(len(part) / max(int(part["n_samples"].sum()) if "n_samples" in part else len(part), 1))
        rows.append(
            {
                "hotspot_id": None,
                "n_eventos": int(len(part)),
                "tipos": ", ".join(tipos),
                "pcis": ", ".join(str(int(p)) for p in pcis[:6]),
                "lat_centro": round(float(lat.mean()), 6),
                "lon_centro": round(float(lon.mean()), 6),
                "radio_m": round(float(max(np.ptp(lat) * m_lat, np.ptp(lon) * m_lon) / 2.0), 1),
                "indice_gravedad": round(severity, 1),
                "prioridad": "alta" if severity >= 6 else ("media" if severity >= 3 else "baja"),
                "muestras_afectadas": int(part["n_samples"].sum()) if "n_samples" in part else int(len(part)),
                "geometria": _hull(lat, lon, lat0),
            }
        )
    hotspots = pd.DataFrame(rows)
    if hotspots.empty:
        return hotspots
    hotspots = hotspots.sort_values(["indice_gravedad", "n_eventos"], ascending=False).reset_index(drop=True)
    hotspots["hotspot_id"] = [f"H-{i + 1:02d}" for i in range(len(hotspots))]
    hotspots = hotspots[["hotspot_id", "n_eventos", "tipos", "prioridad", "indice_gravedad",
                         "lat_centro", "lon_centro", "radio_m", "pcis", "muestras_afectadas", "geometria"]]
    return hotspots


def _hull(lat: np.ndarray, lon: np.ndarray, lat0: float) -> list[list[float]]:
    if len(lat) < 3:
        pad = 4e-5
        return [
            [float(lon.min() - pad), float(lat.min() - pad)],
            [float(lon.max() + pad), float(lat.min() - pad)],
            [float(lon.max() + pad), float(lat.max() + pad)],
            [float(lon.min() - pad), float(lat.max() + pad)],
            [float(lon.min() - pad), float(lat.min() - pad)],
        ]
    m_lat, m_lon = meters_per_degree(lat0)
    try:
        hull = ConvexHull(np.column_stack([lon * m_lon, lat * m_lat]))
        pts = [[float(lon[i]), float(lat[i])] for i in hull.vertices]
        pts.append(pts[0])
        return pts
    except (QhullError, ValueError):
        return _hull(lat[:2], lon[:2], lat0) if len(lat) >= 2 else []


def _pci_flags(part: pd.DataFrame, ho_cfg: dict) -> pd.DataFrame:
    """Posibles conflictos de PCI: mismo PCI en celdas distintas o muy alejadas."""
    if "pci" not in part.columns or part["pci"].isna().all():
        return pd.DataFrame()
    work = part.dropna(subset=["pci", "latitude", "longitude"])
    if work.empty:
        return pd.DataFrame()
    min_dist = float(ho_cfg["pci_confusion_min_distance_m"])
    rows = []
    for pci, grp in work.groupby(work["pci"].astype(int), sort=True):
        lat = grp["latitude"].to_numpy(dtype=float)
        lon = grp["longitude"].to_numpy(dtype=float)
        n_cells = int(grp["cell_id"].nunique()) if "cell_id" in grp.columns else 0
        span = 0.0
        if len(lat) > 1:
            m_lat, m_lon = meters_per_degree(float(lat.mean()))
            span = float(pdist(np.column_stack([lat * m_lat, lon * m_lon])).max())
        reason = []
        if n_cells >= 2:
            reason.append("mismo PCI con varios cell_id")
        if span >= min_dist:
            reason.append(f"mismo PCI a {span / 1000:.1f} km")
        if reason:
            rows.append(
                {
                    "pci": int(pci),
                    "n_muestras": int(len(grp)),
                    "n_celdas": n_cells,
                    "extension_m": round(span, 0),
                    "observacion": "; ".join(reason),
                }
            )
    return pd.DataFrame(rows)


def analyze_handovers(df: pd.DataFrame, thresholds: dict) -> dict[str, Any]:
    """Ejecuta el analisis completo y devuelve eventos, hotspots, metricas y avisos."""
    ho_cfg = thresholds["handover"]
    if "pci" not in df.columns or df["pci"].isna().all():
        return {
            "events": pd.DataFrame(),
            "hotspots": pd.DataFrame(),
            "pci_flags": pd.DataFrame(),
            "metrics": {"disponible": False, "motivo": "El dataset no incluye columna PCI."},
            "per_dataset": pd.DataFrame(),
        }

    all_events: list[pd.DataFrame] = []
    all_per_ds: list[dict] = []
    groups = df.groupby("dataset_id", sort=True) if "dataset_id" in df.columns else [("dataset", df)]
    for ds, part in groups:
        part = part.sort_values("elapsed_s", kind="stable")
        events = _events_for_dataset(part, ho_cfg)
        missing = _missing_handover_events(part, ho_cfg)
        if not missing.empty:
            missing["missing_handover"] = True
            if not events.empty:
                events["missing_handover"] = False
            events = pd.concat([events, missing], ignore_index=True, sort=False)
        if events.empty:
            all_per_ds.append({"dataset_id": ds, "handovers": 0})
            continue
        events["dataset_id"] = ds
        for col in ("handover_problem", "late_handover", "early_handover", "pingpong", "storm"):
            events[col] = events[col].fillna(False).astype(bool)
        if "missing_handover" not in events.columns:
            events["missing_handover"] = False
        events["missing_handover"] = events["missing_handover"].fillna(False).astype(bool)

        distance_km = float(part["distance_m"].max() / 1000.0) if "distance_m" in part else 0.0
        duration_min = float((part["elapsed_s"].max() - part["elapsed_s"].min()) / 60.0)
        n_real = int((~events["missing_handover"]).sum())
        all_per_ds.append(
            {
                "dataset_id": ds,
                "handovers": n_real,
                "handover_por_km": round(n_real / distance_km, 2) if distance_km > 0.05 else np.nan,
                "handover_por_min": round(n_real / duration_min, 2) if duration_min > 0.05 else np.nan,
                "pingpong_eventos": int(events["pingpong"].sum()),
                "tardios": int(events["late_handover"].sum()),
                "prematuros": int(events["early_handover"].sum()),
                "tormentas": int(events["storm"].sum()),
                "perdidos": int(events["missing_handover"].sum()),
                "eventos_problematicos": int(events["handover_problem"].sum()),
                "pct_problematicos": round(float(events["handover_problem"].mean() * 100.0), 1),
                "pci_distintos": int(part["pci"].nunique()),
            }
        )
        all_events.append(events)

    events = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
    per_dataset = pd.DataFrame(all_per_ds)
    hotspots = _hotspots(events, ho_cfg) if not events.empty else pd.DataFrame()
    pci_flags = pd.concat(
        [_pci_flags(part, ho_cfg) for _, part in groups], ignore_index=True
    ) if "pci" in df.columns else pd.DataFrame()

    n_events = int(len(events[events.get("missing_handover", False) == False])) if not events.empty else 0
    total_km = float(df.groupby("dataset_id")["distance_m"].max().sum() / 1000.0) if "distance_m" in df.columns else 0.0
    total_min = float((df["elapsed_s"].max() - df["elapsed_s"].min()) / 60.0) if "elapsed_s" in df.columns else 0.0
    metrics = {
        "disponible": not events.empty,
        "handovers_totales": n_events,
        "handovers_por_km": round(n_events / total_km, 2) if total_km > 0.05 else None,
        "handovers_por_min": round(n_events / total_min, 2) if total_min > 0.05 else None,
        "eventos_pingpong": int(events["pingpong"].sum()) if not events.empty else 0,
        "eventos_tardios": int(events["late_handover"].sum()) if not events.empty else 0,
        "eventos_prematuros": int(events["early_handover"].sum()) if not events.empty else 0,
        "eventos_tormenta": int(events["storm"].sum()) if not events.empty else 0,
        "eventos_perdidos": int(events["missing_handover"].sum()) if not events.empty else 0,
        "eventos_problematicos": int(events["handover_problem"].sum()) if not events.empty else 0,
        "pct_problematicos": round(float(events["handover_problem"].mean() * 100.0), 1) if not events.empty else None,
        "zonas_problematicas": int(len(hotspots)),
        "pci_con_posible_conflicto": int(len(pci_flags)),
        "reglas": {
            "histeresis_referencia_db": ho_cfg["hysteresis_db"],
            "pingpong_ventana_s": ho_cfg["pingpong_window_s"],
            "pingpong_radio_m": ho_cfg["pingpong_radius_m"],
            "tardio_rsrp_dbm": ho_cfg["late_handover_serving_rsrp_dbm"],
            "tormenta_ventana_s": ho_cfg["storm_window_s"],
            "tormenta_min_handovers": ho_cfg["storm_min_handovers"],
        },
    }
    return {
        "events": events,
        "hotspots": hotspots,
        "pci_flags": pci_flags,
        "metrics": metrics,
        "per_dataset": per_dataset,
    }


def hotspots_to_geojson(hotspots: pd.DataFrame) -> dict:
    features = []
    for _, row in hotspots.iterrows():
        geom = row.get("geometria")
        if not isinstance(geom, list) or len(geom) < 4:
            continue
        props = {k: v for k, v in row.items() if k != "geometria" and not isinstance(v, (list, dict))}
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [geom]},
                "properties": props,
            }
        )
    return {"type": "FeatureCollection", "features": features}
