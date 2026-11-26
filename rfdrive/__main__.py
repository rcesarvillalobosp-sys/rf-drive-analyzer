"""Línea de comandos de RF Drive Analyzer.

    python -m rfdrive ejemplo datos/ejemplo.csv
    python -m rfdrive analizar datos/ejemplo.csv [otro.csv ...] --salida outputs/
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .classify import detect_problem_zones, zones_to_geojson
from .config import load_thresholds, thresholds_fingerprint
from .handover import analyze_handovers, hotspots_to_geojson
from .ingest import ingest_sources
from .kpis import add_kpi_indicators, dataset_summary, kpi_stats
from .utils import iso_now, write_json


def generar_ejemplo(destino: Path, muestras: int = 1800, semilla: int = 7) -> Path:
    """Recorrido sintético (1 muestra/s) por tres celdas con un tramo de sombra y una zona de interferencia.

    Los valores se calculan con un modelo log-distancia simple; sirven para probar la herramienta,
    no representan una red real.
    """
    rng = np.random.default_rng(semilla)
    lat0, lon0 = -16.3989, -71.5350  # Arequipa (referencia geográfica del ejemplo)
    t = np.arange(muestras)
    ang = 2 * math.pi * t / muestras
    lat = lat0 + 0.018 * np.sin(ang) + rng.normal(0, 2e-5, muestras)
    lon = lon0 + 0.025 * np.cos(ang) + rng.normal(0, 2e-5, muestras)
    celdas = {101: (lat0 + 0.015, lon0 + 0.012), 202: (lat0 - 0.016, lon0 + 0.010), 303: (lat0, lon0 - 0.026)}
    def suave(sigma: float) -> np.ndarray:  # sombra lognormal correlacionada (~60 m)
        k = np.ones(60) / 60
        return np.convolve(rng.normal(0, sigma * 7.7, muestras + 59), k, mode="valid")

    rsrp_por_celda = []
    for pci, (la, lo) in celdas.items():
        d = np.hypot((lat - la) * 111_000, (lon - lo) * 106_700) + 30
        rsrp_por_celda.append(12 - 35 * np.log10(d) + suave(4))
    rsrp_m = np.vstack(rsrp_por_celda)
    serv = np.empty(muestras, dtype=int)
    serv[0] = rsrp_m[:, 0].argmax()
    for i in range(1, muestras):  # handover con histéresis de 3 dB y TTT de 3 s
        mejor = rsrp_m[:, i].argmax()
        ok = i >= 3 and all(rsrp_m[mejor, j] > rsrp_m[serv[i - 1], j] + 3 for j in range(i - 2, i + 1))
        serv[i] = mejor if ok else serv[i - 1]
    pcis = np.array(list(celdas))[serv]
    rsrp = rsrp_m[serv, t] + rng.normal(0, 1.5, muestras)
    sombra = (t > 0.30 * muestras) & (t < 0.36 * muestras)
    rsrp[sombra] -= 22
    segunda = np.log10(np.sum(10 ** (rsrp_m / 10), axis=0) - 10 ** (rsrp_m[serv, t] / 10)) * 10
    interf = (t > 0.70 * muestras) & (t < 0.76 * muestras)
    sinr = np.clip(rsrp - 10 * np.log10(10 ** (segunda / 10) + 10 ** (-108 / 10)) + rng.normal(0, 1.5, muestras), -12, 30)
    sinr[interf] -= 9
    rsrq = np.clip(-6 - 0.35 * np.maximum(0, 15 - sinr) + rng.normal(0, 1, muestras), -25, -3)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-11-20 10:00:00", periods=muestras, freq="s").strftime("%Y-%m-%d %H:%M:%S"),
        "lat": lat.round(6), "lon": lon.round(6),
        "RSRP (dBm)": rsrp.round(1), "RSRQ (dB)": rsrq.round(1), "SINR (dB)": sinr.round(1),
        "PCI": pcis, "Band": 28, "Tech": "LTE", "Speed": np.round(30 + rng.normal(0, 5, muestras), 1),
    })
    destino.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destino, index=False)
    return destino


def analizar(archivos: list[Path], salida: Path, umbrales: Path | None = None) -> dict:
    th = load_thresholds(umbrales)
    data, ingesta = ingest_sources(archivos)
    data = add_kpi_indicators(data, th)
    zonas, muestras_zona = detect_problem_zones(data, th)
    ho = analyze_handovers(data, th)

    salida.mkdir(parents=True, exist_ok=True)
    data.to_csv(salida / "muestras.csv", index=False)
    kpi_stats(data, th).to_csv(salida / "estadisticas_kpi.csv")
    zonas_csv = zonas.drop(columns=[c for c in zonas.columns if c in ("geometry", "polygon")], errors="ignore")
    zonas_csv.to_csv(salida / "zonas_problema.csv", index=False)
    write_json(salida / "zonas_problema.geojson", zones_to_geojson(zonas))
    for nombre in ("events", "hotspots", "pci_flags"):
        if isinstance(ho.get(nombre), pd.DataFrame) and len(ho[nombre]):
            ho[nombre].drop(columns=["polygon"], errors="ignore").to_csv(salida / f"handover_{nombre}.csv", index=False)
    if isinstance(ho.get("hotspots"), pd.DataFrame) and len(ho["hotspots"]):
        write_json(salida / "handover_hotspots.geojson", hotspots_to_geojson(ho["hotspots"]))
    resumen = {
        "generado": iso_now(),
        "umbrales_sha": thresholds_fingerprint(th),
        "ingesta": ingesta,
        "resumen": dataset_summary(data, th),
        "zonas": int(len(zonas)),
        "muestras_en_zonas": int(len(muestras_zona)),
        "handover": ho.get("metrics", {}),
    }
    write_json(salida / "resumen.json", resumen)
    return resumen


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="rfdrive", description="Análisis de drive test LTE")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("ejemplo", help="genera un recorrido sintético de prueba")
    e.add_argument("destino", type=Path)
    a = sub.add_parser("analizar", help="analiza uno o varios CSV de mediciones")
    a.add_argument("archivos", type=Path, nargs="+")
    a.add_argument("--salida", type=Path, default=Path("outputs"))
    a.add_argument("--umbrales", type=Path, default=None, help="JSON de umbrales propio")
    args = ap.parse_args(argv)
    if args.cmd == "ejemplo":
        print(f"Recorrido sintético: {generar_ejemplo(args.destino)}")
        return
    r = analizar(args.archivos, args.salida, args.umbrales)
    ing = r["ingesta"]
    print(f"Muestras: {ing['rows_out']} de {ing['rows_in']}  ·  distancia: {ing['distance_m'] / 1000:.2f} km")
    print(f"Zonas problemáticas: {r['zonas']}  ·  muestras en zonas: {r['muestras_en_zonas']}")
    ho = r["handover"]
    if ho.get("disponible", True):
        print("Handover:", {k: v for k, v in ho.items() if isinstance(v, (int, float))})
    print(f"Resultados en: {args.salida.resolve()}")


if __name__ == "__main__":
    main()
