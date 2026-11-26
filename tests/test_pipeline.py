import json
from pathlib import Path

import pandas as pd

from rfdrive.__main__ import analizar, generar_ejemplo
from rfdrive.config import grade_series, load_thresholds
from rfdrive.ingest import build_column_map
from rfdrive.utils import haversine_m


def test_haversine_un_grado_de_latitud():
    assert abs(haversine_m(0, 0, 1, 0) - 111_195) < 50


def test_alias_de_columnas():
    m = build_column_map(["Lat", "Longitud", "RSRP (dBm)", "SINR"])
    assert m["latitude"] == "Lat" and m["longitude"] == "Longitud"
    assert m["rsrp_dbm"] == "RSRP (dBm)" and m["sinr_db"] == "SINR"


def test_niveles_rsrp():
    th = load_thresholds()
    g = grade_series(pd.Series([-80.0, -100.0, -120.0]), "rsrp_dbm", th)
    assert list(g) == ["excelente", "regular", "critica"]


def test_pipeline_completo(tmp_path: Path):
    csv = generar_ejemplo(tmp_path / "ruta.csv", muestras=900)
    r = analizar([csv], tmp_path / "out")
    assert r["ingesta"]["rows_out"] == 900
    assert r["zonas"] >= 1
    gj = json.loads((tmp_path / "out" / "zonas_problema.geojson").read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection" and gj["features"]
