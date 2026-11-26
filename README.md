# RF Drive Analyzer

Análisis de mediciones de **drive test / walk test LTE**: importación tolerante de CSV, clasificación de
RSRP, RSRQ y SINR por niveles, detección de **zonas problemáticas** por clustering geográfico (DBSCAN con
métrica haversine) con diagnóstico y acción sugerida, y análisis de **handover** (tardío, prematuro,
ping-pong, tormentas, handovers perdidos y posibles conflictos de PCI).

**Documento de presentación:** [docs/RF-Drive-Analyzer.pdf](docs/RF-Drive-Analyzer.pdf)

## Uso

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt        # Linux: .venv/bin/pip
python -m rfdrive ejemplo data/examples/recorrido_ejemplo.csv     # recorrido sintético de prueba
python -m rfdrive analizar data/examples/recorrido_ejemplo.csv --salida outputs/ejemplo
python -m pytest -q tests
```

Salidas: `muestras.csv` (con niveles e índice de severidad), `estadisticas_kpi.csv`, `zonas_problema.csv/.geojson`,
`handover_*.csv`, `handover_hotspots.geojson` y `resumen.json` (incluye huellas SHA-256 del archivo y de los umbrales).

## Estructura

| Archivo | Función |
|---|---|
| `rfdrive/ingest.py` | Importación: alias de columnas, separadores, codificaciones, unidades, límites de plausibilidad e informe de ingesta |
| `rfdrive/kpis.py` | Niveles por KPI, índice de severidad, estadísticas y correlaciones |
| `rfdrive/classify.py` | Zonas problemáticas (DBSCAN), envolvente convexa, tipo de problema y acción sugerida |
| `rfdrive/handover.py` | Eventos de handover sobre la secuencia de PCI servidor y focos de eventos |
| `config/thresholds.json` | Umbrales configurables (referencia de ingeniería, no normativos) |
| `config/column_aliases.json` | Nombres de columna aceptados |

## Limitaciones

Las reglas de handover son heurísticas y no sustituyen a la traza de señalización del operador (RRC/X2).
El recorrido de ejemplo es sintético (modelo log-distancia con sombra correlacionada); no representa una red real.

---

Autor: **Ricardo Villalobos Perez** · Ingeniería de Telecomunicaciones
