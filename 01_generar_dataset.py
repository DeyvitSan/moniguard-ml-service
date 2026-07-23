"""
MoniGuard - Paso 0 (REAL): Descarga de clima histórico real
------------------------------------------------------------
Reemplaza al dataset sintético. Usa la Historical Weather API de
Open-Meteo (/v1/archive) — datos reales de reanálisis (ERA5),
gratuita, sin API key, cobertura desde 1940.

Descarga ~2 años de clima diario REAL para los 9 municipios
cacaoteros de Chiapas (mismas coordenadas que DestinosCacao.lista
en Flutter), y arma el dataset con las 6 variables agronómicas.
"""

import time
import requests
import pandas as pd
from datetime import date, timedelta

# Mismas coordenadas que lib/core/constants/destinos_cacao.dart
MUNICIPIOS = [
    {"nombre": "Tapachula",    "region": "Soconusco", "lat": 14.9046, "lng": -92.2531},
    {"nombre": "Cacahoatán",   "region": "Soconusco", "lat": 14.9806, "lng": -92.1714},
    {"nombre": "Tuxtla Chico", "region": "Soconusco", "lat": 14.9286, "lng": -92.1538},
    {"nombre": "Huixtla",      "region": "Soconusco", "lat": 15.1389, "lng": -92.4664},
    {"nombre": "Mapastepec",   "region": "Soconusco", "lat": 15.4333, "lng": -92.9000},
    {"nombre": "Escuintla",    "region": "Soconusco", "lat": 15.3167, "lng": -92.6667},
    {"nombre": "Pichucalco",   "region": "Norte",     "lat": 17.5167, "lng": -93.1167},
    {"nombre": "Ixtacomitán",  "region": "Norte",     "lat": 17.5667, "lng": -93.2833},
    {"nombre": "Juárez",       "region": "Norte",     "lat": 17.7333, "lng": -93.1667},
]

# 2 años completos de historia, terminando hace 5 días (la Historical
# Weather API no cubre los últimos días muy recientes, esos van en la
# Forecast API con "past_days").
FECHA_FIN = date.today() - timedelta(days=5)
FECHA_INICIO = FECHA_FIN - timedelta(days=730)

DAILY_VARS = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "precipitation_hours",   # usamos esto para aproximar prob. de lluvia
    "cloud_cover_mean",
    "wind_speed_10m_max",
]

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"


def descargar_municipio(municipio: dict) -> pd.DataFrame:
    params = {
        "latitude": municipio["lat"],
        "longitude": municipio["lng"],
        "start_date": FECHA_INICIO.isoformat(),
        "end_date": FECHA_FIN.isoformat(),
        "daily": ",".join(DAILY_VARS),
        "timezone": "America/Mexico_City",
    }
    print(f"→ Descargando {municipio['nombre']} ({FECHA_INICIO} a {FECHA_FIN})...")
    resp = requests.get(BASE_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    daily = data["daily"]
    df = pd.DataFrame({
        "fecha": daily["time"],
        "temperatura": daily["temperature_2m_mean"],
        "humedad_relativa": daily["relative_humidity_2m_mean"],
        "precipitacion": daily["precipitation_sum"],
        # Probabilidad de lluvia aproximada: fracción de horas del día
        # con precipitación registrada, en escala 0-100.
        "prob_precipitacion": [
            round((h / 24) * 100, 1) for h in daily["precipitation_hours"]
        ],
        "nubosidad": daily["cloud_cover_mean"],
        "viento": daily["wind_speed_10m_max"],
    })
    df["municipio"] = municipio["nombre"]
    df["region"] = municipio["region"]
    return df


def main():
    dfs = []
    for municipio in MUNICIPIOS:
        try:
            df = descargar_municipio(municipio)
            dfs.append(df)
            print(f"  ✓ {len(df)} registros")
        except Exception as e:
            print(f"  ✗ Error con {municipio['nombre']}: {e}")
        time.sleep(1)  # ser amable con la API gratuita, sin abusar

    dataset = pd.concat(dfs, ignore_index=True)
    # Quita filas con datos faltantes (puede pasar en fechas muy recientes)
    dataset = dataset.dropna()

    dataset.to_csv("dataset_clima_real.csv", index=False)
    print(f"\n✓ Dataset REAL guardado: dataset_clima_real.csv")
    print(f"  Total de registros: {len(dataset)}")
    print(f"  Municipios: {dataset['municipio'].nunique()}")
    print(f"  Rango de fechas: {dataset['fecha'].min()} a {dataset['fecha'].max()}")
    print("\nEstadísticas descriptivas:")
    print(dataset[["temperatura", "humedad_relativa", "precipitacion",
                    "prob_precipitacion", "nubosidad", "viento"]].describe().round(2))


if __name__ == "__main__":
    main()