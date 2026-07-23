# MoniGuard - Microservicio de Predicción de Riesgo (ML)

Pipeline completo: K-Means (perfilado) -> clasificador supervisado -> FastAPI.

## Orden de ejecución (una sola vez, para entrenar)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python 01_generar_dataset.py
python 02_kmeans_perfilado.py
python 03_etiquetar_y_entrenar.py
```

Esto genera `modelo_riesgo_moniliasis.pkl` — el modelo ya entrenado.

## Levantar el microservicio (esto sí corre siempre, como los otros)

```powershell
uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

## Probar

```powershell
curl http://localhost:8001/health

curl -X POST http://localhost:8001/predict -H "Content-Type: application/json" -d "{\"temperatura\": 26.5, \"humedad_relativa\": 89, \"precipitacion\": 30, \"prob_precipitacion\": 80, \"nubosidad\": 78, \"viento\": 6}"
```

Documentación interactiva (Swagger): http://localhost:8001/docs
