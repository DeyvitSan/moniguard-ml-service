"""
MoniGuard - Microservicio de predicción de riesgo de moniliasis
------------------------------------------------------------------
Carga el modelo ganador (Random Forest o XGBoost, decidido en el
entrenamiento) y lo sirve en producción. Soporta ambos tipos de
modelo, ya que el ganador puede cambiar entre reentrenamientos.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
from analisis_texto.zero_shot import analizar_texto_bitacora

app = FastAPI(
    title="MoniGuard - Servicio de Predicción de Riesgo",
    description="Clasifica el riesgo de moniliasis a partir de variables climáticas.",
    version="2.0.0",
)

try:
    bundle = joblib.load("modelo_riesgo_moniliasis.pkl")
    scaler = bundle["scaler"]
    clasificador = bundle["clasificador"]
    label_encoder = bundle.get("label_encoder")  # None si es Random Forest
    tipo_modelo = bundle.get("tipo_modelo", "RandomForest")
    FEATURES = bundle["features"]
except FileNotFoundError:
    raise RuntimeError(
        "No se encontró modelo_riesgo_moniliasis.pkl. "
        "Corre primero los scripts 01, 02 y 03."
    )


class ClimaInput(BaseModel):
    temperatura: float = Field(..., description="°C")
    humedad_relativa: float = Field(..., description="%")
    precipitacion: float = Field(..., description="mm")
    prob_precipitacion: float = Field(0.0, description="% (0-100)")
    nubosidad: float = Field(0.0, description="% (0-100)")
    viento: float = Field(0.0, description="km/h")


class RiesgoOutput(BaseModel):
    nivel: str
    porcentaje: int
    descripcion: str
    probabilidades: dict
    modelo_usado: str

class TextoInput(BaseModel):
    texto: str


class AnalisisTextoOutput(BaseModel):
    etiqueta: str | None
    confianza: float | None
    todas_las_probabilidades: dict | None


@app.post("/analizar-texto", response_model=AnalisisTextoOutput)
def analizar_texto(datos: TextoInput):
    try:
        resultado = analizar_texto_bitacora(datos.texto)
        if resultado is None:
            return AnalisisTextoOutput(
                etiqueta=None, confianza=None, todas_las_probabilidades=None
            )
        return AnalisisTextoOutput(**resultado)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error al analizar texto: {str(e)}"
        )

PORCENTAJE_POR_NIVEL = {"BAJO": 20, "MEDIO": 55, "ALTO": 85}

DESCRIPCION_POR_NIVEL = {
    "BAJO": "Condiciones climáticas poco favorables para el avance de moniliasis.",
    "MEDIO": "Condiciones moderadamente favorables. Vigila tu parcela de cerca.",
    "ALTO": "Condiciones muy favorables para el avance de moniliasis. Revisa frutos pronto.",
}


@app.get("/health")
def health():
    return {"status": "ok", "modelo_cargado": True, "tipo_modelo": tipo_modelo}


@app.post("/predict", response_model=RiesgoOutput)
def predict(clima: ClimaInput):
    try:
        x = np.array([[
            clima.temperatura,
            clima.humedad_relativa,
            clima.precipitacion,
            clima.prob_precipitacion,
            clima.nubosidad,
            clima.viento,
        ]])

        x_scaled = scaler.transform(x)

        if tipo_modelo == "XGBoost":
            # XGBoost predice un número; hay que decodificarlo de vuelta a texto.
            pred_num = clasificador.predict(x_scaled)[0]
            nivel = label_encoder.inverse_transform([pred_num])[0]
            probas = clasificador.predict_proba(x_scaled)[0]
            clases = label_encoder.classes_
        else:
            # Random Forest predice el texto directo.
            nivel = clasificador.predict(x_scaled)[0]
            probas = clasificador.predict_proba(x_scaled)[0]
            clases = clasificador.classes_

        prob_dict = {clase: round(float(p), 3) for clase, p in zip(clases, probas)}

        return RiesgoOutput(
            nivel=nivel.lower(),
            porcentaje=PORCENTAJE_POR_NIVEL[nivel],
            descripcion=DESCRIPCION_POR_NIVEL[nivel],
            probabilidades=prob_dict,
            modelo_usado=tipo_modelo,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en predicción: {str(e)}")