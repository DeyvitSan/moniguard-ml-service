# etiquetar_con_llm.py
"""
MoniGuard - Paso C (con LLM): Etiquetado automático de clusters
------------------------------------------------------------------
Se usa Groq (modelo Llama 3.3 70B) para analizar los centroides de
K-Means y asignar las etiquetas BAJO/MEDIO/ALTO automáticamente.
El LLM NO participa en cada predicción en producción — solo se llama
una vez por entrenamiento.
"""

import os
import json
from groq import Groq


def etiquetar_clusters_con_llm(centroides_df):
    """
    Recibe el DataFrame de centroides (índice = número de cluster,
    columnas = las 6 variables climáticas) y regresa un diccionario
    {numero_cluster: "BAJO"|"MEDIO"|"ALTO"}, decidido por el LLM.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Falta la variable de entorno GROQ_API_KEY. "
            "Corre: $env:GROQ_API_KEY = 'tu_key' antes de este script."
        )

    client = Groq(api_key=api_key)

    entrada = [
        {"cluster": int(idx), **row.round(2).to_dict()}
        for idx, row in centroides_df.iterrows()
    ]

    prompt = f"""Eres un agrónomo experto en moniliasis del cacao (Moniliophthora roreri).
Analiza los siguientes 3 centroides de un clustering K-Means sobre datos
climáticos diarios de Chiapas, México. Cada centroide representa el
promedio de un grupo de días con clima similar.

Variables: temperatura (°C), humedad_relativa (%), precipitacion (mm),
prob_precipitacion (%), nubosidad (%), viento (km/h).

Criterio agronómico: el hongo prospera con humedad alta, precipitación
frecuente y nubosidad alta (que reduce evapotranspiración). Temperatura
y viento influyen menos.

Asigna EXACTAMENTE UNA VEZ cada etiqueta BAJO, MEDIO, ALTO a los 3
clusters, según su riesgo de favorecer la moniliasis. No repitas
etiquetas.

Centroides:
{json.dumps(entrada, ensure_ascii=False, indent=2)}

Responde SOLO con un JSON válido, sin texto adicional, con esta forma exacta:
{{
  "cluster_0": "BAJO|MEDIO|ALTO",
  "cluster_1": "BAJO|MEDIO|ALTO",
  "cluster_2": "BAJO|MEDIO|ALTO",
  "razonamiento_bajo": "...",
  "razonamiento_medio": "...",
  "razonamiento_alto": "..."
}}"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    resultado = json.loads(response.choices[0].message.content)

    mapeo = {
        0: resultado["cluster_0"],
        1: resultado["cluster_1"],
        2: resultado["cluster_2"],
    }

    print("Mapeo generado por el LLM (Groq / Llama 3.3):")
    print(f"  Cluster 0 → {resultado['cluster_0']}")
    print(f"  Cluster 1 → {resultado['cluster_1']}")
    print(f"  Cluster 2 → {resultado['cluster_2']}")
    print("\nRazonamiento del LLM:")
    print(f"  BAJO:  {resultado['razonamiento_bajo']}")
    print(f"  MEDIO: {resultado['razonamiento_medio']}")
    print(f"  ALTO:  {resultado['razonamiento_alto']}")

    valores = set(mapeo.values())
    if valores != {"BAJO", "MEDIO", "ALTO"}:
        raise ValueError(
            f"El LLM regresó un mapeo inválido: {mapeo}. "
            "Se esperaban exactamente BAJO, MEDIO y ALTO, sin repetir."
        )

    return mapeo