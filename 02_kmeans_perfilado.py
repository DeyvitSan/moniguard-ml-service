"""
MoniGuard - Paso A y B (con datos REALES): K-Means + Perfilado
------------------------------------------------------------------
Mismo procedimiento que con el dataset sintético, pero ahora sobre
clima histórico real de Open-Meteo para los 9 municipios cacaoteros.
"""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("dataset_clima_real.csv")

FEATURES = [
    "temperatura",
    "humedad_relativa",
    "precipitacion",
    "prob_precipitacion",
    "nubosidad",
    "viento",
]

X = df[FEATURES].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

centroides_escalados = kmeans.cluster_centers_
centroides_originales = scaler.inverse_transform(centroides_escalados)

print("=" * 70)
print("CENTROIDES POR CLÚSTER (datos REALES, valores promedio)")
print("=" * 70)
centroides_df = pd.DataFrame(centroides_originales, columns=FEATURES)
centroides_df.index.name = "cluster"
print(centroides_df.round(2))

print("\n" + "=" * 70)
print("TAMAÑO DE CADA CLÚSTER")
print("=" * 70)
print(df["cluster"].value_counts().sort_index())

print("\n" + "=" * 70)
print("DISTRIBUCIÓN DE MUNICIPIOS POR CLÚSTER")
print("=" * 70)
print(pd.crosstab(df["cluster"], df["municipio"]))

df.to_csv("dataset_real_con_clusters.csv", index=False)
print("\nGuardado: dataset_real_con_clusters.csv")
print("\n>>> AHORA REVISA los centroides de arriba y decide manualmente <<<")
print(">>> qué número de cluster corresponde a BAJO / MEDIO / ALTO,    <<<")
print(">>> según cuál tenga más humedad+precipitación+nubosidad.       <<<")