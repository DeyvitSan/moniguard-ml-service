"""
MoniGuard - Paso C y D (con datos REALES): Etiquetado + Entrenamiento
------------------------------------------------------------------------
Paso C: etiquetado AUTOMÁTICO de los 3 clusters vía LLM (Gemini) — ya no
        es manual. Se le mandan los centroides y regresa el mapeo
        cluster -> BAJO/MEDIO/ALTO con su razonamiento agronómico.
Paso D: se entrenan DOS clasificadores supervisados (Random Forest y
        XGBoost, sugerencia del profesor Ramsés) sobre el dataset ya
        etiquetado, se comparan sus métricas, y se guarda el que mejor
        desempeño tenga como el modelo final de producción.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib
from etiquetar_con_llm import etiquetar_clusters_con_llm

df = pd.read_csv("dataset_real_con_clusters.csv")

FEATURES = [
    "temperatura",
    "humedad_relativa",
    "precipitacion",
    "prob_precipitacion",
    "nubosidad",
    "viento",
]

# ── Paso C: etiquetado automático vía LLM ────────────────────────────────
centroides = df.groupby('cluster')[FEATURES].mean()

MAPEO_CLUSTER_A_RIESGO = etiquetar_clusters_con_llm(centroides)

df["riesgo"] = df["cluster"].map(MAPEO_CLUSTER_A_RIESGO)

print("Distribución de etiquetas de riesgo:")
print(df["riesgo"].value_counts())

# ── Paso D: entrenamiento ────────────────────────────────────────────────
X = df[FEATURES].values
y = df["riesgo"].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

etiquetas = ["BAJO", "MEDIO", "ALTO"]

# ── Modelo 1: Random Forest ──────────────────────────────────────────────
modelo_rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42,
    class_weight="balanced",
)
modelo_rf.fit(X_train, y_train)
y_pred_rf = modelo_rf.predict(X_test)

print("\n" + "=" * 70)
print("REPORTE DE CLASIFICACIÓN — Random Forest")
print("=" * 70)
print(classification_report(y_test, y_pred_rf))

print("MATRIZ DE CONFUSIÓN — Random Forest")
cm_rf = confusion_matrix(y_test, y_pred_rf, labels=etiquetas)
print(pd.DataFrame(cm_rf, index=etiquetas, columns=etiquetas))

# f1 macro: promedia el F1 de las 3 clases por igual, sin dejar que la
# clase mayoritaria (MEDIO) opaque a la minoritaria pero más crítica (ALTO).
f1_rf = f1_score(y_test, y_pred_rf, average="macro")
print(f"\nF1-score macro (Random Forest): {f1_rf:.4f}")

# ── Modelo 2: XGBoost (sugerencia del profesor Ramsés) ───────────────────
# XGBoost requiere que las etiquetas sean numéricas, no texto.
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)

modelo_xgb = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss",
)
modelo_xgb.fit(X_train, y_train_enc)
y_pred_xgb_enc = modelo_xgb.predict(X_test)
y_pred_xgb = le.inverse_transform(y_pred_xgb_enc)

print("\n" + "=" * 70)
print("REPORTE DE CLASIFICACIÓN — XGBoost")
print("=" * 70)
print(classification_report(y_test, y_pred_xgb))

print("MATRIZ DE CONFUSIÓN — XGBoost")
cm_xgb = confusion_matrix(y_test, y_pred_xgb, labels=etiquetas)
print(pd.DataFrame(cm_xgb, index=etiquetas, columns=etiquetas))

f1_xgb = f1_score(y_test, y_pred_xgb, average="macro")
print(f"\nF1-score macro (XGBoost): {f1_xgb:.4f}")

# ── Comparación y selección del mejor modelo ─────────────────────────────
print("\n" + "=" * 70)
print("COMPARACIÓN FINAL")
print("=" * 70)
print(f"Random Forest — F1 macro: {f1_rf:.4f}")
print(f"XGBoost       — F1 macro: {f1_xgb:.4f}")

if f1_rf >= f1_xgb:
    mejor_nombre = "RandomForest"
    mejor_modelo = modelo_rf
    mejor_f1 = f1_rf
    label_encoder_final = None  # RF no necesita encoder, usa texto directo
else:
    mejor_nombre = "XGBoost"
    mejor_modelo = modelo_xgb
    mejor_f1 = f1_xgb
    label_encoder_final = le  # XGBoost sí necesita el encoder para predecir

print(f"\n>>> Modelo seleccionado para producción: {mejor_nombre} (F1 macro: {mejor_f1:.4f}) <<<")

# ── Importancia de variables (del modelo ganador) ────────────────────────
print("\n" + "=" * 70)
print(f"IMPORTANCIA DE CADA VARIABLE — {mejor_nombre}")
print("=" * 70)
importancias = pd.Series(
    mejor_modelo.feature_importances_, index=FEATURES
).sort_values(ascending=False)
print(importancias.round(3))

# ── Guardar el modelo ganador ─────────────────────────────────────────────
bundle = {
    "tipo_modelo": mejor_nombre,
    "scaler": scaler,
    "clasificador": mejor_modelo,
    "label_encoder": label_encoder_final,  # None si es Random Forest
    "features": FEATURES,
    "etiquetas": etiquetas,
    "mapeo_cluster_a_riesgo": MAPEO_CLUSTER_A_RIESGO,
    "f1_macro": mejor_f1,
    "entrenado_con": "datos_reales_open_meteo",
}
joblib.dump(bundle, "modelo_riesgo_moniliasis.pkl")
print(f"\nModelo guardado: modelo_riesgo_moniliasis.pkl (tipo: {mejor_nombre})")