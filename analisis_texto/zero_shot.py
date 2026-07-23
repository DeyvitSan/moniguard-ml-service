"""
MoniGuard - Análisis de texto libre de bitácoras (Zero-shot classification)
------------------------------------------------------------------------------
Usa un modelo pre-entrenado (BETO afinado sobre XNLI en español) para
clasificar el texto libre de una bitácora en una de 3 categorías de
severidad, SIN necesidad de entrenar nada nosotros mismos.

El modelo se descarga una sola vez (la primera vez que se usa) y queda
cacheado localmente — las siguientes veces arranca rápido.
"""

from transformers import pipeline

_clasificador = None  # se carga una sola vez, no en cada llamada

ETIQUETAS_CANDIDATAS = ["sin síntomas", "síntomas leves", "síntomas graves"]


def _get_clasificador():
    global _clasificador
    if _clasificador is None:
        print("Cargando modelo de análisis de texto (BETO + XNLI)...")
        _clasificador = pipeline(
            "zero-shot-classification",
            model="Recognai/bert-base-spanish-wwm-cased-xnli",
        )
        print("Modelo de texto cargado.")
    return _clasificador


def analizar_texto_bitacora(texto: str):
    """
    Recibe el texto libre de una bitácora y regresa la categoría de
    severidad detectada, con su nivel de confianza. Si no hay texto
    suficiente, regresa None (no hay nada que analizar).
    """
    if not texto or len(texto.strip()) < 5:
        return None

    clasificador = _get_clasificador()

    resultado = clasificador(
        texto,
        candidate_labels=ETIQUETAS_CANDIDATAS,
        hypothesis_template="Esta observación de campo describe {}.",
    )

    return {
        "etiqueta": resultado["labels"][0],
        "confianza": round(resultado["scores"][0], 3),
        "todas_las_probabilidades": {
            label: round(score, 3)
            for label, score in zip(resultado["labels"], resultado["scores"])
        },
    }


# Prueba rápida: corre este archivo directo para confirmar que funciona,
# sin depender de FastAPI ni de nada más.
if __name__ == "__main__":
    ejemplo = "vi manchas cafés en varias mazorcas, algo de pudrición en la base"
    resultado = analizar_texto_bitacora(ejemplo)
    print(f"\nTexto: {ejemplo}")
    print(f"Resultado: {resultado}")