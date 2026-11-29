import os
import joblib
import pandas as pd

def test_datos_validos():
    assert os.path.exists("data/transacciones.csv"), "El archivo de datos no existe"
    df = pd.read_csv("data/transacciones.csv")
    assert not df.isnull().values.any(), "Existen valores nulos en el dataset"
    assert (df["monto"] >= 0).all(), "Hay montos negativos invalidos"
    assert set(df["es_fraude"].unique()).issubset({0, 1}), "Etiquetas de fraude invalidas"

def test_modelo_funcional():
    assert os.path.exists("models/modelo_fraude.pkl"), "El modelo entrenado no existe"
    model = joblib.load("models/modelo_fraude.pkl")
    muestra = pd.DataFrame([{
        "monto": 250.0,
        "hora_dia": 1.5,
        "distancia_casa": 2.1,
        "frecuencia_24h": 0.8,
        "ratio_promedio": 1.2,
        "riesgo_comercio": 0.9
    }])
    pred = model.predict(muestra)
    assert pred[0] in [0, 1], "La prediccion del modelo no es valida"