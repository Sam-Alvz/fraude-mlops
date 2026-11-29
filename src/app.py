import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="API Deteccion de Fraude")

class Transaccion(BaseModel):
    monto: float
    hora_dia: float
    distancia_casa: float
    frecuencia_24h: float
    ratio_promedio: float
    riesgo_comercio: float

@app.get("/")
def health_check():
    return {"estado": "activo", "modelo": "RandomForest_v1"}

@app.post("/predecir")
def predecir_fraude(tx: Transaccion):
    model = joblib.load("models/modelo_fraude.pkl")
    datos = pd.DataFrame([tx.model_dump()])
    prediccion = int(model.predict(datos)[0])
    probabilidad = float(model.predict_proba(datos)[0][1])
    return {
        "es_fraude": bool(prediccion),
        "probabilidad_fraude": round(probabilidad, 4)
    }