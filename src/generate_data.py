import os
import pandas as pd
from sklearn.datasets import make_classification

def main():
    os.makedirs("data", exist_ok=True)
    # Genera 2000 transacciones con 6 variables numéricas (monto, frecuencia, distancia, etc.)
    X, y = make_classification(
        n_samples=2000,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        weights=[0.92, 0.08],  # 92% legítimas, 8% fraude
        random_state=42
    )
    columnas = ["monto", "hora_dia", "distancia_casa", "frecuencia_24h", "ratio_promedio", "riesgo_comercio"]
    df = pd.DataFrame(X, columns=columnas)
    df["monto"] = (df["monto"].abs() * 150 + 10).round(2)  # Montos positivos realistas
    df["es_fraude"] = y

    df.to_csv("data/transacciones.csv", index=False)
    print("Dataset generado exitosamente en data/transacciones.csv")

if __name__ == "__main__":
    main()