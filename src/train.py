import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

def main():
    df = pd.read_csv("data/transacciones.csv")
    X = df.drop("es_fraude", axis=1)
    y = df["es_fraude"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_experiment("Deteccion_Fraude_Financiero")

    with mlflow.start_run(run_name="RandomForest_v1"):
        n_estimators = 100
        max_depth = 8

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=42
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        precision = precision_score(y_test, preds)
        recall = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("precision", round(precision, 4))
        mlflow.log_metric("recall", round(recall, 4))
        mlflow.log_metric("f1_score", round(f1, 4))
        mlflow.sklearn.log_model(model, artifact_path="modelo_fraude", skops_trusted_types=["sklearn.tree._tree.Tree"])

        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/modelo_fraude.pkl")

        print(f"Entrenamiento completado -> Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

if __name__== "__main__":
    main()