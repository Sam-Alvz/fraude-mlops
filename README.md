# Pipeline MLOps - Detección de Fraude Financiero

Proyecto desarrollado para la materia *Gestión de Proyectos de Inteligencia Artificial* (Fase 3).

## Estructura del Repositorio
- src/generate_data.py: Generación de dataset de transacciones financieras.
- src/train.py: Entrenamiento del modelo RandomForestClassifier y registro de métricas/artefactos en MLflow.
- src/app.py: API REST construida con FastAPI para inferencia en producción.
- tests/test_pipeline.py: Pruebas automatizadas de integridad de datos y funcionamiento del modelo.
- .github/workflows/mlops_pipeline.yml: Flujo de integración y despliegue continuo (CI/CD y GitOps).

## Ejecución Local
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
pytest
mlflow ui