import mlflow

from src.config import load_config

config = load_config()

mlflow.set_tracking_uri(config.mlflow.tracking_uri)
mlflow.set_experiment(config.mlflow.experiment_name)

with mlflow.start_run(run_name="mlflow_test"):
    mlflow.log_param("variant", config.variant)
    mlflow.log_param("chunk_size", config.training.chunk_size)

    mlflow.log_metric("test_accuracy", 0.9167)

    mlflow.log_text(
        "MLflow работает!",
        "test.txt",
    )

print("MLflow успешно работает!")
print("Tracking URI:", mlflow.get_tracking_uri())
