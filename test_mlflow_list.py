import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

experiments = mlflow.search_experiments()

print("\n=== СПИСОК ЭКСПЕРИМЕНТОВ ===")

for experiment in experiments:
    print(f"\nНазвание: {experiment.name}")
    print(f"ID: {experiment.experiment_id}")

    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

    if runs.empty:
        print("Запусков пока нет.")
    else:
        print("\nЗапуски:")
        print(
            runs[
                ["run_id", "status", "metrics.accuracy", "metrics.macro_f1"]
            ].to_string(index=False)
        )
