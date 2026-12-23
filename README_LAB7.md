# Лабораторная работа 7 — параллельный FastAPI и мониторинг дрейфа

Вариант 02: Wine (`load_wine`, 178 объектов, 13 числовых признаков).

## Установка

В корне проекта PyCharm (Windows PowerShell):

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-lab6.txt
python -m pip install -r requirements-lab7.txt
```

## Проверка ЛР7

```powershell
python -m pytest tests/lab7 -q
python -m src.lab7.run_benchmark
python -m src.lab7.run_monitor
```

Бенчмарк записывается в `reports/LAB7/parallel_benchmark.csv` и `parallel_benchmark_summary.csv`. Метрики дрейфа по признакам и окнам — `drift_metrics.csv`; сводка окон — `drift_windows.csv`; Evidently HTML — `evidently_drift_report.html`.

## Запуск API

```powershell
python -m uvicorn src.lab6.service:app --host 127.0.0.1 --port 8000
```

Swagger: http://127.0.0.1:8000/docs
Пакетный адрес: `POST /predict/batch`, тело:

```json
{
  "items": [
    {
      "alcohol": 13.2,
      "malic_acid": 2.77,
      "ash": 2.51,
      "alcalinity_of_ash": 18.5,
      "magnesium": 96,
      "total_phenols": 2.45,
      "flavanoids": 2.03,
      "nonflavanoid_phenols": 0.37,
      "proanthocyanins": 1.4,
      "color_intensity": 4.6,
      "hue": 1.05,
      "od280/od315_of_diluted_wines": 3.2,
      "proline": 1050
    }
  ],
  "n_jobs": 2
}
```

`n_jobs` автоматически ограничивается количеством доступных ядер. При сбое worker пакет повторно обрабатывается последовательно.
