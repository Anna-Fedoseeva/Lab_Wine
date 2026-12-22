# ЛР6 — FastAPI-сервис модели Wine (вариант 02)

## 1. Подготовка окружения (PyCharm / Windows PowerShell)

Открой проект `IS_wine` и открой Terminal в корне проекта. Убедись, что активировано виртуальное окружение проекта.

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-lab6.txt
```

Инициализировать реестр версий и подготовить модели:

```powershell
python -m src.lab6.run_setup
```

## 2. Запуск API

В первом терминале PyCharm:

```powershell
python -m uvicorn src.lab6.service:app --host 127.0.0.1 --port 8000
```

Проверить:
- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/docs` — интерактивная документация Swagger
- `http://127.0.0.1:8000/models`
- `http://127.0.0.1:8000/metrics`

## 3. Запуск мониторинга

Не останавливая API, открой второй терминал PyCharm:

```powershell
python -m src.lab6.monitor --interval 2 --samples 15
```

Мониторинг пишет текстовые измерения в `reports/LAB6/monitor.log` и график в `reports/LAB6/monitoring.png`.

## 4. Контрактные и нагрузочные проверки

Сначала останови API в первом терминале сочетанием `Ctrl+C` (тестовый сценарий использует тот же реестр и файлы моделей). Затем выполни:

```powershell
python -m pytest tests/lab6 -q
python -m src.lab6.run_validation
```

Подробный лог сохраняется в `reports/LAB6/service_tests.log`.

## 5. Примеры запросов PowerShell

Прогноз по одной записи (все 13 признаков обязательны):

```powershell
$body = @{
  alcohol = 13.2
  malic_acid = 2.77
  ash = 2.51
  alcalinity_of_ash = 18.5
  magnesium = 96
  total_phenols = 2.45
  flavanoids = 2.03
  nonflavanoid_phenols = 0.37
  proanthocyanins = 1.4
  color_intensity = 4.6
  hue = 1.05
  "od280/od315_of_diluted_wines" = 3.2
  proline = 1050
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

Продвижение пробной версии:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/promote -ContentType "application/json" -Body '{"version":"1.1.0","reason":"Ручное продвижение после проверки"}'
```

Откат к предыдущей версии:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/rollback
```

## 6. Что реализовано

- `GET /health` — состояние сервиса и активная версия.
- `POST /predict` — классификация Wine; Pydantic проверяет наличие, типы и диапазоны 13 признаков.
- `GET /metrics` — количество запросов, ошибок и доля успешных.
- `GET /models` — версии, статусы, SHA-256, метрики и история.
- `POST /promote` — безопасное продвижение модели после проверки хеша и загрузки.
- `POST /rollback` — возврат к предыдущей версии.
- Модели: `1.0.0` (модель ЛР2) и `1.1.0` (пробная модель, обученная с другим seed).
- Проверка хеша выполняется до изменения активного указателя; запрос получает один snapshot модели.
- Мониторинг вынесен в отдельный процесс.

## 7. Артефакты

В `reports/LAB6/`:
- `lab6_report.md` — отчёт;
- `service_tests.log` — контрактные и нагрузочные проверки;
- `registry.json` — версии, SHA-256, метрики, статусы и история;
- `models/` — сериализованные модели;
- `monitor.log`, `monitoring.png` — результаты отдельного мониторинга.
