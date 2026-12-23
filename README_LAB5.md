# ЛР5 — Wine Synthetic Data Generator (вариант 02)

## Запуск из корня проекта в терминале PyCharm

Установить зависимости:

```bash
python -m pip install -r requirements-lab5.txt
```

Сгенерировать датасет в режиме из `configs/lab5.yaml`:

```bash
python -m src.lab5.run
```

Выбрать режим явно:

```bash
python -m src.lab5.run --mode similar
python -m src.lab5.run --mode random
```

Запустить тесты и получить покрытие:

```bash
python -m pytest tests/lab5 -q --cov=src.lab5.generator --cov-report=term-missing
```

Артефакты создаются в `reports/LAB5/`:
- `lab5_report.md`
- `synthetic_metrics.csv`
- `generator_config.json`
- `generator_tests.log`

CSV с синтетическими данными записывается в путь `generator.output_path`.
Генерация выполняется и записывается чанками; при чтении можно использовать `iter_csv_chunks`.

## Ручки дрейфа
- `mean_shift` — сдвиг каждого признака на указанное число стандартных отклонений.
- `class_proportions` — доли трёх классов, сумма должна быть равна 1.
- `label_flip_rate` — доля меток, которые заменяются на один из двух других классов.
- `noise_scale` — интенсивность небольшого шума в режиме `similar`.


## Проверка ЛР4 (после изменения чанковой реализации)

```bash
python -m src.lab4.evaluate
python -m pytest test_lab4_validator.py -q
```

Для MLflow установи зависимости из `requirements.txt`, `requirements-lab3.txt` и `requirements-lab4.txt`. Подробный аудит параметра `max_iter=2000` и исправления чанков находится в `reports/LAB4/settings_audit.md`.

## Git: commit и Pull Request

После успешных локальных прогонов:

```bash
git status
git add .gitignore README_LAB4.md README_LAB5.md configs/lab4.yaml configs/lab5.yaml data/synthetic reports/LAB4 reports/LAB5 requirements-lab5.txt src/lab4 src/lab5 test_lab4_validator.py tests/lab5
git commit -m "Add Lab 5 Wine generator and fix Lab 4 streaming"
git push -u origin feature/lab5-generator
```

Затем на GitHub создай Pull Request:
- Base: `feature/lab4-validator` (если ЛР4 ещё не влита в `main`).
- Compare: `feature/lab5-generator`.
- Title: `Lab 5: Wine synthetic data generator and Lab 4 streaming fix`.

Не используй `git add .`: в исходном архиве был посторонний неотслеживаемый `src/evaluate.py`, его не нужно включать в этот PR.
