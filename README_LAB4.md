# Lab 4 — Wine Validator (Variant 02)

This implementation reuses the Lab 3 Wine MLP checkpoint and adds a model applicability validator.

## 1. Setup (PyCharm Terminal, project root)

```bash
python -m venv .venv
```

Activate the environment:
- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- Windows CMD: `.venv\\Scripts\\activate.bat`
- macOS/Linux: `source .venv/bin/activate`

Install the project and Lab 3/Lab 4 dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-lab3.txt
python -m pip install -r requirements-lab4.txt
```

## 2. Ensure Lab 3 checkpoints exist

Lab 4 expects `reports/lab3/dl_model_full.pt`. If absent, run Lab 3 first:

```bash
python -m src.lab3_train
```

## 3. Run Lab 4

```bash
python -m src.lab4.evaluate
```

Outputs are written to `reports/LAB4/`: report, metrics, full-vs-chunk comparison, validator parameters (`.npz`), SHA-256, and negative-control log. MLflow experiment: `Lab4_Wine_Validator`.

## 4. Run tests

```bash
python -m pytest -q test_lab4_validator.py
```

## Validator rule

The validator uses regularized class-specific covariance and Mahalanobis distance. A sample is rejected if its predicted-class distance exceeds the training-derived percentile threshold OR if maximum softmax confidence is below the configured confidence threshold. Test controls include feature shift and extreme values.

## Git workflow

Check for unrelated/uncommitted changes first:

```bash
git status
git switch feature/lab3-dl-pipeline
git pull origin feature/lab3-dl-pipeline
git switch -c feature/lab4-validator
```

If you already have uncommitted work, do not switch branches until it is committed or safely stashed.

After running Lab 4 and reviewing generated outputs:

```bash
git add configs/lab4.yaml src/lab4 test_lab4_validator.py README_LAB4.md requirements-lab4.txt
# Include generated reports only if your assignment expects committing them:
# git add reports/LAB4

git commit -m "Add Lab 4 Wine model validator"
git push -u origin feature/lab4-validator
```

Create a Pull Request on GitHub:
- Base: `feature/lab3-dl-pipeline` (if Lab 3 is not merged into main)
- Compare: `feature/lab4-validator`
- Title: `Lab 4: Wine Model Validator (Full and Chunk modes)`

Review the PR diff before creating it. If Lab 3 has already been merged to `main`, use `main` as the base instead.


## Важное исправление потоковой обработки

В актуальной реализации `src.lab4.evaluate` chunk-режим читает CSV через `pandas.read_csv(..., chunksize=32)`, обучает `StandardScaler` через `partial_fit` и выполняет два прохода по данным. Весь обучающий массив признаков не создаётся. `fit_chunks` принимает фабрику чанков, а не одноразовый итератор и не собирает список всех чанков.

После установки всех зависимостей обязательно повторно выполните:

```bash
python -m src.lab4.evaluate
python -m pytest test_lab4_validator.py -q
```

Параметр `max_iter=2000` относится к `SGDClassifier` в ЛР2, а не к валидатору ЛР4. Проверка фактического `n_iter_` и параметров описана в `reports/LAB4/settings_audit.md`.
